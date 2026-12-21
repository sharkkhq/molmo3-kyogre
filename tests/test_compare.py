#!/usr/bin/env python3
"""Deterministic comparative image analysis tests for the bare-metal Molmo3 server.

Pure Python stdlib only (no PIL/numpy): includes a minimal PNG writer/reader for
RGBA8 fixtures plus independent pure-Python oracles for Pixel Diff and Wang-2004
11x11 Gaussian SSIM.

VRAM hygiene: NEVER sends images to build/test_tiny.m3k for VLM inference. Every
compare call here uses vlm="off" (or identical images with vlm="auto", which must
skip VLM synthesis), and all analyze calls are deterministic. The server must stay
at 0 B VRAM (loaded == false) throughout.
"""
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mcp import (  # noqa: E402
    SERVER,
    TINY_M3K,
    TINY_M3T,
    StdioMCP,
    ensure_tiny_model,
    get_status_obj,
    http_request,
    tool_call_result_text,
    verify_tools_list,
)

PNG_SIG = b"\x89PNG\r\n\x1a\n"

COMPARE_KEYS = {
    "verdict", "exact_match", "dimensions", "pixel_diff", "ssim", "flip",
    "edges", "regions", "regions_total", "vlm_ran", "vlm_analysis", "artifacts",
}
PIXEL_DIFF_KEYS = {
    "total_pixels", "changed_pixels", "changed_pct", "changed_gt_tol",
    "mae_rgb", "rmse_rgb", "psnr_db", "mae_channels", "bias_channels",
    "max_abs_diff", "max_diff_xy", "histogram", "tonal_clip",
}
SSIM_KEYS = {
    "mean", "min", "p01", "p05", "dssim", "luminance", "contrast",
    "structure", "min_xy",
}
FLIP_KEYS = {
    "mean", "weighted_median", "p25", "p75", "p95", "p99", "max",
    "pct_above_01", "pct_above_03", "pct_above_05", "max_xy", "ppd",
}
EDGE_KEYS = {
    "iou", "precision", "recall", "chamfer_mean_px", "chamfer_max_px",
    "mean_h_drift_px", "mean_v_drift_px", "max_gap_delta_px", "h_lines",
    "v_lines", "border_clip_mask", "truncation_hits",
}
REGION_KEYS = {
    "id", "x", "y", "w", "h", "area_px", "changed_px", "flip_mean",
    "flip_p95", "ssim_min", "shift_dx", "shift_dy", "clipped_edges",
}
ANALYZE_KEYS = {
    "width", "height", "edge_density", "edge_px", "luma", "tonal",
    "margins", "lines", "border_clip_mask", "truncation_hits",
}


# ---------------------------------------------------------------------------
# Pure-Python PNG I/O and synthetic RGBA8 fixtures
# ---------------------------------------------------------------------------

def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def write_png(path: str, width: int, height: int, rgba: bytes, level: int = 6):
    assert len(rgba) == width * height * 4, (len(rgba), width, height)
    stride = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw.extend(rgba[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    data = (
        PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level))
        + _png_chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(data)


def read_png_info(path: str):
    """Validate PNG signature + IHDR chunk and return (width, height, color_type)."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == PNG_SIG, f"Bad PNG signature in {path}: {data[:8]!r}"
    assert len(data) >= 33, f"Truncated PNG: {path}"
    ihdr_len = struct.unpack(">I", data[8:12])[0]
    assert ihdr_len == 13, f"Unexpected IHDR length: {ihdr_len}"
    assert data[12:16] == b"IHDR", f"Missing IHDR chunk: {data[12:16]!r}"
    width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
        ">IIBBBBB", data[16:29]
    )
    assert width > 0 and height > 0, (width, height)
    assert bit_depth == 8, bit_depth
    assert comp == 0 and filt == 0 and interlace in (0, 1)
    return width, height, color_type


class Img:
    def __init__(self, width: int, height: int, rgba: bytes = None):
        self.w = width
        self.h = height
        self.pix = bytearray(rgba) if rgba is not None else bytearray(width * height * 4)

    def clone(self):
        return Img(self.w, self.h, bytes(self.pix))

    def tobytes(self) -> bytes:
        return bytes(self.pix)

    def fill_rect(self, x: int, y: int, w: int, h: int, r: int, g: int, b: int, a: int = 255):
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(self.w, x + w)
        y1 = min(self.h, y + h)
        for yy in range(y0, y1):
            base = yy * self.w * 4
            for xx in range(x0, x1):
                off = base + xx * 4
                self.pix[off] = r
                self.pix[off + 1] = g
                self.pix[off + 2] = b
                self.pix[off + 3] = a


def solid(w: int, h: int, r: int, g: int, b: int, a: int = 255) -> Img:
    return Img(w, h, bytes([r, g, b, a]) * (w * h))


def tint_image(im: Img, dr: int, dg: int, db: int, da: int = 0) -> Img:
    out = im.clone()
    for i in range(0, len(out.pix), 4):
        out.pix[i] = max(0, min(255, out.pix[i] + dr))
        out.pix[i + 1] = max(0, min(255, out.pix[i + 1] + dg))
        out.pix[i + 2] = max(0, min(255, out.pix[i + 2] + db))
        out.pix[i + 3] = max(0, min(255, out.pix[i + 3] + da))
    return out


def make_ui_scene(w: int = 96, h: int = 72) -> Img:
    im = solid(w, h, 28, 34, 46)
    im.fill_rect(0, 0, 22, h, 44, 52, 70)
    im.fill_rect(22, 0, w - 22, 12, 50, 61, 82)
    im.fill_rect(32, 22, 44, 30, 198, 204, 214)
    im.fill_rect(38, 30, 28, 12, 64, 120, 220)
    im.fill_rect(38, 46, 22, 2, 150, 158, 170)
    im.fill_rect(64, 4, 18, 4, 120, 170, 210)
    return im


def make_shift_pair():
    """96x96 canvas with a 20x16 button shifted +6 px horizontally."""
    w, h = 128, 96
    ref = solid(w, h, 24, 28, 36)
    ref.fill_rect(24, 32, 20, 16, 230, 230, 230)
    cand = solid(w, h, 24, 28, 36)
    cand.fill_rect(30, 32, 20, 16, 230, 230, 230)
    return ref, cand


def make_clip_pair():
    """Reference has no edge at right border; candidate adds a 1px bright line at x=W-1."""
    w, h = 80, 64
    ref = solid(w, h, 20, 24, 32)
    ref.fill_rect(8, 18, 26, 18, 120, 140, 160)
    cand = ref.clone()
    cand.fill_rect(w - 1, 10, 1, 44, 255, 255, 255)
    return ref, cand, (w - 1, 10, 1, 44)


def make_diff_oracle_pair(w: int = 64, h: int = 40):
    ref = bytearray(w * h * 4)
    cand = bytearray(w * h * 4)

    def clamp(v):
        return 0 if v < 0 else (255 if v > 255 else v)

    for y in range(h):
        for x in range(w):
            i = y * w + x
            off = i * 4
            r = (i * 37 + 11) & 255
            g = (i * 73 + 29) & 255
            b = (i * 17 + 97) & 255
            a = 255 - (i % 5)
            ref[off:off + 4] = bytes([r, g, b, a])
            if i % 7 == 0:
                cr, cg, cb, ca = r, g, b, a
            else:
                dr = ((i * 13) % 19) - 9
                dg = ((i * 29) % 25) - 12
                db = ((i * 41) % 33) - 16
                da = ((i * 5) % 7) - 3
                cr = clamp(r + dr)
                cg = clamp(g + dg)
                cb = clamp(b + db)
                ca = clamp(a + da)
            if i % 31 == 0:
                cr, cg, cb, ca = 0, 255, 0, 255
            if i % 47 == 0:
                cr, cg, cb, ca = 255, 255, 255, 255
            cand[off:off + 4] = bytes([cr, cg, cb, ca])
    return Img(w, h, bytes(ref)), Img(w, h, bytes(cand))


# ---------------------------------------------------------------------------
# Independent pure-Python oracles
# ---------------------------------------------------------------------------

def _ignored(x: int, y: int, ignore) -> bool:
    if not ignore:
        return False
    for r in ignore:
        rx, ry, rw, rh = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
        if rx <= x < rx + rw and ry <= y < ry + rh:
            return True
    return False


def oracle_pixel_diff(ref: bytes, cand: bytes, w: int, h: int, roi=None, ignore=None, tolerance: int = 0):
    if roi:
        x0, y0 = int(roi["x"]), int(roi["y"])
        rw, rh = int(roi["w"]), int(roi["h"])
    else:
        x0 = y0 = 0
        rw, rh = w, h

    total = 0
    changed = 0
    changed_tol = 0
    sums_abs = [0, 0, 0, 0]
    sum_sq = 0
    bias = [0, 0, 0, 0]
    hist = {"0": 0, "1_2": 0, "3_8": 0, "9_32": 0, "33_255": 0}
    td_ref = td_cand = tb_ref = tb_cand = 0
    max_d = 0
    max_x, max_y = x0, y0

    for y in range(y0, y0 + rh):
        for x in range(x0, x0 + rw):
            if _ignored(x, y, ignore):
                continue
            off = (y * w + x) * 4
            rr, rg, rb, ra = ref[off], ref[off + 1], ref[off + 2], ref[off + 3]
            cr, cg, cb, ca = cand[off], cand[off + 1], cand[off + 2], cand[off + 3]
            diffs = [cr - rr, cg - rg, cb - rb, ca - ra]
            for c in range(4):
                bias[c] += diffs[c]
                sums_abs[c] += abs(diffs[c])
            sum_sq += diffs[0] * diffs[0] + diffs[1] * diffs[1] + diffs[2] * diffs[2]
            mrgb = max(abs(diffs[0]), abs(diffs[1]), abs(diffs[2]))
            mall = max(mrgb, abs(diffs[3]))
            if mall > 0:
                changed += 1
            if mall > tolerance:
                changed_tol += 1
            if mrgb == 0:
                hist["0"] += 1
            elif mrgb <= 2:
                hist["1_2"] += 1
            elif mrgb <= 8:
                hist["3_8"] += 1
            elif mrgb <= 32:
                hist["9_32"] += 1
            else:
                hist["33_255"] += 1
            if mall > max_d:
                max_d = mall
                max_x, max_y = x, y
            l_ref = (218 * rr + 732 * rg + 74 * rb) >> 10
            l_cand = (218 * cr + 732 * cg + 74 * cb) >> 10
            if l_ref <= 1:
                td_ref += 1
            elif l_ref >= 254:
                tb_ref += 1
            if l_cand <= 1:
                td_cand += 1
            elif l_cand >= 254:
                tb_cand += 1
            total += 1

    if total == 0:
        mae_rgb = rmse_rgb = 0.0
        psnr = 999.0
        mae_ch = [0.0, 0.0, 0.0, 0.0]
        bias_ch = [0.0, 0.0, 0.0, 0.0]
    else:
        inv_n = 1.0 / total
        mse = sum_sq / (3.0 * total)
        mae_rgb = (sums_abs[0] + sums_abs[1] + sums_abs[2]) / (3.0 * total)
        rmse_rgb = math.sqrt(mse)
        psnr = 999.0 if mse <= 0.0 else 10.0 * math.log10(65025.0 / mse)
        mae_ch = [s * inv_n for s in sums_abs]
        bias_ch = [b * inv_n for b in bias]

    return {
        "total_pixels": total,
        "changed_pixels": changed,
        "changed_pct": (changed * 100.0 / total) if total else 0.0,
        "changed_gt_tol": changed_tol,
        "mae_rgb": mae_rgb,
        "rmse_rgb": rmse_rgb,
        "psnr_db": psnr,
        "mae_channels": mae_ch,
        "bias_channels": bias_ch,
        "max_abs_diff": max_d,
        "max_diff_xy": [max_x, max_y],
        "histogram": hist,
        "tonal_clip": {
            "dark_ref": td_ref,
            "dark_cand": td_cand,
            "bright_ref": tb_ref,
            "bright_cand": tb_cand,
        },
    }


_SSIM_KERNEL = [
    math.exp(-(i * i) / (2.0 * 1.5 * 1.5)) for i in range(-5, 6)
]
_SSIM_K = sum(_SSIM_KERNEL)
_SSIM_KERNEL = [v / _SSIM_K for v in _SSIM_KERNEL]


def _conv_sep_11(plane, w: int, h: int):
    """Separable 11x11 Gaussian convolution with clamp-to-edge (same as server)."""
    k = _SSIM_KERNEL
    tmp = [0.0] * (w * h)
    for y in range(h):
        row = y * w
        for x in range(w):
            acc = 0.0
            for t in range(11):
                sx = x + t - 5
                if sx < 0:
                    sx = 0
                elif sx >= w:
                    sx = w - 1
                acc += plane[row + sx] * k[t]
            tmp[row + x] = acc
    out = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for t in range(11):
                sy = y + t - 5
                if sy < 0:
                    sy = 0
                elif sy >= h:
                    sy = h - 1
                acc += tmp[sy * w + x] * k[t]
            out[y * w + x] = acc
    return out


def oracle_ssim(ref: bytes, cand: bytes, w: int, h: int, roi=None, ignore=None):
    lx = [0.0] * (w * h)
    ly = [0.0] * (w * h)
    for i in range(w * h):
        off = i * 4
        lx[i] = 0.2126 * ref[off] + 0.7152 * ref[off + 1] + 0.0722 * ref[off + 2]
        ly[i] = 0.2126 * cand[off] + 0.7152 * cand[off + 1] + 0.0722 * cand[off + 2]
    mx = _conv_sep_11(lx, w, h)
    my = _conv_sep_11(ly, w, h)
    sxx = _conv_sep_11([v * v for v in lx], w, h)
    syy = _conv_sep_11([v * v for v in ly], w, h)
    sxy = _conv_sep_11([lx[i] * ly[i] for i in range(w * h)], w, h)

    if roi:
        x0, y0 = int(roi["x"]), int(roi["y"])
        x1, y1 = x0 + int(roi["w"]), y0 + int(roi["h"])
    else:
        x0 = y0 = 0
        x1, y1 = w, h

    c1 = 6.5025
    c2 = 58.5225
    c3 = 29.26125
    valid = 0
    sum_s = sum_l = sum_c = sum_t = 0.0
    min_v = 1.0
    for y in range(y0, y1):
        for x in range(x0, x1):
            if _ignored(x, y, ignore):
                continue
            i = y * w + x
            ax, ay = mx[i], my[i]
            vx2 = sxx[i] - ax * ax
            vy2 = syy[i] - ay * ay
            vxy = sxy[i] - ax * ay
            if vx2 < 0.0:
                vx2 = 0.0
            if vy2 < 0.0:
                vy2 = 0.0
            num = (2.0 * ax * ay + c1) * (2.0 * vxy + c2)
            den = (ax * ax + ay * ay + c1) * (vx2 + vy2 + c2)
            sv = max(-1.0, min(1.0, num / den))
            sx, sy = math.sqrt(vx2), math.sqrt(vy2)
            lum = (2.0 * ax * ay + c1) / (ax * ax + ay * ay + c1)
            con = (2.0 * sx * sy + c2) / (vx2 + vy2 + c2)
            strc = max(-1.0, min(1.0, (vxy + c3) / (sx * sy + c3)))
            sum_s += sv
            sum_l += lum
            sum_c += con
            sum_t += strc
            if sv < min_v:
                min_v = sv
            valid += 1
    if valid == 0:
        return {"mean": 1.0, "luminance": 1.0, "contrast": 1.0, "structure": 1.0, "min": 1.0}
    return {
        "mean": sum_s / valid,
        "luminance": sum_l / valid,
        "contrast": sum_c / valid,
        "structure": sum_t / valid,
        "min": min_v,
    }


# ---------------------------------------------------------------------------
# Schema + JSON assertion helpers
# ---------------------------------------------------------------------------

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _assert_xy(v):
    assert isinstance(v, list) and len(v) == 2 and all(_is_int(c) for c in v), v


def assert_compare_schema(obj: dict):
    assert isinstance(obj, dict), obj
    assert set(obj.keys()) == COMPARE_KEYS, sorted(set(obj.keys()) ^ COMPARE_KEYS)
    assert obj["verdict"] in ("pass", "diff"), obj["verdict"]
    assert isinstance(obj["exact_match"], bool)

    dims = obj["dimensions"]
    assert set(dims.keys()) == {"ref", "cand", "evaluated", "size_mismatch"}, dims
    for k in ("ref", "cand", "evaluated"):
        v = dims[k]
        assert isinstance(v, list) and len(v) == 2 and all(_is_int(c) and c > 0 for c in v), (k, v)
    assert isinstance(dims["size_mismatch"], bool)

    pd = obj["pixel_diff"]
    assert set(pd.keys()) == PIXEL_DIFF_KEYS, sorted(set(pd.keys()) ^ PIXEL_DIFF_KEYS)
    for k in ("total_pixels", "changed_pixels", "changed_gt_tol"):
        assert _is_int(pd[k]) and pd[k] >= 0, (k, pd[k])
    for k in ("changed_pct", "mae_rgb", "rmse_rgb", "psnr_db"):
        assert _is_num(pd[k]), (k, pd[k])
    for k in ("mae_channels", "bias_channels"):
        v = pd[k]
        assert isinstance(v, list) and len(v) == 4 and all(_is_num(c) for c in v), (k, v)
    assert _is_int(pd["max_abs_diff"]) and 0 <= pd["max_abs_diff"] <= 255, pd["max_abs_diff"]
    _assert_xy(pd["max_diff_xy"])
    hist = pd["histogram"]
    assert set(hist.keys()) == {"0", "1_2", "3_8", "9_32", "33_255"}, hist
    assert all(_is_int(v) and v >= 0 for v in hist.values()), hist
    tc = pd["tonal_clip"]
    assert set(tc.keys()) == {"dark_ref", "dark_cand", "bright_ref", "bright_cand"}, tc
    assert all(_is_int(v) and v >= 0 for v in tc.values()), tc

    ss = obj["ssim"]
    assert set(ss.keys()) == SSIM_KEYS, sorted(set(ss.keys()) ^ SSIM_KEYS)
    for k in ("mean", "min", "p01", "p05", "dssim", "luminance", "contrast", "structure"):
        assert _is_num(ss[k]), (k, ss[k])
    _assert_xy(ss["min_xy"])

    fl = obj["flip"]
    assert set(fl.keys()) == FLIP_KEYS, sorted(set(fl.keys()) ^ FLIP_KEYS)
    for k in ("mean", "weighted_median", "p25", "p75", "p95", "p99", "max",
              "pct_above_01", "pct_above_03", "pct_above_05", "ppd"):
        assert _is_num(fl[k]), (k, fl[k])
    _assert_xy(fl["max_xy"])

    ed = obj["edges"]
    assert set(ed.keys()) == EDGE_KEYS, sorted(set(ed.keys()) ^ EDGE_KEYS)
    for k in ("iou", "precision", "recall", "chamfer_mean_px", "chamfer_max_px",
              "mean_h_drift_px", "mean_v_drift_px", "max_gap_delta_px"):
        assert _is_num(ed[k]), (k, ed[k])
    for k in ("h_lines", "v_lines"):
        v = ed[k]
        assert isinstance(v, list) and len(v) == 2 and all(_is_int(c) and c >= 0 for c in v), (k, v)
    assert _is_int(ed["border_clip_mask"]) and _is_int(ed["truncation_hits"])

    regions = obj["regions"]
    assert isinstance(regions, list), regions
    for r in regions:
        assert isinstance(r, dict), r
        assert set(r.keys()) == REGION_KEYS, sorted(set(r.keys()) ^ REGION_KEYS)
        for k in ("id", "x", "y", "w", "h", "area_px", "changed_px",
                  "shift_dx", "shift_dy", "clipped_edges"):
            assert _is_int(r[k]), (k, r[k])
        for k in ("flip_mean", "flip_p95", "ssim_min"):
            assert _is_num(r[k]), (k, r[k])
    assert _is_int(obj["regions_total"]) and obj["regions_total"] >= len(regions)
    assert isinstance(obj["vlm_ran"], bool), obj["vlm_ran"]
    if obj["vlm_ran"]:
        assert isinstance(obj["vlm_analysis"], str) and obj["vlm_analysis"], obj["vlm_analysis"]
    else:
        assert obj["vlm_analysis"] is None, obj["vlm_analysis"]
    art = obj["artifacts"]
    assert isinstance(art, dict) and set(art.keys()) == {"heatmap", "composite"}, art
    for k in ("heatmap", "composite"):
        assert art[k] is None or isinstance(art[k], str), (k, art[k])


def assert_analyze_schema(obj: dict):
    assert isinstance(obj, dict), obj
    assert set(obj.keys()) == ANALYZE_KEYS, sorted(set(obj.keys()) ^ ANALYZE_KEYS)
    assert _is_int(obj["width"]) and obj["width"] > 0
    assert _is_int(obj["height"]) and obj["height"] > 0
    assert _is_num(obj["edge_density"])
    assert _is_int(obj["edge_px"]) and obj["edge_px"] >= 0
    luma = obj["luma"]
    assert set(luma.keys()) == {"mean", "min", "max", "contrast_std"}, luma
    assert all(_is_num(v) for v in luma.values()), luma
    tonal = obj["tonal"]
    assert set(tonal.keys()) == {"dark_pct", "bright_pct"}, tonal
    assert all(_is_num(v) for v in tonal.values()), tonal
    margins = obj["margins"]
    assert set(margins.keys()) == {"top", "bottom", "left", "right"}, margins
    assert all(_is_int(v) and v >= 0 for v in margins.values()), margins
    lines = obj["lines"]
    assert set(lines.keys()) == {"horizontal", "vertical"}, lines
    assert all(_is_int(v) and v >= 0 for v in lines.values()), lines
    assert _is_int(obj["border_clip_mask"]) and _is_int(obj["truncation_hits"])


def assert_pixel_diff_matches(actual: dict, expected: dict, tol: float = 1e-4):
    for k in ("total_pixels", "changed_pixels", "changed_gt_tol", "max_abs_diff"):
        assert actual[k] == expected[k], f"{k}: server={actual[k]} oracle={expected[k]}"
    assert actual["max_diff_xy"] == expected["max_diff_xy"], (
        actual["max_diff_xy"], expected["max_diff_xy"])
    assert actual["histogram"] == expected["histogram"], (
        actual["histogram"], expected["histogram"])
    assert actual["tonal_clip"] == expected["tonal_clip"], (
        actual["tonal_clip"], expected["tonal_clip"])
    for k in ("changed_pct", "mae_rgb", "rmse_rgb", "psnr_db"):
        assert abs(float(actual[k]) - float(expected[k])) < tol, (
            f"{k}: server={actual[k]} oracle={expected[k]}")
    for k in ("mae_channels", "bias_channels"):
        for i in range(4):
            assert abs(float(actual[k][i]) - float(expected[k][i])) < tol, (
                f"{k}[{i}]: server={actual[k][i]} oracle={expected[k][i]}")


def parse_json_stdout(stdout: str):
    text = stdout.strip()
    assert text, "CLI produced empty stdout"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        assert start >= 0 and end > start, f"No JSON object in stdout: {text!r}"
        return json.loads(text[start:end + 1])


def tool_call_is_error(resp: dict) -> bool:
    if "error" in resp:
        return True
    result = resp.get("result")
    return isinstance(result, dict) and result.get("isError") is True


def expect_http_status(base: str, method: str, path: str, expected_code: int):
    req = urllib.request.Request(f"{base}{path}", method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            code = resp.status
    except urllib.error.HTTPError as e:
        code = e.code
    assert code == expected_code, f"{method} {path}: expected {expected_code}, got {code}"


# ---------------------------------------------------------------------------
# HTTP lazy server helper
# ---------------------------------------------------------------------------

class LazyServer:
    def __init__(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [SERVER, "--lazy", TINY_M3K, TINY_M3T, str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 15.0
        health = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise AssertionError(f"HTTP server exited early ({self.proc.returncode}): {out}")
            try:
                st, raw, _, _ = http_request("GET", f"{self.base}/health", timeout=2)
                if st == 200:
                    health = json.loads(raw)
                    break
            except Exception:
                pass
            time.sleep(0.05)
        assert health is not None, "HTTP server did not become healthy"
        assert health.get("status") == "ok", health
        assert health.get("loaded") is False, f"Expected lazy 0-VRAM health: {health}"
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        return False

    def health(self) -> dict:
        _, raw, _, _ = http_request("GET", f"{self.base}/health", timeout=5)
        return json.loads(raw)

    def compare(self, ref_path: str, cand_path: str, **opts) -> dict:
        payload = {"ref": ref_path, "cand": cand_path}
        payload.update(opts)
        status, raw, _, _ = http_request(
            "POST", f"{self.base}/v1/compare", payload=payload, timeout=60
        )
        assert status == 200, f"POST /v1/compare status {status}"
        obj = json.loads(raw)
        assert_compare_schema(obj)
        return obj

    def analyze(self, image_path: str, **opts) -> dict:
        payload = {"image": image_path}
        payload.update(opts)
        status, raw, _, _ = http_request(
            "POST", f"{self.base}/v1/analyze", payload=payload, timeout=60
        )
        assert status == 200, f"POST /v1/analyze status {status}"
        obj = json.loads(raw)
        assert_analyze_schema(obj)
        return obj


def cli_json(args, timeout: float = 120.0):
    proc = subprocess.run(
        [SERVER, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return proc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_cli_and_artifacts(paths: dict):
    # 1) Standalone --compare with identical images, no .m3k/.m3t args, 0 B VRAM
    proc = cli_json(["--compare", paths["scene"], paths["scene"], "--vlm", "off"])
    assert proc.returncode == 0, f"--compare failed ({proc.returncode}): {proc.stderr}"
    obj = parse_json_stdout(proc.stdout)
    assert_compare_schema(obj)
    assert obj["verdict"] == "pass", obj
    assert obj["exact_match"] is True
    assert obj["ssim"]["mean"] == 1.0, obj["ssim"]
    assert obj["flip"]["mean"] == 0.0, obj["flip"]
    assert obj["edges"]["iou"] == 1.0, obj["edges"]
    assert obj["regions"] == [], obj["regions"]
    assert obj["regions_total"] == 0
    assert obj["vlm_ran"] is False and obj["vlm_analysis"] is None
    assert obj["artifacts"] == {"heatmap": None, "composite": None}
    assert obj["dimensions"]["ref"] == [96, 72] and obj["dimensions"]["cand"] == [96, 72]
    print("PASS CLI --compare identical (0 B VRAM contract, verdict=pass)")

    # 2) Standalone --analyze on solid white image (no .m3k/.m3t args)
    proc = cli_json(["--analyze", paths["solid_white"]])
    assert proc.returncode == 0, f"--analyze failed ({proc.returncode}): {proc.stderr}"
    an = parse_json_stdout(proc.stdout)
    assert_analyze_schema(an)
    assert (an["width"], an["height"]) == (40, 30)
    assert an["edge_px"] == 0 and an["edge_density"] == 0.0
    assert an["luma"]["mean"] == 255.0 and an["luma"]["min"] == 255.0 and an["luma"]["max"] == 255.0
    assert abs(an["luma"]["contrast_std"]) < 1e-6
    assert an["tonal"]["dark_pct"] == 0.0 and an["tonal"]["bright_pct"] == 100.0
    assert an["margins"] == {"top": 30, "bottom": 30, "left": 40, "right": 40}
    assert an["lines"] == {"horizontal": 0, "vertical": 0}
    assert an["border_clip_mask"] == 0 and an["truncation_hits"] == 0
    print("PASS CLI --analyze solid image (exact geometry/tonal oracle)")

    # 3) Standalone --analyze detects right-edge clipping
    proc = cli_json(["--analyze", paths["clip_cand"]])
    assert proc.returncode == 0, f"--analyze clip failed: {proc.stderr}"
    an_clip = parse_json_stdout(proc.stdout)
    assert_analyze_schema(an_clip)
    assert (an_clip["width"], an_clip["height"]) == (80, 64)
    assert an_clip["border_clip_mask"] & 8, an_clip
    assert an_clip["edge_px"] > 0 and an_clip["edge_density"] > 0.0
    print("PASS CLI --analyze right-edge border clipping (mask & 8)")

    # 4) --out-heatmap and --out-composite produce valid PNG IHDR files
    hm = paths["out_heatmap"]
    comp = paths["out_composite"]
    for p in (hm, comp):
        if os.path.exists(p):
            os.remove(p)
    proc = cli_json([
        "--compare", paths["tint_ref"], paths["tint_cand"],
        "--vlm", "off", "--out-heatmap", hm, "--out-composite", comp,
    ])
    assert proc.returncode == 0, f"--compare artifacts failed: {proc.stderr}"
    art_obj = parse_json_stdout(proc.stdout)
    assert_compare_schema(art_obj)
    assert art_obj["verdict"] == "diff" and art_obj["exact_match"] is False
    assert art_obj["vlm_ran"] is False and art_obj["vlm_analysis"] is None
    assert isinstance(art_obj["artifacts"]["heatmap"], str) and art_obj["artifacts"]["heatmap"]
    assert isinstance(art_obj["artifacts"]["composite"], str) and art_obj["artifacts"]["composite"]
    assert os.path.isfile(hm), f"Missing heatmap output: {hm}"
    assert os.path.isfile(comp), f"Missing composite output: {comp}"
    hm_w, hm_h, _ = read_png_info(hm)
    cp_w, cp_h, _ = read_png_info(comp)
    ev = art_obj["dimensions"]["evaluated"]
    assert (hm_w, hm_h) == (ev[0], ev[1]), ((hm_w, hm_h), ev)
    assert cp_w > 0 and cp_h > 0
    print(f"PASS CLI --out-heatmap ({hm_w}x{hm_h}) + --out-composite ({cp_w}x{cp_h}) valid PNG")

    # 5) Default resize_mode=fail rejects dimension mismatch with non-zero exit
    proc = cli_json(["--compare", paths["dim64"], paths["dim80"], "--vlm", "off"])
    assert proc.returncode != 0, (
        "Expected non-zero exit for dimension mismatch with default resize_mode=fail; "
        f"got 0 stdout={proc.stdout!r}"
    )
    print("PASS CLI dimension mismatch default fail -> error exit")


def test_http_deterministic(paths: dict):
    with LazyServer() as srv:
        # --- Identical images: vlm=off and vlm=auto (pass must skip VLM, 0 B VRAM) ---
        eq = srv.compare(paths["scene"], paths["scene"], vlm="off")
        assert eq["verdict"] == "pass" and eq["exact_match"] is True
        assert eq["ssim"]["mean"] == 1.0
        assert eq["flip"]["mean"] == 0.0
        assert eq["edges"]["iou"] == 1.0
        assert eq["regions"] == [] and eq["regions_total"] == 0
        assert eq["vlm_ran"] is False and eq["vlm_analysis"] is None
        assert srv.health().get("loaded") is False, "vlm=off must not load GPU"

        eq_auto = srv.compare(paths["scene"], paths["scene"], vlm="auto")
        assert eq_auto["verdict"] == "pass" and eq_auto["exact_match"] is True
        assert eq_auto["vlm_ran"] is False and eq_auto["vlm_analysis"] is None
        assert srv.health().get("loaded") is False, "vlm=auto pass must not load GPU"
        print("PASS HTTP identical compare vlm=off & vlm=auto (0 B VRAM, pass)")

        # --- Exact Pixel Diff oracle: full frame, then ROI + tolerance + ignore ---
        ref_d = paths["diff_ref_img"]
        cand_d = paths["diff_cand_img"]
        ref_b = ref_d.tobytes()
        cand_b = cand_d.tobytes()
        w, h = ref_d.w, ref_d.h

        full = srv.compare(paths["diff_ref"], paths["diff_cand"], vlm="off")
        oracle_full = oracle_pixel_diff(ref_b, cand_b, w, h)
        assert_pixel_diff_matches(full["pixel_diff"], oracle_full)
        assert full["verdict"] == "diff" and full["exact_match"] is False
        assert full["dimensions"] == {
            "ref": [w, h], "cand": [w, h], "evaluated": [w, h], "size_mismatch": False,
        }

        roi = {"x": 5, "y": 3, "w": 44, "h": 30}
        ignore = [
            {"x": 10, "y": 7, "w": 6, "h": 5},
            {"x": 30, "y": 20, "w": 8, "h": 6},
            {"x": 60, "y": 35, "w": 4, "h": 4},  # outside ROI
        ]
        sub = srv.compare(
            paths["diff_ref"], paths["diff_cand"], vlm="off",
            roi=roi, ignore=ignore, tolerance=4,
        )
        oracle_sub = oracle_pixel_diff(ref_b, cand_b, w, h, roi=roi, ignore=ignore, tolerance=4)
        assert_pixel_diff_matches(sub["pixel_diff"], oracle_sub)
        assert sub["pixel_diff"]["changed_gt_tol"] < sub["pixel_diff"]["changed_pixels"]
        assert srv.health().get("loaded") is False
        print("PASS HTTP pixel_diff oracle (MAE/RMSE/PSNR/bias/hist/tonal/tol/ROI/ignore)")

        # --- Wang-2004 SSIM oracle on two synthetic patterns ---
        base = paths["ssim_base_img"]
        tinted = paths["ssim_tint_img"]
        mutated = paths["ssim_mut_img"]
        b_ref = base.tobytes()
        b_tint = tinted.tobytes()
        b_mut = mutated.tobytes()
        sw, sh = base.w, base.h

        res_a = srv.compare(paths["ssim_base"], paths["ssim_tint"], vlm="off")
        ora_a = oracle_ssim(b_ref, b_tint, sw, sh)
        assert abs(res_a["ssim"]["mean"] - ora_a["mean"]) < 1e-3, (
            res_a["ssim"]["mean"], ora_a["mean"])
        assert res_a["ssim"]["mean"] > 0.9

        s_roi = {"x": 4, "y": 4, "w": 52, "h": 38}
        s_ignore = [{"x": 20, "y": 16, "w": 10, "h": 8}]
        res_b = srv.compare(
            paths["ssim_base"], paths["ssim_mut"], vlm="off",
            roi=s_roi, ignore=s_ignore,
        )
        ora_b = oracle_ssim(b_ref, b_mut, sw, sh, roi=s_roi, ignore=s_ignore)
        assert abs(res_b["ssim"]["mean"] - ora_b["mean"]) < 1e-3, (
            res_b["ssim"]["mean"], ora_b["mean"])
        assert abs(res_b["ssim"]["dssim"] - (1.0 - res_b["ssim"]["mean"]) * 0.5) < 1e-6
        assert res_b["ssim"]["min"] <= res_b["ssim"]["mean"] + 1e-9
        print(
            "PASS HTTP SSIM oracle:",
            f"patternA={res_a['ssim']['mean']:.6f} oracle={ora_a['mean']:.6f};",
            f"patternB={res_b['ssim']['mean']:.6f} oracle={ora_b['mean']:.6f}",
        )

        # --- Constant RGB tint: signed bias + edge invariance ---
        tint = srv.compare(paths["tint_ref"], paths["tint_cand"], vlm="off")
        assert tint["verdict"] == "diff" and tint["exact_match"] is False
        for got, want in zip(tint["pixel_diff"]["bias_channels"], [12.0, -8.0, 4.0, 0.0]):
            assert abs(float(got) - want) < 1e-6, (tint["pixel_diff"]["bias_channels"], want)
        assert tint["edges"]["iou"] > 0.95, tint["edges"]
        assert tint["flip"]["mean"] > 0.0
        assert tint["flip"]["ppd"] == 67.0
        print("PASS HTTP constant RGB tint (+12R,-8G,+4B) exact bias & IoU>0.95")

        # --- 6 px horizontal button shift: region shift_dx ~ +6 + chamfer > 0.5 ---
        shift = srv.compare(paths["shift_ref"], paths["shift_cand"], vlm="off")
        assert shift["verdict"] == "diff" and shift["exact_match"] is False
        assert shift["edges"]["chamfer_mean_px"] > 0.5, shift["edges"]
        assert len(shift["regions"]) >= 1, shift["regions"]
        reg = shift["regions"][0]
        assert abs(reg["shift_dx"] - 6) <= 1, reg
        assert reg["area_px"] > 0 and reg["changed_px"] > 0
        assert shift["regions_total"] >= len(shift["regions"])
        print("PASS HTTP 6px button shift: shift_dx =", reg["shift_dx"],
              "chamfer =", round(shift["edges"]["chamfer_mean_px"], 3))

        # --- Right-edge border clipping ---
        clip = srv.compare(paths["clip_ref"], paths["clip_cand"], vlm="off")
        assert clip["verdict"] == "diff"
        assert clip["edges"]["border_clip_mask"] & 8, clip["edges"]
        print("PASS HTTP right-edge clipping: border_clip_mask =",
              hex(clip["edges"]["border_clip_mask"]))

        # --- Ignore rectangle covering a defect -> exact pass ---
        ign = srv.compare(
            paths["ignore_ref"], paths["ignore_cand"], vlm="off",
            ignore=[paths["ignore_rect"]],
        )
        assert ign["verdict"] == "pass", ign
        assert ign["exact_match"] is True
        assert ign["pixel_diff"]["changed_pixels"] == 0
        assert ign["pixel_diff"]["changed_gt_tol"] == 0
        assert ign["ssim"]["mean"] == 1.0
        assert ign["flip"]["mean"] == 0.0
        assert ign["edges"]["iou"] == 1.0
        assert ign["regions"] == [] and ign["regions_total"] == 0
        # Sanity: without ignore the same fixture is a diff
        ign_none = srv.compare(paths["ignore_ref"], paths["ignore_cand"], vlm="off")
        assert ign_none["verdict"] == "diff" and ign_none["exact_match"] is False
        print("PASS HTTP ignore rect covers defect -> verdict=pass exact_match=True")

        # --- Region cap (max_regions) on two disjoint defects ---
        multi = srv.compare(paths["multi_ref"], paths["multi_cand"], vlm="off")
        assert multi["regions_total"] >= 2, multi["regions_total"]
        assert len(multi["regions"]) == multi["regions_total"]
        capped = srv.compare(paths["multi_ref"], paths["multi_cand"], vlm="off", max_regions=1)
        assert capped["regions_total"] >= 2, capped["regions_total"]
        assert len(capped["regions"]) == 1, capped["regions"]
        print("PASS HTTP max_regions caps reported regions (total",
              capped["regions_total"], "reported 1)")

        # --- Dimension mismatch: overlap / pad / scale all succeed with size_mismatch=True ---
        for mode in ("overlap", "pad", "scale"):
            dim = srv.compare(paths["dim64"], paths["dim80"], vlm="off", resize_mode=mode)
            assert dim["dimensions"]["size_mismatch"] is True, dim["dimensions"]
            assert dim["dimensions"]["ref"] == [64, 64]
            assert dim["dimensions"]["cand"] == [80, 64]
            ev = dim["dimensions"]["evaluated"]
            assert ev[0] > 0 and ev[1] > 0, ev
            assert dim["verdict"] in ("pass", "diff")
        print("PASS HTTP resize_mode overlap/pad/scale on 64x64 vs 80x64 (size_mismatch=True)")

        # --- Single-image analyze over HTTP (solid, clip, ROI/ignore accepted) ---
        an_solid = srv.analyze(paths["solid_white"])
        assert (an_solid["width"], an_solid["height"]) == (40, 30)
        assert an_solid["edge_px"] == 0 and an_solid["edge_density"] == 0.0
        assert abs(an_solid["luma"]["mean"] - 255.0) < 1e-6
        assert an_solid["tonal"]["bright_pct"] == 100.0 and an_solid["tonal"]["dark_pct"] == 0.0
        assert an_solid["margins"] == {"top": 30, "bottom": 30, "left": 40, "right": 40}
        assert an_solid["lines"] == {"horizontal": 0, "vertical": 0}
        assert an_solid["border_clip_mask"] == 0 and an_solid["truncation_hits"] == 0

        an_roi = srv.analyze(
            paths["solid_white"], roi={"x": 5, "y": 5, "w": 20, "h": 10},
            ignore=[{"x": 0, "y": 0, "w": 1, "h": 1}],
        )
        assert (an_roi["width"], an_roi["height"]) == (40, 30)
        assert an_roi["luma"]["min"] == 255.0 and an_roi["luma"]["max"] == 255.0

        an_clip = srv.analyze(paths["clip_cand"])
        assert (an_clip["width"], an_clip["height"]) == (80, 64)
        assert an_clip["border_clip_mask"] & 8, an_clip
        assert an_clip["edge_px"] > 0 and an_clip["edge_density"] > 0.0
        assert an_clip["luma"]["min"] < an_clip["luma"]["max"]
        assert an_clip["tonal"]["bright_pct"] > 0.0
        print("PASS HTTP /v1/analyze solid + ROI/ignore + clipping fixture")

        # --- HTTP method enforcement + final 0 B VRAM check ---
        expect_http_status(srv.base, "GET", "/v1/compare", 405)
        expect_http_status(srv.base, "GET", "/v1/analyze", 405)
        health = srv.health()
        assert health.get("loaded") is False, f"Deterministic pipeline loaded GPU: {health}"
        print("PASS HTTP GET /v1/compare & /v1/analyze -> 405; /health loaded=false (0 B VRAM)")


def test_mcp_stdio(paths: dict):
    client = StdioMCP([SERVER, "--mcp", TINY_M3K, TINY_M3T])
    try:
        init = client.request("initialize", {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test_compare", "version": "1.0"},
        }, timeout=10)
        assert "error" not in init, init
        assert init.get("result", {}).get("serverInfo", {}).get("name") == "molmo3", init
        client.notify("notifications/initialized")

        tl = client.request("tools/list", {}, timeout=10)
        verify_tools_list(tl)
        names = {t.get("name") for t in tl.get("result", {}).get("tools", [])}
        assert {"compare", "analyze"} <= names, names
        print("PASS stdio tools/list includes compare + analyze (8 tools)")

        st0 = get_status_obj(client.request("tools/call", {"name": "status", "arguments": {}}, timeout=10))
        assert st0.get("loaded") is False, st0

        # compare (vlm off) via MCP tool
        cmp_resp = client.request("tools/call", {
            "name": "compare",
            "arguments": {
                "ref": paths["scene"],
                "cand": paths["scene"],
                "vlm": "off",
            },
        }, timeout=60)
        cmp_text = tool_call_result_text(cmp_resp)
        cmp_obj = json.loads(cmp_text)
        assert_compare_schema(cmp_obj)
        assert cmp_obj["verdict"] == "pass" and cmp_obj["exact_match"] is True
        assert cmp_obj["vlm_ran"] is False and cmp_obj["vlm_analysis"] is None

        # analyze via MCP tool
        an_resp = client.request("tools/call", {
            "name": "analyze",
            "arguments": {"image": paths["solid_white"]},
        }, timeout=60)
        an_obj = json.loads(tool_call_result_text(an_resp))
        assert_analyze_schema(an_obj)
        assert (an_obj["width"], an_obj["height"]) == (40, 30)
        assert an_obj["edge_px"] == 0

        # Explicit resize_mode="fail" on dimension mismatch must return an error
        fail_resp = client.request("tools/call", {
            "name": "compare",
            "arguments": {
                "ref": paths["dim64"],
                "cand": paths["dim80"],
                "vlm": "off",
                "resize_mode": "fail",
            },
        }, timeout=60)
        assert tool_call_is_error(fail_resp), f"Expected isError for resize_mode=fail: {fail_resp}"

        # Status must still report loaded=false (0 B VRAM)
        st1 = get_status_obj(client.request("tools/call", {"name": "status", "arguments": {}}, timeout=10))
        assert st1.get("loaded") is False, f"compare/analyze loaded GPU: {st1}"
        print("PASS stdio compare (vlm off) + analyze + resize_mode=fail error; status loaded=false")

        sd = client.request("shutdown", {}, timeout=10)
        assert "error" not in sd and sd.get("result") == {}, sd
        try:
            rc = client.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            raise AssertionError("Server did not exit after shutdown")
        assert rc == 0, f"Server exited with {rc} after shutdown"
        print("PASS stdio shutdown -> result={} exit 0")
    finally:
        client.close()


def build_fixtures(tmp: str) -> dict:
    paths = {}

    def save(name: str, im: Img):
        p = os.path.join(tmp, name + ".png")
        write_png(p, im.w, im.h, im.tobytes())
        paths[name] = p
        paths[name + "_img"] = im

    scene = make_ui_scene(96, 72)
    save("scene", scene)

    solid_white = solid(40, 30, 255, 255, 255)
    save("solid_white", solid_white)

    # Tint fixture: all channels stay in [0,255] with no clipping.
    tint_cand = tint_image(scene, 12, -8, 4)
    save("tint_ref", scene)
    save("tint_cand", tint_cand)

    shift_ref, shift_cand = make_shift_pair()
    save("shift_ref", shift_ref)
    save("shift_cand", shift_cand)

    clip_ref, clip_cand, clip_rect = make_clip_pair()
    save("clip_ref", clip_ref)
    save("clip_cand", clip_cand)
    paths["clip_rect"] = list(clip_rect)

    # Ignore-rect fixture: defect well inside a generous ignore rectangle.
    ign_ref = make_ui_scene(96, 72)
    ign_cand = ign_ref.clone()
    ign_cand.fill_rect(40, 24, 8, 6, 250, 20, 20)
    save("ignore_ref", ign_ref)
    save("ignore_cand", ign_cand)
    paths["ignore_rect"] = {"x": 24, "y": 10, "w": 40, "h": 34}

    # Two far-apart disjoint defects for max_regions testing.
    multi_ref = solid(96, 72, 30, 34, 44)
    multi_cand = multi_ref.clone()
    multi_cand.fill_rect(8, 10, 8, 8, 250, 240, 200)
    multi_cand.fill_rect(76, 50, 8, 8, 250, 240, 200)
    save("multi_ref", multi_ref)
    save("multi_cand", multi_cand)

    # Diff oracle pair
    diff_ref, diff_cand = make_diff_oracle_pair(64, 40)
    save("diff_ref", diff_ref)
    save("diff_cand", diff_cand)

    # SSIM fixture patterns (64x48)
    s_ref = make_ui_scene(64, 48)
    s_tint = tint_image(s_ref, 12, -8, 4)
    s_mut = s_ref.clone()
    s_mut.fill_rect(30, 18, 18, 14, 80, 170, 110)
    s_mut.fill_rect(4, 30, 10, 8, 240, 80, 60)
    save("ssim_base", s_ref)
    save("ssim_tint", s_tint)
    save("ssim_mut", s_mut)

    # Dimension mismatch: 64x64 vs 80x64 (same left 64 columns)
    dim64_base = solid(64, 64, 35, 40, 52)
    dim64_base.fill_rect(10, 10, 24, 18, 190, 196, 206)
    # Rebuild 80-wide buffer row by row so pattern sits in the left 64 columns.
    buf = bytearray(80 * 64 * 4)
    for y in range(64):
        src = dim64_base.pix[y * 64 * 4:(y + 1) * 64 * 4]
        dst_off = y * 80 * 4
        buf[dst_off:dst_off + 64 * 4] = src
        for x in range(64, 80):
            off = dst_off + x * 4
            buf[off:off + 4] = bytes([35, 40, 52, 255])
    dim80 = Img(80, 64, bytes(buf))
    save("dim64", dim64_base)
    save("dim80", dim80)

    paths["out_heatmap"] = os.path.join(tmp, "out_heatmap.png")
    paths["out_composite"] = os.path.join(tmp, "out_composite.png")
    return paths


def test_hardening(paths: dict):
    # 1. CLI --ppd JSON injection & bad --tolerance rejected cleanly (exit != 0)
    img0 = paths["ssim_base"]
    p_inj = subprocess.run(
        [SERVER, "--compare", img0, img0, "--ppd", '67,"vlm":"always"'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10,
    )
    assert p_inj.returncode != 0, f"Expected CLI --ppd injection rejected: {p_inj.stdout}"

    p_tol = subprocess.run(
        [SERVER, "--compare", img0, img0, "--tolerance", "bad"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10,
    )
    assert p_tol.returncode != 0, f"Expected CLI --tolerance bad rejected: {p_tol.stdout}"

    # 2. CLI scientific notation --ppd 6.7e1 works & sets flip.ppd == 67.0
    p_sci = subprocess.run(
        [SERVER, "--compare", img0, img0, "--ppd", "6.7e1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
    )
    assert p_sci.returncode == 0, p_sci.stderr
    obj_sci = json.loads(p_sci.stdout)
    assert abs(obj_sci["flip"]["ppd"] - 67.0) < 1e-3, obj_sci["flip"]

    # 3. Unwritable out_heatmap path fails instead of silently returning null
    p_bad_out = subprocess.run(
        [SERVER, "--compare", img0, img0,
         "--out-heatmap", "/nonexistent_dir_xyz/heat.png"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15,
    )
    assert p_bad_out.returncode != 0, "Expected non-zero exit when out_heatmap write fails"

    # 4. Huge max_regions (4_000_000_000) safely bounded by math upper bound (no DoS mmap)
    #    & non-array ignore / out-of-bounds ROI rejected cleanly via HTTP
    def req_json(method: str, url: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace")

    with LazyServer() as srv:
        st, body = req_json("POST", f"{srv.base}/v1/compare", {
            "ref": img0, "cand": img0, "vlm": "off",
            "max_regions": 4000000000,
        })
        assert st == 200 and body["verdict"] == "pass", (st, body)

        st_ign, _ = req_json("POST", f"{srv.base}/v1/compare", {
            "ref": img0, "cand": img0, "vlm": "off",
            "ignore": {"x": 0, "y": 0, "w": 4, "h": 4},
        })
        assert st_ign == 400, f"Expected 400 on non-array ignore, got {st_ign}"

        st_roi, _ = req_json("POST", f"{srv.base}/v1/compare", {
            "ref": img0, "cand": img0, "vlm": "off",
            "roi": {"x": 0, "y": 0, "w": 9999, "h": 10},
        })
        assert st_roi == 400, f"Expected 400 on out-of-bounds ROI, got {st_roi}"

        st_h, hbody = req_json("GET", f"{srv.base}/health")
        assert st_h == 200 and hbody["loaded"] is False, hbody
    print("PASS hardening (CLI injection, scientific ppd, bad out_heatmap, DoS max_regions, non-array ignore, OOB ROI)")


def main():
    ensure_tiny_model()
    os.makedirs("/tmp/opencode", exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="compare_", dir="/tmp/opencode")
    paths = build_fixtures(tmp)
    test_cli_and_artifacts(paths)
    test_http_deterministic(paths)
    test_mcp_stdio(paths)
    test_hardening(paths)
    print("COMPARE_TESTS_PASS")


if __name__ == "__main__":
    main()
