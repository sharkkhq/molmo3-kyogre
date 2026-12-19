#!/usr/bin/env python3
"""Live end-to-end visual verification & throughput benchmark on REAL allenai/Molmo3-8B!"""
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request


def resolve_ui_font() -> str:
    """Find a valid TTF font so ImageMagick renders visible text instead of blank glyph boxes."""
    try:
        out = subprocess.run(
            ["fc-match", "sans", "-f", "%{file}"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if out and os.path.isfile(out):
            return out
    except OSError:
        pass

    preferred = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in preferred:
        if os.path.isfile(path):
            return path

    for root, _dirs, files in os.walk("/usr/share/fonts"):
        for fname in files:
            low = fname.lower()
            if low.endswith(".ttf") and any(k in low for k in ("dejavusans", "notosans", "liberationsans")):
                return os.path.join(root, fname)
    raise RuntimeError("No usable TTF font found for ImageMagick UI screenshot")


def make_ui_screenshot(png_path: str, jpg_path: str):
    """Render a crisp synthetic UI screenshot for visual verification OCR + layout testing."""
    font = resolve_ui_font()
    subprocess.run([
        "magick", "-size", "640x360", "xc:#1e1e2e", "-font", font,
        "-fill", "#cdd6f4", "-pointsize", "28", "-annotate", "+30+50", "Kyogre Inference Settings",
        "-fill", "#f38ba8", "-draw", "roundrectangle 30,80 610,135 8,8",
        "-fill", "#11111b", "-pointsize", "22", "-annotate", "+48+115", "ERROR: Port 8090 already in use",
        "-fill", "#a6e3a1", "-draw", "roundrectangle 30,270 230,325 10,10",
        "-fill", "#11111b", "-pointsize", "22", "-annotate", "+55+305", "Save Changes",
        "-fill", "#45475a", "-draw", "roundrectangle 250,270 400,325 10,10",
        "-fill", "#cdd6f4", "-pointsize", "22", "-annotate", "+285+305", "Cancel",
        "-depth", "8", "PNG32:" + png_path,
    ], check=True)
    subprocess.run(["magick", png_path, "-quality", "92", jpg_path], check=True)
    subprocess.run(["magick", png_path, "-quality", "90", "build/ui_verify_test.webp"], check=True)
    subprocess.run(["magick", png_path, "-quality", "92", "-interlace", "Plane", "build/ui_verify_prog.jpg"], check=True)
    subprocess.run(["magick", png_path, "-depth", "16", "PNG48:build/ui_verify_16bit.png"], check=True)


def post_chat(base: str, messages: list, stream: bool = True, max_tokens: int = 128):
    payload = json.dumps({
        "model": "molmo3-8b",
        "stream": stream,
        "max_tokens": max_tokens,
        "messages": messages,
    }).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    chunks = []
    with urllib.request.urlopen(req, timeout=180) as r:
        if stream:
            for raw in r:
                ln = raw.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data: "):
                    continue
                d = ln[6:]
                if d == "[DONE]":
                    break
                obj = json.loads(d)
                delta = obj["choices"][0]["delta"].get("content", "")
                if delta:
                    if t_first is None:
                        t_first = time.time()
                    chunks.append(delta)
        else:
            obj = json.loads(r.read())
            t_first = time.time()
            chunks.append(obj["choices"][0]["message"]["content"])
    t1 = time.time()
    return "".join(chunks), (t_first - t0) if t_first else (t1 - t0), t1 - t0, len(chunks)


def main():
    png_path = "build/ui_verify_test.png"
    jpg_path = "build/ui_verify_test.jpg"
    make_ui_screenshot(png_path, jpg_path)

    port = 18095
    t_boot0 = time.time()
    proc = subprocess.Popen(
        ["./build/molmo3_server", "models/molmo3-8b.m3k", "models/molmo3-8b.m3t", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        ready = False
        while time.time() - t_boot0 < 60.0:
            line = proc.stdout.readline()
            if not line:
                break
            print("  [server]", line.strip())
            if "MOLMO3_SERVER_READY" in line:
                ready = True
                break
        assert ready, "Molmo3-8B server failed to start"
        print(f"==> Boot + VRAM DMA load time: {time.time() - t_boot0:.2f}s")

        base = f"http://127.0.0.1:{port}"

        # Test 1: Pure text sanity + decode speed benchmark
        print("\n=== Test 1: Text QA (Streaming SSE) ===")
        txt, ttft, tot, ntok = post_chat(base, [
            {"role": "user", "content": "Answer in one short sentence: what is the capital of France?"},
        ], stream=True, max_tokens=48)
        dec_s = max(tot - ttft, 1e-6)
        tps = (ntok - 1) / dec_s if ntok > 1 else 0.0
        print(f"Response ({ntok} chunks, TTFT={ttft*1000:.0f}ms, decode={tps:.1f} tok/s): {txt!r}")
        assert "Paris" in txt, f"Expected Paris in output, got: {txt!r}"

        # Test 2: PNG UI Visual Verification (OCR + layout + colors!)
        print("\n=== Test 2: PNG UI Visual Verification (Streaming SSE) ===")
        b64_png = base64.b64encode(open(png_path, "rb").read()).decode("ascii")
        txt_png, ttft, tot, ntok = post_chat(base, [
            {"role": "system", "content": "You are a concise UI visual verification assistant. Reply in plain text only."},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe this UI screenshot in detail. Read all visible text verbatim, including the heading, any error banner, and every button label with its color."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ]},
        ], stream=True, max_tokens=160)
        dec_s = max(tot - ttft, 1e-6)
        tps = (ntok - 1) / dec_s if ntok > 1 else 0.0
        print(f"Response ({ntok} chunks, TTFT={ttft:.2f}s, decode={tps:.1f} tok/s):\n{txt_png}")
        assert "8090" in txt_png and "Save" in txt_png and "Cancel" in txt_png

        # Test 3: JPEG UI Visual Verification
        print("\n=== Test 3: JPEG UI Visual Verification ===")
        b64_jpg = base64.b64encode(open(jpg_path, "rb").read()).decode("ascii")
        txt_jpg, ttft, tot, ntok = post_chat(base, [
            {"role": "system", "content": "Reply in plain text only, without XML tags."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpg}"}},
                {"type": "text", "text": "Transcribe the exact error text shown in the pink banner."},
            ]},
        ], stream=False, max_tokens=64)
        print(f"Response (total={tot:.2f}s): {txt_jpg!r}")
        assert "8090" in txt_jpg

        # Test 4: Phase 2 Grounding / Pointing (exact pixel coordinates inside button bounding boxes!)
        print("\n=== Test 4: Phase 2 Grounding / Pointing ===")
        txt_save, _, tot, _ = post_chat(base, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                {"type": "text", "text": "Point to the Save Changes button."},
            ],
        }], stream=False, max_tokens=64)
        print(f"Save Changes ({tot:.2f}s): {txt_save!r}")
        assert "<|POINT_" not in txt_save
        pts_save = [(int(x), int(y)) for x, y in re.findall(r"\((\d+),(\d+)\)#\d+", txt_save)]
        assert len(pts_save) == 1, f"Expected 1 Save point, got {pts_save}"
        sx, sy = pts_save[0]
        assert 30 <= sx <= 230 and 270 <= sy <= 325, f"Save point {(sx, sy)} outside [30..230, 270..325]"

        txt_cancel, _, tot, _ = post_chat(base, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                {"type": "text", "text": "Point to the Cancel button."},
            ],
        }], stream=True, max_tokens=64)
        print(f"Cancel SSE   ({tot:.2f}s): {txt_cancel!r}")
        assert "<|POINT_" not in txt_cancel
        pts_cancel = [(int(x), int(y)) for x, y in re.findall(r"\((\d+),(\d+)\)#\d+", txt_cancel)]
        assert len(pts_cancel) == 1, f"Expected 1 Cancel point, got {pts_cancel}"
        cx, cy = pts_cancel[0]
        assert 250 <= cx <= 400 and 270 <= cy <= 325, f"Cancel point {(cx, cy)} outside [250..400, 270..325]"

        txt_both, _, tot, _ = post_chat(base, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                {"type": "text", "text": "Point to all the buttons in this dialog."},
            ],
        }], stream=False, max_tokens=96)
        print(f"All buttons  ({tot:.2f}s): {txt_both!r}")
        pts_both = [(int(x), int(y)) for x, y in re.findall(r"\((\d+),(\d+)\)#\d+", txt_both)]
        assert len(pts_both) == 2, f"Expected 2 button points, got {pts_both}"

        txt_none, _, tot, _ = post_chat(base, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                {"type": "text", "text": "Point to the elephant."},
            ],
        }], stream=False, max_tokens=64)
        print(f"Absent obj   ({tot:.2f}s): {txt_none!r}")
        assert re.findall(r"\((\d+),(\d+)\)#\d+", txt_none) == []

        # Test 5: Multi-format image decoding + local file path / file:// URI loading
        print("\n=== Test 5: WebP file:// URI, Progressive JPEG local path, 16-bit PNG ===")
        webp_path = os.path.abspath("build/ui_verify_test.webp")
        prog_jpg_path = os.path.abspath("build/ui_verify_prog.jpg")
        png16_path = os.path.abspath("build/ui_verify_16bit.png")

        # 5a. WebP via file:// URI (zero base64!)
        txt_webp, _, tot, _ = post_chat(base, [{
            "role": "system",
            "content": "You are a concise UI visual verification assistant. Reply in plain text only.",
        }, {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"file://{webp_path}"}},
                {"type": "text", "text": "Transcribe the exact error text shown in the pink banner."},
            ],
        }], stream=True, max_tokens=64)
        print(f"WebP file://  ({tot:.2f}s): {txt_webp!r}")
        assert "8090" in txt_webp, f"Expected 8090 in WebP response, got: {txt_webp!r}"

        # 5b. Progressive JPEG via raw local file path (zero base64!)
        txt_prog, _, tot, _ = post_chat(base, [{
            "role": "system",
            "content": "You are a concise UI visual verification assistant. Reply in plain text only.",
        }, {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": prog_jpg_path}},
                {"type": "text", "text": "Read the two button labels shown at the bottom."},
            ],
        }], stream=False, max_tokens=64)
        print(f"ProgJPG path  ({tot:.2f}s): {txt_prog!r}")
        assert "Save" in txt_prog and "Cancel" in txt_prog, f"Expected Save/Cancel in progressive JPEG response, got: {txt_prog!r}"

        # 5c. 16-bit PNG via data: URI
        b64_png16 = base64.b64encode(open(png16_path, "rb").read()).decode("ascii")
        txt_png16, _, tot, _ = post_chat(base, [{
            "role": "system",
            "content": "You are a concise UI visual verification assistant. Reply in plain text only.",
        }, {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png16}"}},
                {"type": "text", "text": "Transcribe the exact error text shown in the pink banner."},
            ],
        }], stream=False, max_tokens=64)
        print(f"16-bit PNG    ({tot:.2f}s): {txt_png16!r}")
        assert "8090" in txt_png16, f"Expected 8090 in 16-bit PNG response, got: {txt_png16!r}"

        print("\nMOLMO3_8B_LIVE_VISUAL_VERIFICATION_PASS!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
