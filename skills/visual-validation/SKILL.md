---
name: visual-validation
description: Local visual verification, comparative before/after image diffing, UI inspection, OCR, layout defect checks, and exact pixel pointing using this machine's bare-metal Molmo3-8B server on RX 6700 XT. Use whenever you need to visually inspect a screenshot, compare two screenshots for regressions (Pixel Diff/SSIM/LDR-FLIP/edge geometry), analyze a single image's geometry/clipping, verify rendered UI/CSS/Qt/GTK/web output, check text legibility or layout clipping, locate exact (x, y) pixel coordinates of a UI element to click (especially with the `offscreen` headless GUI sandbox), or run offline local vision checks without cloud vision APIs.
---

# Visual Validation (Molmo3-8B MCP)

Prefer the `molmo3` MCP server (configured in `opencode.jsonc`). It exposes Molmo3-8B directly on the discrete RX 6700 XT with **lazy VRAM**: 0 B VRAM when idle, ~0.9 s load on the first call, automatic unload after 5 min idle. There is no cloud dependency.

## Primary: OpenCode Code Mode MCP

Call tools directly from Code Mode:

```js
// Exact UI coordinates ({width, height, points: [{id, x, y, label}], count, text, ttft_ms, decode_ms})
const pts = await tools.molmo3.point({ image: "/tmp/opencode/shot.png", target: "Save Changes button" })

// Visual QA / layout / clipping / color check
const qa = await tools.molmo3.inspect({ image: "/tmp/opencode/shot.png", prompt: "Read all text and flag clipping" })

// Verbatim text extraction
const text = await tools.molmo3.ocr({ image: "/tmp/opencode/shot.png" })

// Text-only or image question
const ans = await tools.molmo3.ask({ prompt: "What is the status?", image: "/tmp/opencode/shot.png" })

// Deterministic before/after regression diff (Pixel Diff, SSIM, LDR-FLIP, edges/geometry/shift/clipping)
// vlm:"off" = 0 B VRAM; vlm:"auto" (default) wakes GPU only on regressions
const diff = await tools.molmo3.compare({
  ref: "/tmp/opencode/before.png",
  cand: "/tmp/opencode/after.png",
  vlm: "off",                  // "off" | "auto" | "always"
  out_heatmap: "/tmp/opencode/diff_heat.png",
  out_composite: "/tmp/opencode/diff_composite.png",
})

// Deterministic single-image geometry / edge density / margins / lines / tonal / clipping (0 B VRAM)
const geom = await tools.molmo3.analyze({ image: "/tmp/opencode/shot.png" })

// Engine state; unload releases VRAM immediately
const st = await tools.molmo3.status({})
await tools.molmo3.unload({})
```

Inputs:
- `image`/`ref`/`cand`: direct local file path, `file://` URI, or `data:` URI. No base64 boilerplate needed for local files.
- Native 9-format decoding: PNG, JPEG (baseline + progressive), WebP, BMP, GIF, QOI, TIFF, PNM, TGA. Zero ImageMagick.
- Optional `max_tokens` on `inspect`, `ocr`, `point`, `ask`, `compare`; `prompt`/`target`/`ref`/`cand` as required per tool.

## Deterministic Compare & Analyze (0 B VRAM)

`tools.molmo3.compare({ ref, cand, vlm: "off" })` runs the Sapphire `std/image/{metrics,geometry}` stack and returns `{ verdict: "pass"|"diff", exact_match, dimensions, pixel_diff, ssim, flip, edges, regions, regions_total, vlm_ran, vlm_analysis, artifacts }`:
- `pixel_diff`: total/changed/changed_gt_tol/changed_pct, MAE/RMSE/PSNR, per-channel MAE + signed bias, max diff + xy, error histogram, tonal clipping.
- `ssim`: Wang-2004 11×11 Gaussian mean/min/p01/p05/DSSIM + luminance/contrast/structure.
- `flip`: NVIDIA LDR-FLIP mean/median/percentiles/ppd; `edges`: IoU, chamfer distance, line drift, border clip mask, truncation.
- `regions`: clustered diff boxes with `shift_dx`/`shift_dy`, `clipped_edges`, FLIP/SSIM stats.
- Options: `roi` `{x,y,w,h}`, `ignore` `[{x,y,w,h},...]`, `tolerance` (LSB), `resize_mode` (`fail` default / `overlap` / `pad` / `scale`), `ppd` (default 67), `max_regions` (16), `merge_pad` (8), `flip_thresh` (0.12), `out_heatmap`, `out_composite`, `prompt`, `max_tokens`. `vlm:"auto"` wakes Molmo3-8B only on regressions; `"off"` or passing/identical images keep 0 B VRAM.

`tools.molmo3.analyze({ image })` runs deterministic single-image analysis (0 B VRAM) returning `{ width, height, edge_density, edge_px, luma, tonal, margins, lines, border_clip_mask, truncation_hits }`, accepting optional `roi` and `ignore`.

## Headless GUI Loop: `point` + `offscreen.click`

For interactive UI testing, combine Molmo3 pointing with the offscreen sandbox:

1. Launch/screenshot the app with `offscreen` tools.
2. `const { points: [pt] } = await tools.molmo3.point({ image: shotPath, target: "button label" })`.
3. `await tools.offscreen.click({ x: pt.x, y: pt.y })`.
4. Re-screenshot and verify the result with `tools.molmo3.inspect` or `tools.molmo3.ocr`.

Point returns original-image pixel coordinates, so pass `pt.x`/`pt.y` straight to `offscreen.click`.

## Direct CLI & HTTP Fallbacks

One-shot CLI (no server running):

```bash
./build/molmo3_server --point screenshot.png "Save Changes button" models/molmo3-8b.m3k models/molmo3-8b.m3t
./build/molmo3_server --ask screenshot.png "Describe this UI" models/molmo3-8b.m3k models/molmo3-8b.m3t

# Standalone deterministic compare/analyze (no .m3k/.m3t; 0 B VRAM)
./build/molmo3_server --compare before.png after.png --vlm off
./build/molmo3_server --compare before.png after.png --vlm off --out-heatmap heat.png --out-composite composite.png
./build/molmo3_server --analyze screenshot.png
```

HTTP server:

```bash
./build/molmo3_server --lazy models/molmo3-8b.m3k models/molmo3-8b.m3t 8090
```

- `POST /v1/point` — `{ "image": "<path|file://|data:>", "target": "...", "max_tokens": ... }`
- `POST /v1/inspect` — `{ "image": "...", "prompt": "..." }`
- `POST /v1/compare` — `{ "ref": "...", "cand": "...", "vlm": "off|auto|always", ... }` (deterministic at 0 B VRAM when `vlm:"off"` or images pass; `GET` -> 405)
- `POST /v1/analyze` — `{ "image": "...", "roi"?, "ignore"? }` (deterministic 0 B VRAM; `GET` -> 405)
- `POST /v1/chat/completions` — OpenAI-compatible (streaming SSE & non-streaming)
- `POST /v1/unload` — release VRAM
- `POST /mcp` — Streamable HTTP MCP (JSON-RPC 2.0)
- `GET /health` — lazy load state, GPU info

Use `tools.molmo3.compare` for before/after UI regression checks, `tools.molmo3.analyze` for deterministic single-image geometry/clipping audits, `tools.molmo3.point` + `offscreen.click` by default for GUI verification, `inspect`/`ocr` for visual QA; `unload` when finishing a long batch.
