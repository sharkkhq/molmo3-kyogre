# molmo3-sapphire — Bare-Metal Molmo3-8B Inference & MCP Server for OpenCode

A compact, zero-libc, zero-Vulkan, zero-ROCm, zero-ImageMagick bare-metal multimodal inference engine built with [`~/Sharkk/sapphire`](../sapphire) (Sapphire portable assembly, `sapphire.toml`) to run [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) directly on an **AMD Radeon RX 6700 XT (RDNA 2 / Navi 22)** via `/dev/dri/renderD*`, exposed as a local OpenAI-compatible HTTP/SSE + REST API and a native **Model Context Protocol (MCP)** server for **OpenCode V2** visual verification.

## Highlights

- **Single strict-W^X static ELF64 binary (`build/molmo3_server`)**: `not a dynamic executable`, zero libc, **714+** Sapphire contracts statically proven (`0` violations, `0` findings).
- **16 native AMD RDNA 2 (`gfx1030`) Wave32 compute shaders**: Wave32-coalesced affine `Q4_W32` (`5.0 bpw`) LLM decoder, `Q8_W32` (`9.0 bpw`) `lm_head`, pure `F16_W32` 25-layer SigLIP2 ViT + attention-pooling Connector, Phase 2 grounding kernels, exact CPU x87-precomputed RoPE tables, FP16 KV cache (8,192 ctx), and Molmo3's hybrid bidirectional-vision + causal prefill mask (`ENG_PREFILL_CHUNK = 1536`).
- **Zero-libc 9-format multimodal front-end**: native `std/image/` decoders for **PNG (1/2/4/8/16-bit, indexed, gray, interlaced), baseline & progressive JPEG, WebP (VP8/VP8L), BMP, GIF, QOI, TIFF, PNM/PPM/PGM/PAM, and TGA** with EXIF orientation and bilinear resize, Molmo3 multi-crop tiling, 152,064-vocab Qwen2 BPE tokenizer (`.m3t`), RFC 8259 JSON, HTTP/1.1 + SSE, and native MCP JSON-RPC builders. Accepts local file paths, `file://` URIs, and `data:` URIs.
- **Deterministic comparative image analysis (0 B VRAM)**: Sapphire `std/image/metrics` + `std/image/geometry` compute exact **Pixel Diff** (MAE/RMSE/PSNR, signed channel bias, histogram, tonal clipping), **Wang-2004 11×11 Gaussian SSIM**, **NVIDIA LDR-FLIP** (Andersson HPG 2020 PPD-CSF + Hunt-adjusted CIELAB HyAB + feature error), **edge/geometry metrics** (Sobel IoU, chamfer distance, layout-line drift, border clipping, truncation), clustered diff regions with projection shift estimation, Magma heatmap PNG, and annotated comparison composite PNG. `tools.molmo3.compare` runs with `vlm: "off"` or on identical/passing images at **0 B VRAM**; `vlm: "auto"` wakes Molmo3-8B only on regressions for grounded feedback. `tools.molmo3.analyze` performs deterministic single-image geometry/edge/margin/line/tonal/clipping analysis.
- **Lazy VRAM + idle auto-unload**: in `--mcp` and `--lazy` modes the server starts with **< 2 ms startup and 0 B VRAM** (`loaded: false`), loads the RX 6700 XT on the first inference call, and auto-unloads after 5 minutes idle. `unload` releases all VRAM immediately.
- **Discrete GPU enforcement**: `gpu_open_discrete` probes render nodes, preferring the highest `(vram_bytes, cu_count)` with a **>= 1 GiB VRAM floor**, guaranteeing the discrete RX 6700 XT (40 CUs) rather than a 512 MiB integrated GPU.
- **Native MCP server**: `--mcp` stdio (newline-delimited JSON-RPC 2.0) and `POST /mcp` Streamable HTTP, exposing `tools.molmo3.point`, `inspect`, `ocr`, `compare`, `analyze`, `ask`, `status`, and `unload` with valid JSON Schemas.
- **OpenAI-compatible HTTP/SSE + REST + CLI**: `/health`, `/v1/models`, `/v1/chat/completions` (SSE streaming & non-streaming), `/v1/inspect`, `/v1/point`, `/v1/compare`, `/v1/analyze`, `/v1/unload`, `/mcp`, plus one-shot `--ask <image> <prompt>`, `--point <image> <target>`, `--compare <ref> <cand>`, `--analyze <image>`, `--help`, and `--version`.

## Measured on RX 6700 XT

- **Cold boot + VRAM DMA load**: **0.92 s** (or **< 2 ms / 0 B VRAM** in `--mcp` / `--lazy` mode)
- **Text decode throughput**: **42.9 tok/s** (`286 ms` TTFT)
- **Multimodal 640×360 decode**: **37.9 tok/s** (`4.15 s` TTFT across PNG, baseline & progressive JPEG, WebP, and 16-bit PNG)
- **Exact pixel pointing latency**: **4.3–4.4 s** (`tools.molmo3.point` / `/v1/point` / `--point`)

## Quick Start

### 1. Build & Run Verification Suite

```bash
make all          # Builds tools + contract-proves & builds build/molmo3_server
make test         # Runs GPU gate, matmul/ops/attn GPU oracles, tokenizer, image+JPEG, Tiny-Molmo3 E2E, and HTTP/SSE tests
python3 tests/test_mcp.py   # Tests --help/--version, --mcp stdio, HTTP --lazy, /mcp, /v1/chat/completions, /v1/unload
python3 tests/test_compare.py  # Deterministic Pixel Diff/SSIM/FLIP/geometry + compare/analyze CLI/HTTP/MCP (0 B VRAM)
```

### 2. Download & Convert `allenai/Molmo3-8B` (once)

```bash
./tools/download_molmo3.sh models/molmo3-8b-raw
./build/convert_molmo3 models/molmo3-8b-raw models/molmo3-8b.m3k
python3 tools/export_tokenizer.py models/molmo3-8b-raw/tokenizer.json models/molmo3-8b.m3t
```

### 3. Run the Bare-Metal Server

```bash
# Eager HTTP/SSE server (loads weights at boot)
./build/molmo3_server models/molmo3-8b.m3k models/molmo3-8b.m3t 8090

# Lazy HTTP/SSE + REST + Streamable HTTP MCP server (0 B VRAM until first call)
./build/molmo3_server --lazy models/molmo3-8b.m3k models/molmo3-8b.m3t 8090

# Native stdio MCP server (used by opencode.jsonc mcp.servers.molmo3)
./build/molmo3_server --mcp models/molmo3-8b.m3k models/molmo3-8b.m3t

# One-shot CLI
./build/molmo3_server --point screenshot.png "Save Changes button" models/molmo3-8b.m3k models/molmo3-8b.m3t
./build/molmo3_server --ask screenshot.png "Verify the layout" models/molmo3-8b.m3k models/molmo3-8b.m3t

# Deterministic comparison & analysis (no .m3k/.m3t needed; 0 B VRAM with --vlm off or analyze)
./build/molmo3_server --compare before.png after.png --vlm off
./build/molmo3_server --compare before.png after.png --vlm off --out-heatmap heat.png --out-composite composite.png
./build/molmo3_server --analyze screenshot.png
```

Endpoints:
- `GET http://127.0.0.1:8090/health` — status, engine, lazy load state, GPU info
- `GET http://127.0.0.1:8090/v1/models`
- `POST http://127.0.0.1:8090/v1/chat/completions` — streaming SSE & non-streaming JSON, native `image_url` data URIs, `file://` URIs, or local paths
- `POST http://127.0.0.1:8090/v1/inspect` — visual QA / OCR with prompt
- `POST http://127.0.0.1:8090/v1/point` — exact `(x, y)` pixel grounding
- `POST http://127.0.0.1:8090/v1/compare` — deterministic Pixel Diff/SSIM/LDR-FLIP/geometry comparison + optional grounded VLM feedback
- `POST http://127.0.0.1:8090/v1/analyze` — deterministic single-image geometry/edge/margin/line/tonal/clipping analysis (0 B VRAM)
- `POST http://127.0.0.1:8090/v1/unload` — release GPU VRAM
- `POST http://127.0.0.1:8090/mcp` — Streamable HTTP MCP (JSON-RPC 2.0)

### 4. Use Through OpenCode V2

`opencode.jsonc` is preconfigured with the `local-molmo3/molmo3-8b` provider, the `@vision` subagent, and the `mcp.servers.molmo3` local MCP server (`./build/molmo3_server --mcp ...`). In Code Mode, call `tools.molmo3.point`, `tools.molmo3.inspect`, `tools.molmo3.ocr`, `tools.molmo3.compare`, `tools.molmo3.analyze`, `tools.molmo3.ask`, `tools.molmo3.status`, and `tools.molmo3.unload` directly; see `skills/visual-validation/SKILL.md`.

```bash
# Direct CLI visual verification
opencode run --agent vision --model local-molmo3/molmo3-8b --file screenshot.png \
  "Verify the UI layout, read all visible text verbatim, and list any clipping or alignment issues."

# Or run the live 8B verification script
python3 tests/test_molmo3_8b_live.py
```

## Repository Layout

- `docs/architecture.md` — Full hardware/VRAM/shader/Molmo3 design & MCP integration specification
- `src/gpu_dispatch.asm` — Fast RDNA 2 PM4 compute dispatch (GL2-hot L1 barriers), CP-DMA & discrete GPU selection
- `src/shaders/{matmul,ops,attn}.asm` — 16 portable RDNA 2 compute shaders
- `src/m3k_format.asm` / `tools/m3k_format.h` — `.m3k` weight & `.m3t` tokenizer binary layouts
- `src/tokenizer.asm` — Zero-libc Qwen2/Molmo3 BPE tokenizer
- `src/image_prep.asm` / `src/image_decode.asm` — Molmo3 tiling, bilinear resize, and native 9-format `std/image/` decoder
- `std/image/metrics.asm` / `std/image/geometry.asm` (in `~/Sharkk/sapphire/std/image/`) — deterministic Pixel Diff, Wang-2004 SSIM, LDR-FLIP + Magma, edge/geometry analysis, region clustering, and composite rendering
- `src/engine.asm` — Full Molmo3 GPU inference engine (ViT + Connector + Qwen3 + KV cache)
- `src/mcp.asm` — Contract-verified JSON-RPC 2.0 MCP builders (8 tools) and `<points>` coordinate parser
- `src/molmo3_server.asm` — Standalone HTTP/SSE + MCP + one-shot CLI server binary (`compare`/`analyze` deterministic paths at 0 B VRAM)
- `tools/` — Streaming shard-by-shard converter, tokenizer exporter, downloader, and Tiny-Molmo3 FP64 oracle
- `tests/` — Live RX 6700 XT kernel, tokenizer, image/JPEG, Tiny-Molmo3 E2E, HTTP/SSE, MCP, deterministic `test_compare.py`, and live 8B tests
- `skills/visual-validation/SKILL.md` — Agent skill for MCP visual validation and `offscreen.click` loops
- `opencode.jsonc` — OpenCode V2 local provider, `vision` subagent, and `molmo3` MCP server configuration
