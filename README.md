# molmo3-kyogre — Bare-Metal Molmo3-8B Inference Engine for OpenCode

A **76 KiB**, zero-libc, zero-Vulkan, zero-ROCm bare-metal multimodal inference engine built with [`~/Projects/kyogre`](../kyogre) to run [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) directly on an **AMD Radeon RX 6700 XT (RDNA 2 / Navi 22)** via `/dev/dri/renderD*`, exposed as a local OpenAI-compatible HTTP/SSE server for **OpenCode V2** visual verification.

## Highlights

- **Single 76 KiB static ELF64 binary (`build/molmo3_server`)**: `not a dynamic executable`, zero libc, **228/228** Kyogre contracts statically proven (`0` violations, `0` findings).
- **14 native AMD RDNA 2 (`gfx1030`) Wave32 compute shaders**: Wave32-coalesced affine `Q4_W32` (`5.0 bpw`) LLM decoder, `Q8_W32` (`9.0 bpw`) `lm_head`, pure `F16_W32` 25-layer SigLIP2 ViT + attention-pooling Connector, exact CPU x87-precomputed RoPE tables, FP16 KV cache (16,384 ctx), and Molmo3's hybrid bidirectional-vision + causal prefill mask.
- **Zero-libc multimodal front-end**: Built-in Base64 decoder, RFC 2083 PNG decoder, Baseline JPEG (`SOF0`, 4:2:0 / 4:4:4 / Grayscale) decoder, bilinear resizer, Molmo3 multi-crop tiling, 152,064-vocab Qwen2 BPE tokenizer (`.m3t`), and HTTP/1.1 + RFC 8259 JSON + UTF-8-safe SSE streamer.
- **Measured live on RX 6700 XT**:
  - Cold boot + 5.6 GiB pure-VRAM CP-DMA upload: **0.78 s**
  - Text decode throughput: **16.5 tok/s** (`403 ms` TTFT)
  - 640×360 UI screenshot visual verification (PNG & JPEG): **7.7 s** TTFT, **12.8 tok/s** decode, verbatim OCR + layout + button color reporting directly through `opencode run --agent vision`.

## Quick Start

### 1. Build & Run Verification Suite

```bash
make all          # Builds tools + contract-proves & builds build/molmo3_server
make test         # Runs GPU gate, matmul/ops/attn GPU oracles, tokenizer, image+JPEG, Tiny-Molmo3 E2E, and HTTP/SSE tests
```

### 2. Download & Convert `allenai/Molmo3-8B` (once)

```bash
./tools/download_molmo3.sh models/molmo3-8b-raw
./build/convert_molmo3 models/molmo3-8b-raw models/molmo3-8b.m3k
python3 tools/export_tokenizer.py models/molmo3-8b-raw/tokenizer.json models/molmo3-8b.m3t
```

### 3. Run the Bare-Metal Server

```bash
./build/molmo3_server models/molmo3-8b.m3k models/molmo3-8b.m3t 8090
```

Endpoints:
- `GET http://127.0.0.1:8090/health`
- `GET http://127.0.0.1:8090/v1/models`
- `POST http://127.0.0.1:8090/v1/chat/completions` (streaming SSE & non-streaming JSON, PNG & baseline JPEG `image_url` data URIs)

### 4. Use Through OpenCode V2

`opencode.jsonc` is preconfigured with the `local-molmo3/molmo3-8b` provider and `@vision` subagent:

```bash
# Direct CLI visual verification
opencode run --agent vision --model local-molmo3/molmo3-8b --file screenshot.png \
  "Verify the UI layout, read all visible text verbatim, and list any clipping or alignment issues."

# Or run the live 8B verification script
python3 tests/test_molmo3_8b_live.py
```

## Repository Layout

- `docs/architecture.md` — Full hardware/VRAM/shader/Molmo3 design specification
- `src/gpu_dispatch.asm` — Fast RDNA 2 PM4 compute dispatch (GL2-hot L1 barriers) & CP-DMA
- `src/shaders/{matmul,ops,attn}.asm` — 14 portable RDNA 2 compute shaders
- `src/m3k_format.asm` / `tools/m3k_format.h` — `.m3k` weight & `.m3t` tokenizer binary layouts
- `src/tokenizer.asm` — Zero-libc Qwen2/Molmo3 BPE tokenizer
- `src/image_prep.asm` / `src/jpeg.asm` — Molmo3 tiling, bilinear resize, and baseline JPEG decoder
- `src/engine.asm` — Full Molmo3 GPU inference engine (ViT + Connector + Qwen3 + KV cache)
- `src/molmo3_server.asm` — Standalone OpenAI-compatible HTTP/SSE server binary
- `tools/` — Streaming shard-by-shard converter, tokenizer exporter, downloader, and Tiny-Molmo3 FP64 oracle
- `tests/` — Live RX 6700 XT kernel, tokenizer, image/JPEG, Tiny-Molmo3 E2E, HTTP/SSE, and live 8B tests
- `opencode.jsonc` — OpenCode V2 custom local provider & `vision` subagent configuration
