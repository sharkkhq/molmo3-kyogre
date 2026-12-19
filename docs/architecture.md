# Bare-Metal Molmo3-8B Inference Engine (Sapphire / AMD RDNA 2)

A zero-libc, zero-Vulkan, zero-ROCm, zero-ImageMagick bare-metal multimodal inference engine built with [`~/Projects/sapphire`](../../sapphire) (`sapphire.toml`, strict-W^X ELF64, **714** statically proven contracts) to run [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) locally on an **AMD Radeon RX 6700 XT (Navi 22 / RDNA 2, 12 GiB VRAM, 40 CUs, Wave32)** + **AMD Ryzen 9 7950X**, exposed as a local OpenAI-compatible HTTP/SSE+REST server and a native Model Context Protocol (MCP) server for **OpenCode V2** visual verification.

Design rubber-ducked across **Gemini 4 Neon**, **Gemini 4 Carbon**, and **Gemini 4 Hydrogen**.

---

## 1. Hardware & Memory Budget (12 GiB VRAM Ceiling, ~10.8 GiB Safe Budget)

| Allocation | Contents | Format | Size |
| :--- | :--- | :--- | ---: |
| `BO_VISION` (VRAM) | SigLIP2 ViT 25L (`382M`) + Connector (`115M`) + Grounding (`20M`) | `F16_W32` + `F32` norms/biases | `988 MiB` |
| `BO_LLM_A` (VRAM) | Qwen3-8B Decoder Layers `0..17` (`3.473B`) | `Q4_W32` (`5.0 bpw`) + `F32` norms | `2,071 MiB` |
| `BO_LLM_B` (VRAM) | Qwen3-8B Decoder Layers `18..35` (`3.473B`) | `Q4_W32` (`5.0 bpw`) + `F32` norms | `2,071 MiB` |
| `BO_LMHEAD` (VRAM) | `lm_head` (`152,064 × 4096`) + `ln_f` | `Q8_W32` (`9.0 bpw`) + `F32` norm | `669 MiB` |
| `BO_KV` (VRAM) | 36L × 2 (K,V) × 8 KV heads × 128 dim × `8,192` ctx | `FP16` (`144 KiB/tok`) | `1,152 MiB` |
| `BO_SCRATCH` (VRAM) | Shared ViT / Prefill (`M_chunk=1536`) activations + RoPE tables | `FP32` / `FP16` | `288 MiB` |
| `BO_CODE` + `BO_IO` | RDNA 2 shaders (VRAM) + `64 MiB` staging/PM4/IO ring (GTT) | Native GFX10.3 + GTT | `65 MiB` |
| **VRAM Total** | **Full Molmo3-8B @ 8,192 Context** | | **`~7.14 GiB`** |
| Host RAM (`mmap`) | `wte` (`embedding` + `new_embedding`, `152,064 × 4096`) + `.m3t` | `Q8_ROW` (`~669 MiB`) + `11 MiB` | `~680 MiB` |

All GPU weight/KV/scratch BOs are allocated with `GPU_MEM_DEVICE_LOCAL` **only** (`NO_CPU_ACCESS`) to prevent Linux TTM silent GTT fallback, and uploaded from `BO_IO` via `PKT3_DMA_DATA`.

**Discrete GPU enforcement**: `gpu_open_discrete` probes all DRM render nodes and selects the device with the highest `(vram_bytes, cu_count)` subject to a **>= 1 GiB VRAM floor**, rejecting 512 MiB integrated GPUs. In `--mcp` / `--lazy` modes no GPU context or VRAM is created at startup: the server starts in **< 2 ms with 0 B VRAM** (`loaded: false`), loads on the first inference call (~0.9 s), and auto-unloads after 5 minutes idle.

---

## 2. Quantization & Wave32-Coalesced `.m3k` Weight Formats

Every Qwen3-8B linear dimension (`1024, 4096, 6144, 12288, 24576, 152064`) is a multiple of 128. Offline conversion pads ViT `4304 -> 4320` (`135×32`) and `588 -> 608` (`19×32`) with zeros so every matrix multiply is an exact multiple of 32.

- **`Q4_W32` (Affine Planar 4-bit, `5.00 bpw`, group=32)**:
  - Each 32-weight group encodes $w_i = q_i \cdot s + m$ with unsigned $q_i \in \{0..15\}$ and IEEE FP16 `(s, m)`.
  - Planar Wave32 layout:
    - `q_data`: `[N/32][K/32][sub_k=4][lane=32]` of `u32` (8 consecutive K-nibbles per `u32`).
    - `sm_data`: `[N/32][K/32][lane=32]` of `u32 = pack_f16(scale, min)`.
  - Every `load32` across Wave32 reads one exact 128 B cache line with 100% coalescing and zero per-weight `-8.0` bias ops.
- **`Q8_W32` (Biased Planar 8-bit, `9.00 bpw`, group=32)** for `lm_head`:
  - `q_data`: `[N/32][K/32][sub_k=8][lane=32]` of `u32` (4× `u8 = q_s8 + 128`).
  - `s_data`: `[N/32][K/32][lane=32]` of `f32` `scale` (`min = -128 * scale` folded once per 32 weights).
- **`F16_W32` (Packed FP16, `16.0 bpw`)** for ViT, Connector, and Grounding:
  - `[N/32][K/2][lane=32]` of `u32 = pack_f16(w_{2k}, w_{2k+1})`.
- **`F32`** for all LayerNorm/RMSNorm weights, biases, and positional embeddings.
- **64-bit Tensor Base Passing**: Host passes exact `bo.gpu_va + tensor_off64` in `buf_va[0..3]`, so every shader starts at `vOff = 0` and stays far under the 4 GiB `u32` offset ceiling.

---

## 3. Sapphire / RDNA 2 Critical Invariants

0. **Strict W^X ELF64 & Proven Contracts**: Built with `~/Projects/sapphire` via `sapphire.toml` (`molmo3 = "src"`). The standalone executable is emitted through `std/elf64_exe.asm` with W^X segments (`not a dynamic executable`, zero libc); every routine carries a Sapphire machine-checked contract (`inputs`, `outputs`, `clobbers`, `stack_max`, `stack_net`) — **695+** contracts proven with `0` violations and `0` findings.
1. **Custom `emit_fast_dispatch` (over `std/gpu/amd/pm4.asm`)**: Do *not* use `amd_cs_emit_dispatch_flags(..., L1_ONLY)` from `std/gpu/amd/compute.asm:178` because it emits `GCR_GL2_INV` without `GCR_GL2_WB` at dispatch start (discarding dirty GL2 lines) and flushes the shader I-cache on every dispatch. Instead:
   - Flush `GLI | GLK | GLV | GL1 | GL2_WB | GL2_INV` once at IB start.
   - Emit `CS_PARTIAL_FLUSH` + `ACQUIRE_MEM(GCR_GLK_INV | GCR_GLV_INV | GCR_GL1_INV)` between dependent dispatches (keeping 4 MiB GL2 + 96 MiB Infinity Cache + I-cache hot).
   - Emit `CS_PARTIAL_FLUSH` + `ACQUIRE_MEM(GCR_GL2_WB | GCR_GL2_INV)` once at IB end and pad IB to 8 dwords (`amd_pm4_emit_pad_align`).
2. **Wave Occupancy over Immediate `s_waitcnt`**: `rdna.asm` emits `s_waitcnt vmcnt(0)` / `lgkmcnt(0)` immediately after every `load32` / `load_shared32`. Keep `max_vreg <= 47` (`FULLREGS <= 56`) and `shared <= 4.6 KiB` to sustain 18–20 waves/SIMD32.
3. **Uniform Barriers**: Every `if`/`while` surrounding `barrier` must be workgroup-uniform (`s_cbranch_execz` skips the entire body if a wave's exec mask is 0).
4. **Exact RoPE Tables**: Precompute `f64 -> f32` `(cos, sin)` on CPU at startup (avoid RDNA 2 quarter-rate `v_sin_f32`/`v_cos_f32` precision drift at `theta=1e6`).
5. **Absolute Timeout in `amdgpu_wait_cs`**: Always pass `AMDGPU_TIMEOUT_INFINITE` (`-1`) or `clock_monotonic_ns() + delta`.
6. **Shader IR Limits**: Compute shaders support `uniform @ 0..7` (`s8..s15`), `buffer @ 0..3` (`s0..s7`), `if`/`while` compare two vregs only, `[off]` is a bare vreg, hoist integer constants `> 64` into VGPRs outside hot loops.

---

## 4. Molmo3-8B Exact Model Invariants

- **Vision Encoder**: 25-layer SigLIP2 ViT (`378×378`, patch 14, `27×27=729` patches/crop, up to 9 crops), `LayerNorm(1152, 1e-6)`, 16 heads × 72, `gelu_pytorch_tanh`, `bias=True`. Concatenate outputs of layers `[24, 18]` (0-indexed) -> `2304`.
- **Connector**: Add `subpatch_pos_embed` (interleaved `[sin, cos]` 3D `(t, h, w)` 512×3 -> 2304), gather 2×2 windows (`token_pooling`, -1 = pad), add `positional_embeddings.bias[0..3]` *before* mean query (`sum(to_pool) / max(1, count_valid)`, including padded slots in numerator), 1-query cross-attention (16×72, `bias=True`), SwiGLU projector `w2(silu(w1(x)) * w3(x))` (`1152 -> 12288 -> 4096`, `bias=False`).
- **Qwen3-8B Decoder**: 36 layers, `RMSNorm(4096, 1e-6)`, fused `att_proj` (`4096 -> 4096+1024+1024`, `bias=False`), per-head `q_norm`/`k_norm` (`RMSNorm(128)`) **before** split-half `rotate_half` RoPE (`theta=1e6`), GQA `32Q / 8KV`, fused `ff_proj` (`4096 -> 24576`) split as **`[h, gate]`** -> `silu(gate) * h` -> `ff_out` (`12288 -> 4096`).
- **Hybrid Prefill Mask**: Bidirectional within contiguous runs of vision tokens (new run on `<frame_start>`), causal elsewhere. Collapses to one `u32 max_kv_pos[q]` per query token.
- **Pre-`ln_f` vs Post-`ln_f`**: `lm_head` reads `ln_f(hidden)`; grounding head reads `x_norm(hidden)`.
- **Grounding Tokens (`151950..151955`)**: Masked to `-inf` in Phase 1 VQA mode; full pointing state machine & feedback embeddings in Phase 2.

---

## 5. OpenCode V2 Integration

`opencode.jsonc` configures:
- `providers.local-molmo3` (`@opencode/ai/providers/openai-compatible`, `encoding: "none"`, `capabilities: { tools: false, input: ["text", "image"], output: ["text"] }`) at `http://127.0.0.1:8090/v1`.
- `agents.vision` subagent (`local-molmo3/molmo3-8b`) for visual verification and pixel pointing.
- `mcp.servers.molmo3` (`type: "local"`, `protocol: "legacy"`) launching `./build/molmo3_server --mcp models/molmo3-8b.m3k models/molmo3-8b.m3t` with startup/catalog/execution timeouts, consumed directly from OpenCode Code Mode.

Interfaces:
- **Native MCP stdio (`--mcp`) and Streamable HTTP (`POST /mcp`)**: JSON-RPC 2.0 built by the contract-verified `src/mcp.asm` routines (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `shutdown`). Six wire tools exposed (registered under `tools.molmo3.*` in OpenCode): `point` (`image`, `target`, optional `max_tokens`), `inspect` (`image`, optional `prompt`/`max_tokens`), `ocr` (`image`, optional `region_hint`/`max_tokens`), `ask` (`prompt`, optional `image`/`system`/`max_tokens`), `status`, and `unload`. Point results are parsed by `mcp_parse_points_json` from `<points coords="(x,y)#id">label</points>` tags into safe JSON arrays.
- **HTTP/SSE + REST**: `GET /health` (lazy load state, engine `molmo3-sapphire-rdna2`, GPU CUs/VRAM), `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming with UTF-8 multi-byte buffering + non-streaming JSON with `usage` & `timings`), `POST /v1/inspect`, `POST /v1/point`, and `POST /v1/unload`.
- **One-shot CLI**: `./build/molmo3_server --ask <image|-> <prompt> <model.m3k> <tokenizer.m3t>`, `--point <image> <target> <model.m3k> <tokenizer.m3t>`, plus `--help` and `--version`.
- **Lazy VRAM**: `--mcp` and `--lazy` defer GPU open + weight DMA until the first inference call, report `loaded: false` in `/health` and `tools.molmo3.status` with **0 B VRAM**, auto-unload after 300 s idle, and immediately release VRAM via `tools.molmo3.unload` / `/v1/unload`.

The server normalizes OpenAI chat messages to Molmo3's strict alternating `user`/`assistant` template: folds `system`/`developer` into the first `user` turn, merges consecutive same-role messages, orders the image before text (single image per request), and resolves image inputs from direct local file paths, `file://` URIs, or `data:` URIs. Images are decoded natively by the zero-libc `std/image/` stack (`src/image_decode.asm`): PNG (1/2/4/8/16-bit, indexed, gray, interlaced), baseline & progressive JPEG, WebP (VP8/VP8L), BMP, GIF, QOI, TIFF, PNM/PPM/PGM/PAM, and TGA — zero ImageMagick.

---

## 6. Measured RX 6700 XT Performance

- **Cold boot + VRAM DMA load**: **0.92 s** (or **< 2 ms / 0 B VRAM** in `--mcp` / `--lazy` mode)
- **Text decode**: **42.9 tok/s** (`286 ms` TTFT)
- **Multimodal 640×360 decode**: **37.9 tok/s** (`4.15 s` TTFT across PNG, baseline & progressive JPEG, WebP, and 16-bit PNG)
- **Exact pixel pointing latency**: **4.3–4.4 s**
- **Discrete GPU verification**: status reports RX 6700 XT (`>= 8` CUs, e.g. 40 CUs; `vram_mib >= 1024`), never a 512 MiB iGPU.
