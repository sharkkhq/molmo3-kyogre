// src/engine.asm — Bare-Metal Zero-Libc Molmo3 Multimodal GPU Inference Engine (x86-64 + RDNA 2)
// Runs full SigLIP2 ViT + Sinusoidal 3D PosEmbed + Attention-Pooling Connector + Qwen3 Decoder
// directly on AMD RDNA 2 via /dev/dri/renderD* with zero libc, zero Vulkan, zero ROCm.
// Scales seamlessly from Tiny-Molmo3 (test_tiny.m3k) to full Molmo3-8B (molmo3-8b.m3k).

import "std/abi/linux.asm" as sys
import "std/abi/drm.asm" as drm
import "std/mem.asm" as mem
import "std/os/linux.asm" as linux
import "std/gpu/types.asm" as gt
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu
import "molmo3/m3k_format.asm" as m3k
import "molmo3/gpu_dispatch.asm" as gdisp
import "molmo3/shaders/matmul.asm" as sh_mm
import "molmo3/shaders/ops.asm" as sh_ops
import "molmo3/shaders/attn.asm" as sh_attn

if_arch x86
    bits 64
end

// Shader table indices (14 RDNA 2 compute shaders)
SH_GEMV_Q4     = 0
SH_GEMV_Q8     = 1
SH_GEMM_Q4     = 2
SH_GEMM_F16    = 3
SH_NORM        = 4
SH_SWIGLU      = 5
SH_QK_ROPE     = 6
SH_ADD_VEC     = 7
SH_ARGMAX      = 8
SH_ATTN_GQA    = 9
SH_ATTN_VIT    = 10
SH_ATTN_POOL   = 11
SH_VIT_CONCAT  = 12
SH_CONN_GATHER = 13
SH_GRD_IM2COL  = 14
SH_GRD_GATHER  = 15
SH_COUNT       = 16

ENG_MAX_IMG_TOKS = 1600
ENG_PREFILL_CHUNK = 1536            // Fits full 1080p image (~1200 tok) in 1 chunk for exact bidirectional vision attention!
ENG_IO_BYTES     = 67108864         // 64 MiB GTT staging + PM4 IB
ENG_IB_BYTES     = 262144           // 256 KiB PM4 IB (holds >1,500 dispatches!)
ENG_STG_OFF      = 262144           // Staging data starts after PM4 IB inside bo_io

// Host-RAM grounding buffer offsets inside grd_host (8 MiB anon mmap)
GRD_HOST_BYTES   = 8388608          // 8 MiB
GRD_PROPE_OFF    = 0                // f32[1600, q/2, 2] (<= 3.125 MiB)
GRD_PATCHK_OFF   = 4194304          // f32[1600, q]      (<= 3.125 MiB)
GRD_POSIDS_OFF   = 7864320          // u32[1600]         (6.4 KiB)
GRD_ISHIGH_OFF   = 7872512          // u8[1600]          (1.6 KiB)
GRD_PLOGITS_OFF  = 7880704          // f32[1601]         (6.4 KiB)

// Argmax grounding mask bitmasks over [pt_patch_id + 0..5]:
//   bit0=pt_patch, bit1=pt_sub, bit2=pt_loc, bit3=seg_mask, bit4=center_patch, bit5=corr_patch
GRD_MASK_ALL     = 0x3F             // mask all 6 (no image / EOP)
GRD_MASK_NORMAL  = 0x2E             // mask pt_sub, pt_loc, seg_mask, corr_patch (allow pt_patch & center)
GRD_MASK_POSTLOC = 0x28             // mask seg_mask, corr_patch
GRD_MASK_POSTCTR = 0x38             // mask seg_mask, center_patch, corr_patch

struct ShaderMeta, layout=c
    gpu_va:     u64                 // +0
    vgprs:      u32                 // +8
    lds_blocks: u32                 // +12
    local_x:    u32                 // +16
    local_y:    u32                 // +20
    local_z:    u32                 // +24
    _pad:       u32                 // +28
end
assert ShaderMeta.SIZE == 32

// Caller-owned Molmo3 GPU Inference Engine state
struct M3Engine, layout=c
    dev:            amdgpu.AmdgpuDevice     // +0    (160 B)
    hdr:            m3k.M3kHeader           // +160  (4096 B)
    m3k_map:        u64                     // +4256
    m3k_size:       u64                     // +4264
    wte_host:       u64                     // +4272 host pointer into mmap'd BO_WTE
    bo_weights:     gt.GpuSlab[4]           // +4280 (4 * 48 = 192 B)
    bo_kv:          gt.GpuSlab              // +4472 (48 B)
    bo_scratch:     gt.GpuSlab              // +4520 (48 B)
    bo_code:        gt.GpuSlab              // +4568 (48 B)
    bo_io:          gt.GpuSlab              // +4616 (48 B)
    shaders:        ShaderMeta[16]          // +4664 (16 * 32 = 512 B)
    // Dynamic BO_SCRATCH offsets
    off_qknorm:     u64                     // +5176
    off_rope:       u64                     // +5184
    off_img_feats:  u64                     // +5192
    off_max_kv:     u64                     // +5200
    off_argmax:     u64                     // +5208
    off_logits:     u64                     // +5216
    off_vit_sub:    u64                     // +5224 Phase 2: vit_sub [P, 4, grd_sub]
    off_vplusc:     u64                     // +5232 Phase 2: vit_sub + conv [P, 4, grd_sub]
    off_x_img:      u64                     // +5240 Phase 2: x_norm(hidden)[P, llm_hidden]
    off_work:       u64                     // +5248
    kv_layer_bytes: u64                     // +5256
    grd_host:       u64                     // +5264 Phase 2: 8 MiB host anon mmap
    kv_v_off:       u32                     // +5272
    max_ctx:        u32                     // +5276
    kv_pos:         u32                     // +5280
    gqa_shift:      u32                     // +5284
    llm_scale_bits: u32                     // +5288
    vit_scale_bits: u32                     // +5292
    conn_scale_bits:u32                     // +5296
    inv_llm_h_bits: u32                     // +5300
    inv_vit_h_bits: u32                     // +5304
    // Phase 2 Grounding dims & per-generation state
    grd_sub_dim:    u32                     // +5308
    grd_q_dim:      u32                     // +5312
    grd_s_dim:      u32                     // +5316
    grd_slk_h:      u32                     // +5320
    grd_slk_out:    u32                     // +5324
    grd_active:     u32                     // +5328
    grd_n_img:      u32                     // +5332
    grd_patch:      u32                     // +5336
    grd_subpatch:   u32                     // +5340
    grd_loc:        u32                     // +5344
    grd_rotate_by:  u32                     // +5348
    grd_patch_res:  u32                     // +5352
    grd_list_start: u32                     // +5356
    grd_last_ptok:  u32                     // +5360
    grd_prev_tok:   u32                     // +5364
    grd_n_points:   u32                     // +5368
    grd_pt_valid:   u32                     // +5372 (1 iff last step resolved pt_loc_id!)
    sin_div:        u64[256]                // +5376 f64[256] exact sinusoid frequencies
    tensors:        m3k.M3kTensorEntry[1024]// +7424 (49,152 B) direct O(1) lookup by tid!
end
assert M3Engine.SIZE == 56576

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts
// ============================================================================

// m3_engine_init(rdi=M3Engine*, rsi=const char* m3k_path) -> rax=1 ok / 0 fail
contract m3_engine_init
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 1792
    stack_net 0
end

// m3_engine_init_dev(rdi=M3Engine*, rsi=const char* m3k_path, rdx=const char* dev_path_or_null) -> rax=1 ok / 0 fail
contract m3_engine_init_dev
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 1792
    stack_net 0
end

// m3_engine_destroy(rdi=M3Engine*)
contract m3_engine_destroy
    inputs    rdi
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 192
    stack_net 0
end

// m3_engine_encode_image(rdi=M3Engine*, rsi=pixels_f32, rdx=pooling_i32, rcx=pos_ids_i32, r8d=n_crops, r9d=n_img_tokens) -> rax=1 ok / 0 fail
// Writes image_features [n_img_tokens, llm_hidden] into bo_scratch + off_img_feats.
contract m3_engine_encode_image
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 768
    stack_net 0
end

// m3_engine_prefill(rdi=M3Engine*, rsi=const u32* prompt_ids, rdx=const u32* max_kv_pos, ecx=prompt_len, r8d=n_img_tokens) -> rax=next_token_id or -1
contract m3_engine_prefill
    inputs    rdi, rsi, rdx, rcx, r8
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 768
    stack_net 0
end

// m3_engine_decode_step(rdi=M3Engine*, esi=token_id) -> rax=next_token_id or -1
contract m3_engine_decode_step
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 1152
    stack_net 0
end

// m3_engine_read_vram(rdi=M3Engine*, rsi=gpu_va, rdx=host_dst, rcx=byte_len) -> rax=1 ok / 0 fail
contract m3_engine_read_vram
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 320
    stack_net 0
end

// Internal helpers
contract _x87_pow_f64
    inputs    xmm0, xmm1
    outputs   xmm0
    clobbers  xmm0, flags
    stack_max 48
    stack_net 0
end

contract _x87_sincos_f64
    inputs    xmm0, rdi, rsi
    outputs   none
    clobbers  flags
    stack_max 48
    stack_net 0
end

contract _eng_dma_upload
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 320
    stack_net 0
end

contract _eng_fill_desc
    inputs    rdi, esi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8, r10, flags
    stack_max 48
    stack_net 0
end

contract _eng_tensor_va
    inputs    rdi, esi
    outputs   rax, rdx
    clobbers  rax, rdx, rcx, r8, flags
    stack_max 0
    stack_net 0
end

contract _eng_lookup_wte_row
    inputs    rdi, esi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, r8..r10, xmm0, xmm1, flags
    stack_max 0
    stack_net 0
end

contract _eng_pick_argmax
    inputs    rdi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, r8, xmm0, xmm1, flags
    stack_max 0
    stack_net 0
end

contract _x87_exp_f64
    inputs    xmm0
    outputs   xmm0
    clobbers  xmm0, xmm1, flags
    stack_max 48
    stack_net 0
end

contract _eng_apply_ptr_rope
    inputs    rdi, rsi, edx
    outputs   none
    clobbers  rax, rcx, rdx, r8, r9, xmm0..xmm5, flags
    stack_max 0
    stack_net 0
end

contract _eng_run_argmax_bits
    inputs    rdi, esi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0, xmm1, flags
    stack_max 448
    stack_net 0
end

contract _eng_resolve_grounding
    inputs    rdi, esi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 768
    stack_net 0
end

// ============================================================================
// Read-Only Constants & Compiled RDNA 2 Shader Table
// ============================================================================

region rodata, align=256

e_c_one_f32:    dword 0x3f800000    // 1.0f
e_c_one_f64:    qword 0x3ff0000000000000 // 1.0
e_c_half_f64:   qword 0x3fe0000000000000 // 0.5 (presence_threshold)
e_c_neg60_f64:  qword 0xc04e000000000000 // -60.0 (exp clamp)
e_c_10000_f64:  qword 0x40c3880000000000 // 10000.0
e_c_neg_inv512: qword 0xbf60000000000000 // -1.0 / 512.0 = -2^-9
e_c_neg_big:    dword 0xf1f00000    // -1e30f (approx)
e_c_small_val:  dword 0xc9742400    // -1000000.0f (SMALL_VALUE)

align 256
e_sh_gemv_q4:    emit sh_mm.gemv_q4_w32 as amd_rdna2
align 256
e_sh_gemv_q8:    emit sh_mm.gemv_q8_w32 as amd_rdna2
align 256
e_sh_gemm_q4:    emit sh_mm.gemm_q4_w32_tiled as amd_rdna2
align 256
e_sh_gemm_f16:   emit sh_mm.gemm_f16_tiled as amd_rdna2
align 256
e_sh_norm:       emit sh_ops.norm_f32 as amd_rdna2
align 256
e_sh_swiglu:     emit sh_ops.swiglu_f32 as amd_rdna2
align 256
e_sh_qk_rope:    emit sh_ops.qk_rms_rope_kv as amd_rdna2
align 256
e_sh_add_vec:    emit sh_ops.add_vec_f32 as amd_rdna2
align 256
e_sh_argmax:     emit sh_ops.argmax_part_f32 as amd_rdna2
align 256
e_sh_attn_gqa:   emit sh_attn.attn_gqa_f16kv as amd_rdna2
align 256
e_sh_attn_vit:   emit sh_attn.attn_vit_bidir as amd_rdna2
align 256
e_sh_attn_pool:  emit sh_attn.attn_conn_pool as amd_rdna2
align 256
e_sh_vit_concat: emit sh_ops.vit_concat_2layers as amd_rdna2
align 256
e_sh_conn_gath:  emit sh_ops.conn_gather_query as amd_rdna2
align 256
e_sh_grd_im2col: emit sh_ops.grd_im2col_3x3 as amd_rdna2
align 256
e_sh_grd_gather: emit sh_ops.grd_gather_sub as amd_rdna2

end

// ============================================================================
// Implementation
// ============================================================================

region text, align=16

// _x87_pow_f64(xmm0=base > 0, xmm1=exp) -> xmm0 = base^exp (80-bit x87 precision, zero libm!)
_x87_pow_f64:
    frame save locals(a: u64, b: u64, out: u64), align 16
        movsd [rsp + frame.a], xmm0
        movsd [rsp + frame.b], xmm1
        // Compute y = exp * log2(base) via fyl2x, then 2^y = 2^int(y) * (2^frac(y) - 1 + 1)
        fld qword [rsp + frame.b]       // st0 = exp
        fld qword [rsp + frame.a]       // st0 = base, st1 = exp
        fyl2x                           // st0 = exp * log2(base)
        fld st0                         // dup
        frndint                         // st0 = int(y), st1 = y
        fsub st1, st0                   // st1 = frac(y) in [-0.5, 0.5]
        fxch st1                        // st0 = frac(y), st1 = int(y)
        f2xm1                           // st0 = 2^frac(y) - 1
        fld1
        faddp st1, st0                  // st0 = 2^frac(y)
        fscale                          // st0 = 2^frac(y) * 2^int(y)
        fstp st1                        // pop int(y)
        fstp qword [rsp + frame.out]
        movsd xmm0, [rsp + frame.out]
    end
    ret

// _x87_sincos_f64(xmm0=angle_rad, rdi=f32* out_cos, rsi=f32* out_sin)
_x87_sincos_f64:
    frame save locals(ang: u64, c: u32, s: u32), align 16
        movsd [rsp + frame.ang], xmm0
        fld qword [rsp + frame.ang]
        fsincos                         // st0 = cos, st1 = sin
        fstp dword [rdi]
        fstp dword [rsi]
    end
    ret

// _eng_dma_upload(rdi=eng, rsi=dst_gpu_va, rdx=host_src, rcx=byte_len) -> rax=1/0
// Streams arbitrary byte_len from host_src -> bo_io staging -> pure VRAM dst_gpu_va in 32 MiB chunks.
_eng_dma_upload:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream), align 16
        mov rbx, rdi                    // eng
        mov r12, rsi                    // dst_gpu_va
        mov r13, rdx                    // host_src
        mov r14, rcx                    // remaining bytes
    .lp:
        test r14, r14
        jz .ok
        mov r15, r14
        mov eax, 33554432               // 32 MiB chunk
        cmp r15, rax
        jbe .chunk_ok
        mov r15, rax
    .chunk_ok:
        // Copy host -> bo_io + ENG_STG_OFF
        mov rdi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdi, ENG_STG_OFF
        mov rsi, r13
        mov rdx, r15
        call mem.copy

        // Record DMA copy IB & submit
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        test rax, rax
        jz .fail
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin
        test rax, rax
        jz .fail
        lea rdi, [rsp + frame.pm4]
        mov rsi, r12
        mov rdx, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rdx, ENG_STG_OFF
        mov rcx, r15
        call gdisp.gpu_emit_dma_copy
        test rax, rax
        jz .fail
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        test rax, rax
        jz .fail
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        add r12, r15
        add r13, r15
        sub r14, r15
        jmp .lp
    .ok:
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// m3_engine_read_vram(rdi=eng, rsi=src_gpu_va, rdx=host_dst, rcx=byte_len) -> rax=1/0
m3_engine_read_vram:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream), align 16
        mov rbx, rdi
        mov r12, rsi
        mov r13, rdx
        mov r14, rcx
    .lp:
        test r14, r14
        jz .ok
        mov r15, r14
        mov eax, 33554432
        cmp r15, rax
        jbe .ck
        mov r15, rax
    .ck:
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, r12
        mov rcx, r15
        call gdisp.gpu_emit_dma_copy
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        mov rdi, r13
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, r15
        call mem.copy

        add r12, r15
        add r13, r15
        sub r14, r15
        jmp .lp
    .ok:
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// _eng_fill_desc(rdi=eng, esi=shader_idx, rdx=AmdCsDispatchDesc* out)
// Zeroes desc and fills shader_gpu_va, vgprs, lds_blocks, local_x/y/z, grid_z=1.
_eng_fill_desc:
    frame save rbx, r12, align 16
        mov rbx, rdi
        mov r12, rdx
        push rsi
        mov rdi, r12
        mov esi, acs.AmdCsDispatchDesc.SIZE
        call mem.zero
        pop rsi
        shl rsi, 5                      // * 32 bytes per ShaderMeta
        lea r8, [rbx + M3Engine.shaders]
        add r8, rsi
        mov rax, [r8 + ShaderMeta.gpu_va]
        mov [r12 + acs.AmdCsDispatchDesc.shader_gpu_va], rax
        mov eax, [r8 + ShaderMeta.vgprs]
        mov [r12 + acs.AmdCsDispatchDesc.vgprs], eax
        mov eax, [r8 + ShaderMeta.lds_blocks]
        mov [r12 + acs.AmdCsDispatchDesc.lds_blocks], eax
        mov eax, [r8 + ShaderMeta.local_x]
        mov [r12 + acs.AmdCsDispatchDesc.local_x], eax
        mov eax, [r8 + ShaderMeta.local_y]
        mov [r12 + acs.AmdCsDispatchDesc.local_y], eax
        mov eax, [r8 + ShaderMeta.local_z]
        mov [r12 + acs.AmdCsDispatchDesc.local_z], eax
        mov dword [r12 + acs.AmdCsDispatchDesc.grid_z], 1
    end
    ret

// _eng_tensor_va(rdi=eng, esi=tid) -> (rax=gpu_va, edx=aux_rel_off32)
_eng_tensor_va:
    imul rcx, rsi, m3k.M3kTensorEntry.SIZE
    lea r8, [rdi + M3Engine.tensors]
    add r8, rcx
    mov ecx, [r8 + m3k.M3kTensorEntry.bo_idx]
    imul rcx, gt.GpuSlab.SIZE
    mov rax, [rdi + M3Engine.bo_weights + rcx + gt.GpuSlab.gpu_va]
    add rax, [r8 + m3k.M3kTensorEntry.off64]
    mov edx, [r8 + m3k.M3kTensorEntry.aux_rel_off32]
    ret

// _eng_lookup_wte_row(rdi=eng, esi=token_id, rdx=f32* dst_row)
// Dequantizes 1 Q8_ROW embedding row from host-RAM mmap'd BO_WTE into dst_row!
_eng_lookup_wte_row:
    // Map <im_low> to <im_patch> (matching modeling_molmo3.py:514)
    cmp esi, [rdi + M3Engine.hdr + m3k.M3kHeader.img_low_id]
    jne .id_ok
    mov esi, [rdi + M3Engine.hdr + m3k.M3kHeader.img_patch_id]
.id_ok:
    mov r8d, [rdi + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
    // Locate TID_WTE entry
    mov r9, [rdi + M3Engine.wte_host]
    mov ecx, m3k.TID_WTE * m3k.M3kTensorEntry.SIZE
    mov r10d, [rdi + M3Engine.tensors + rcx + m3k.M3kTensorEntry.aux_rel_off32]
    add r9, [rdi + M3Engine.tensors + rcx + m3k.M3kTensorEntry.off64]
    // scale = f32[r9 + aux_rel_off32 + token_id * 4]
    lea r10, [r9 + r10]
    movss xmm1, [r10 + rsi * 4]
    // q_row = i8[r9 + token_id * llm_hidden]
    mov rax, rsi
    imul rax, r8
    add r9, rax
    xor ecx, ecx
.lp:
    cmp rcx, r8
    jae .done
    movsx eax, byte [r9 + rcx]
    cvtsi2ss xmm0, eax
    mulss xmm0, xmm1
    movss [rdx + rcx * 4], xmm0
    inc rcx
    jmp .lp
.done:
    ret

// _eng_pick_argmax(rdi=const u32* argmax_256_pairs) -> rax=winning token_id
_eng_pick_argmax:
    movss xmm0, [rel e_c_neg_big]   // best_v
    xor eax, eax                    // best_i
    xor ecx, ecx
.lp:
    cmp rcx, 256
    jae .done
    movss xmm1, [rdi + rcx * 8]
    ucomiss xmm1, xmm0
    jbe .nx
    movss xmm0, xmm1
    mov eax, [rdi + rcx * 8 + 4]
.nx:
    inc rcx
    jmp .lp
.done:
    ret

// _x87_exp_f64(xmm0=x <= 0.0) -> xmm0 = exp(x) (80-bit x87, zero libm!)
_x87_exp_f64:
    frame save locals(x: u64, out: u64), align 16
        movsd xmm1, [rel e_c_neg60_f64]
        ucomisd xmm0, xmm1
        jb .ret_zero
        movsd [rsp + frame.x], xmm0
        fldl2e
        fmul qword [rsp + frame.x]      // y = x * log2(e)
        fld st0
        frndint                         // st0 = int(y), st1 = y
        fsub st1, st0                   // st1 = frac(y) in [-0.5, 0.5]
        fxch st1                        // st0 = frac(y), st1 = int(y)
        f2xm1
        fld1
        faddp st1, st0
        fscale
        fstp st1
        fstp qword [rsp + frame.out]
        movsd xmm0, [rsp + frame.out]
        jmp .done
    .ret_zero:
        xorpd xmm0, xmm0
    .done:
    end
    ret

// _eng_apply_ptr_rope(rdi=eng, rsi=f32* vec[grd_q], edx=pos)
// Applies in-place split-half pointer RoPE using precomputed ptr_rope_cs[pos, 0..half-1]!
_eng_apply_ptr_rope:
    mov ecx, [rdi + M3Engine.grd_q_dim]
    shr ecx, 1                          // half = grd_q / 2
    cmp edx, ENG_MAX_IMG_TOKS
    jb .pos_ok
    mov edx, ENG_MAX_IMG_TOKS - 1
.pos_ok:
    mov rax, rdx
    imul rax, rcx
    shl rax, 3                          // pos * half * 8 bytes
    mov r8, [rdi + M3Engine.grd_host]
    add r8, rax                         // ptr_rope_cs[pos]
    xor r9d, r9d
.lp:
    cmp r9d, ecx
    jae .done
    movss xmm0, [rsi + r9 * 4]          // a = vec[j]
    lea eax, [r9d + ecx]
    movss xmm1, [rsi + rax * 4]         // b = vec[j + half]
    movss xmm2, [r8 + r9 * 8]           // cos
    movss xmm3, [r8 + r9 * 8 + 4]       // sin
    // r0 = a*cos - b*sin, r1 = b*cos + a*sin
    movaps xmm4, xmm0
    mulss xmm4, xmm2
    movaps xmm5, xmm1
    mulss xmm5, xmm3
    subss xmm4, xmm5
    movss [rsi + r9 * 4], xmm4
    mulss xmm1, xmm2
    mulss xmm0, xmm3
    addss xmm1, xmm0
    movss [rsi + rax * 4], xmm1
    inc r9d
    jmp .lp
.done:
    ret

// _eng_run_argmax_bits(rdi=eng, esi=mask_bits) -> rax=winning token_id or -1
_eng_run_argmax_bits:
    frame save rbx, r12, locals(pm4: apm4.AmdPm4Stream, desc: acs.AmdCsDispatchDesc), align 16
        mov rbx, rdi
        mov r12d, esi
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        mov rdi, rbx
        mov esi, SH_ARGMAX
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_logits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_argmax]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.corr_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], eax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], r12d
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 256
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rdx, [rbx + M3Engine.off_argmax]
        mov ecx, 2048
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        mov rdi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdi, ENG_STG_OFF
        call _eng_pick_argmax
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

// _eng_resolve_grounding(rdi=eng, esi=cur_tok, rdx=va_h_xnorm) -> rax=next_token_id or -1
// Resolves <|POINT_PATCH|>, <|CENTER_PATCH|>, <|POINT_SUBPATCH|>, <|POINT_LOC|> and applies
// exact Molmo3 next-token logit constraints!
_eng_resolve_grounding:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream, desc: acs.AmdCsDispatchDesc, va_h: u64, va_t0: u64, va_t1: u64, va_t2: u64, va_t3: u64, cur_tok: u32, _p0: u32, sum_exp: u64, max_l: u64), align 16
        mov rbx, rdi
        mov [rsp + frame.cur_tok], esi
        mov [rsp + frame.va_h], rdx

        // Temp VRAM work slots after va_h (va_h is at off_work + 196608, safe scratch starts at off_work + 524288!)
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_work]
        add rax, 524288
        mov [rsp + frame.va_t0], rax
        add rax, 65536
        mov [rsp + frame.va_t1], rax
        add rax, 65536
        mov [rsp + frame.va_t2], rax
        add rax, 65536
        mov [rsp + frame.va_t3], rax

        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        je .do_patch
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .do_patch
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_sub_id]
        je .do_subpatch
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        je .do_loc
        // Fallback normal token
        mov rdi, rbx
        mov esi, GRD_MASK_NORMAL
        call _eng_run_argmax_bits
        jmp .done

    // ---- Case A: <|POINT_PATCH|> or <|CENTER_PATCH|> ----
    .do_patch:
        mov [rbx + M3Engine.grd_last_ptok], esi

        // 1. Compute q = patch_q(va_h) -> va_t0, DMA to ENG_STG_OFF
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_PATCH_Q
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_h]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov ecx, [rbx + M3Engine.grd_q_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1 // +bias
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rsp + frame.va_t0]
        mov ecx, [rbx + M3Engine.grd_q_dim]
        shl rcx, 2
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        // 2. Apply pointer RoPE to q at img_pos_ids[grd_rotate_by]
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF            // f32* q[grd_q]
        mov r8, [rbx + M3Engine.grd_host]
        mov eax, [rbx + M3Engine.grd_rotate_by]
        mov edx, [r8 + GRD_POSIDS_OFF + rax * 4]
        mov rdi, rbx
        mov rsi, r12
        call _eng_apply_ptr_rope

        // 3. Compute patch_logits[0..n_img-1] = (patch_k[p] . q) / sqrt(grd_q) or SMALL_VALUE if !is_high
        //    and patch_logits[n_img] = 0.0 (EOP)
        mov r13, [rbx + M3Engine.grd_host]
        lea r14, [r13 + GRD_PLOGITS_OFF] // f32* plogits
        mov r15d, [rbx + M3Engine.grd_n_img]
        cvtsi2sd xmm6, dword [rbx + M3Engine.grd_q_dim]
        sqrtsd xmm6, xmm6               // sqrt(grd_q)
        xor r8d, r8d                    // p = 0..n_img-1
    .pk_lp:
        cmp r8d, r15d
        jae .pk_eop
        cmp byte [r13 + GRD_ISHIGH_OFF + r8], 0
        je .pk_mask
        mov eax, [rbx + M3Engine.grd_q_dim]
        imul rax, r8
        shl rax, 2
        lea r9, [r13 + GRD_PATCHK_OFF]
        add r9, rax                     // patch_k[p]
        xorpd xmm0, xmm0
        xor ecx, ecx
        mov edx, [rbx + M3Engine.grd_q_dim]
    .pk_dot:
        cmp ecx, edx
        jae .pk_store
        cvtss2sd xmm1, [r9 + rcx * 4]
        cvtss2sd xmm2, [r12 + rcx * 4]
        mulsd xmm1, xmm2
        addsd xmm0, xmm1
        inc ecx
        jmp .pk_dot
    .pk_store:
        divsd xmm0, xmm6
        cvtsd2ss xmm0, xmm0
        movss [r14 + r8 * 4], xmm0
        jmp .pk_nx
    .pk_mask:
        mov eax, [rel e_c_small_val]
        mov [r14 + r8 * 4], eax
    .pk_nx:
        inc r8d
        jmp .pk_lp
    .pk_eop:
        mov dword [r14 + r15 * 4], 0    // 0.0f for EOP!

        // 4. Pick winning patch ix (matching modeling_molmo3.py:560-585!)
        mov eax, [rsp + frame.cur_tok]
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        jne .not_center
        // center_patch: argmax over [0..n_img-1] (can never be EOP!)
        movss xmm0, [rel e_c_neg_big]
        xor r12d, r12d
        xor ecx, ecx
    .ctr_lp:
        cmp ecx, r15d
        jae .have_ix
        movss xmm1, [r14 + rcx * 4]
        ucomiss xmm1, xmm0
        jbe .ctr_nx
        movss xmm0, xmm1
        mov r12d, ecx
    .ctr_nx:
        inc ecx
        jmp .ctr_lp

    .not_center:
        // pt_patch: if !grd_list_start, apply presence_threshold=0.5 via softmax(patch_logits)[-1]!
        cmp dword [rbx + M3Engine.grd_list_start], 0
        jne .pt_argmax
        // Find max over [0..n_img]
        movss xmm0, [rel e_c_neg_big]
        cvtss2sd xmm0, xmm0
        xor ecx, ecx
        lea edx, [r15d + 1]
    .sm_max:
        cmp ecx, edx
        jae .sm_sum_init
        cvtss2sd xmm1, [r14 + rcx * 4]
        ucomisd xmm1, xmm0
        jbe .sm_mnx
        movsd xmm0, xmm1
    .sm_mnx:
        inc ecx
        jmp .sm_max
    .sm_sum_init:
        movsd [rsp + frame.max_l], xmm0
        xorpd xmm0, xmm0
        movsd [rsp + frame.sum_exp], xmm0
        xor r12d, r12d                  // loop idx (callee-saved across _x87_exp_f64!)
    .sm_sum:
        lea eax, [r15d + 1]
        cmp r12d, eax
        jae .sm_thresh
        cvtss2sd xmm0, [r14 + r12 * 4]
        subsd xmm0, [rsp + frame.max_l]
        call _x87_exp_f64
        addsd xmm0, [rsp + frame.sum_exp]
        movsd [rsp + frame.sum_exp], xmm0
        inc r12d
        jmp .sm_sum
    .sm_thresh:
        // no_point = exp(0.0 - max_l) / sum_exp; point iff (1.0 - no_point) > 0.5 <=> no_point < 0.5
        xorpd xmm0, xmm0
        subsd xmm0, [rsp + frame.max_l]
        call _x87_exp_f64
        divsd xmm0, [rsp + frame.sum_exp]
        movsd xmm1, [rel e_c_one_f64]
        subsd xmm1, xmm0                // 1.0 - no_point
        ucomisd xmm1, [rel e_c_half_f64]
        jbe .force_eop
        // Presence > 0.5 -> mask EOP
        mov eax, [rel e_c_small_val]
        mov [r14 + r15 * 4], eax
        jmp .pt_argmax
    .force_eop:
        // Presence <= 0.5 -> mask all real patches
        mov eax, [rel e_c_small_val]
        xor ecx, ecx
    .fe_lp:
        cmp ecx, r15d
        jae .pt_argmax
        mov [r14 + rcx * 4], eax
        inc ecx
        jmp .fe_lp

    .pt_argmax:
        movss xmm0, [rel e_c_neg_big]
        xor r12d, r12d
        xor ecx, ecx
        lea edx, [r15d + 1]
    .pa_lp:
        cmp ecx, edx
        jae .pt_upd_ls
        movss xmm1, [r14 + rcx * 4]
        ucomiss xmm1, xmm0
        jbe .pa_nx
        movss xmm0, xmm1
        mov r12d, ecx
    .pa_nx:
        inc ecx
        jmp .pa_lp
    .pt_upd_ls:
        xor eax, eax
        cmp r12d, r15d
        je .ls_set
        mov eax, 1
    .ls_set:
        mov [rbx + M3Engine.grd_list_start], eax

    .have_ix:
        // r12d = ix; if ix == n_img -> EOP!
        cmp r12d, r15d
        jne .patch_ok
        mov dword [rbx + M3Engine.grd_patch], 0
        mov dword [rbx + M3Engine.grd_rotate_by], 0
        mov dword [rbx + M3Engine.grd_patch_res], 0
        // EOP: mask ALL grounding tokens -> normal text argmax!
        mov rdi, rbx
        mov esi, GRD_MASK_ALL
        call _eng_run_argmax_bits
        jmp .done

    .patch_ok:
        mov [rbx + M3Engine.grd_patch], r12d
        mov dword [rbx + M3Engine.grd_patch_res], 1
        mov eax, [rsp + frame.cur_tok]
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .no_rot_upd
        mov [rbx + M3Engine.grd_rotate_by], r12d
    .no_rot_upd:
        // Only grounding tokens allowed (pt_patch=0, pt_sub=1, pt_loc=2, center=4; skip seg_mask=3, corr=5)!
        // Read the 6 grounding logits (24 bytes) from off_logits + pt_patch_id * 4!
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        shl rax, 2
        mov rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_logits]
        add rsi, rax
        mov rdx, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdx, ENG_STG_OFF + 4096
        mov ecx, 24
        mov rdi, rbx
        call m3_engine_read_vram
        test rax, rax
        jz .fail
        mov r8, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r8, ENG_STG_OFF + 4096
        movss xmm0, [rel e_c_neg_big]
        mov eax, 1                      // default pt_sub
        xor ecx, ecx
    .gl_lp:
        cmp ecx, 5
        jae .gl_done
        cmp ecx, 3                      // skip seg_mask
        je .gl_nx
        movss xmm1, [r8 + rcx * 4]
        ucomiss xmm1, xmm0
        jbe .gl_nx
        movss xmm0, xmm1
        mov eax, ecx
    .gl_nx:
        inc ecx
        jmp .gl_lp
    .gl_done:
        add eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        jmp .done

    // ---- Case B: <|POINT_SUBPATCH|> ----
    .do_subpatch:
        // On-demand subpatch_loc_k for the 1 chosen patch (4 subpatch rows!) + subpatch_q(va_h) in ONE IB!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        // 1. w_in1(vplusc[patch, 0..3]) -> va_t0 [4, 2*slk_h]
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SLK_IN1
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov eax, [rbx + M3Engine.grd_patch]
        shl rax, 2
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        imul rax, rcx
        shl rax, 2
        add rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_vplusc]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 4
        mov ecx, [rbx + M3Engine.grd_slk_h]
        shl ecx, 1
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.grd_sub_dim]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 0
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // 2. w_in2(x_img[patch]) -> va_t1 [1, 2*slk_h]
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SLK_IN2
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov eax, [rbx + M3Engine.grd_patch]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rax, rcx
        shl rax, 2
        add rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_x_img]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3. va_t0[4, 2*slk_h] += broadcast(va_t1[2*slk_h])
        mov rdi, rbx
        mov esi, SH_ADD_VEC
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_t0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rsp + frame.va_t1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov ecx, [rbx + M3Engine.grd_slk_h]
        shl ecx, 1                      // b_mod = 2 * slk_h
        mov eax, ecx
        shl eax, 2                      // total = 4 * 2 * slk_h
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        add eax, 255
        shr eax, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 4. swiglu_f32 (M=4, inter=slk_h, mode=0 [x, gate]) -> va_t1 [4, slk_h]
        mov rdi, rbx
        mov esi, SH_SWIGLU
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_t0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 4
        mov ecx, [rbx + M3Engine.grd_slk_h]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        shl ecx, 2
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 5. w_out(va_t1) -> va_t2 [4, slk_out] (+bias)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SLK_OUT
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_t1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t2]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 4
        mov ecx, [rbx + M3Engine.grd_slk_out]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.grd_slk_h]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // 6. subpatch_q(va_h) -> va_t3 [1, grd_s] (+bias)
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SUB_Q
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_h]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t3]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov ecx, [rbx + M3Engine.grd_s_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // DMA va_t2 (4 * slk_out * 4) -> ENG_STG_OFF, va_t3 (grd_s * 4) -> ENG_STG_OFF + 32768
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rsp + frame.va_t2]
        mov ecx, [rbx + M3Engine.grd_slk_out]
        shl rcx, 4                      // 4 * slk_out * 4
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF + 32768
        mov rdx, [rsp + frame.va_t3]
        mov ecx, [rbx + M3Engine.grd_s_dim]
        shl rcx, 2
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        // Argmax over s = 0..3: dot(subpatch_k[s, 0..grd_s-1], sq[0..grd_s-1])
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF            // subpatch_k [4, slk_out]
        lea r13, [r12 + 32768]          // subpatch_q [grd_s]
        movss xmm6, [rel e_c_neg_big]
        cvtss2sd xmm6, xmm6             // best_v
        xor r14d, r14d                  // best_s
        xor r8d, r8d                    // s = 0..3
    .sp_lp:
        cmp r8d, 4
        jae .sp_done
        mov eax, [rbx + M3Engine.grd_slk_out]
        imul rax, r8
        shl rax, 2
        lea r9, [r12 + rax]
        xorpd xmm0, xmm0
        xor ecx, ecx
        mov edx, [rbx + M3Engine.grd_s_dim]
    .sp_dot:
        cmp ecx, edx
        jae .sp_cmp
        cvtss2sd xmm1, [r9 + rcx * 4]
        cvtss2sd xmm2, [r13 + rcx * 4]
        mulsd xmm1, xmm2
        addsd xmm0, xmm1
        inc ecx
        jmp .sp_dot
    .sp_cmp:
        ucomisd xmm0, xmm6
        jbe .sp_nx
        movsd xmm6, xmm0
        mov r14d, r8d
    .sp_nx:
        inc r8d
        jmp .sp_lp
    .sp_done:
        mov [rbx + M3Engine.grd_subpatch], r14d
        // Exact Molmo3 rule: row[point_loc_id] = 100000 -> forced next token = pt_loc_id!
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        jmp .done

    // ---- Case C: <|POINT_LOC|> ----
    .do_loc:
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_LOC_Q
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_h]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_t0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], 64
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rsp + frame.va_t0]
        mov ecx, 64
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        // Argmax over 0..15
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF
        movss xmm0, [rel e_c_neg_big]
        xor r14d, r14d
        xor ecx, ecx
    .lc_lp:
        cmp ecx, 16
        jae .lc_done
        movss xmm1, [r12 + rcx * 4]
        ucomiss xmm1, xmm0
        jbe .lc_nx
        movss xmm0, xmm1
        mov r14d, ecx
    .lc_nx:
        inc ecx
        jmp .lc_lp
    .lc_done:
        mov [rbx + M3Engine.grd_loc], r14d
        inc dword [rbx + M3Engine.grd_n_points]
        mov dword [rbx + M3Engine.grd_pt_valid], 1

        // Next token mask: GRD_MASK_POSTCTR if last_patch_tok == center_patch_id else GRD_MASK_POSTLOC
        mov esi, GRD_MASK_POSTLOC
        mov eax, [rbx + M3Engine.grd_last_ptok]
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        jne .lc_am
        mov esi, GRD_MASK_POSTCTR
    .lc_am:
        mov rdi, rbx
        call _eng_run_argmax_bits
        jmp .done

    .fail:
        mov rax, -1
    .done:
    end
    ret

// ============================================================================
// m3_engine_init_dev(rdi=M3Engine*, rsi=const char* m3k_path, rdx=const char* dev_path_or_null) -> rax=1 ok / 0 fail
// ============================================================================
m3_engine_init_dev:
    frame save rbx, r12, r13, r14, r15, locals(st: u8[144], fd: i64, dev_path: u64, code_cur: u64, tmp_c: u32, tmp_s: u32), align 16
        test rdi, rdi
        jz .fail_early
        test rsi, rsi
        jz .fail_early
        mov rbx, rdi                // eng
        mov r12, rsi                // path
        mov [rsp + frame.dev_path], rdx

        // Zero engine struct & mark DRM fd closed (-1) so destroy never closes stdin (fd 0)
        mov rdi, rbx
        mov esi, M3Engine.SIZE
        call mem.zero
        mov qword [rbx + M3Engine.dev + amdgpu.AmdgpuDevice.fd], -1

        // 1. Open and mmap .m3k file
        mov rdi, sys.AT_FDCWD
        mov rsi, r12
        mov edx, sys.O_RDONLY | sys.O_CLOEXEC
        xor ecx, ecx
        call linux.openat
        test rax, rax
        js .fail
        mov [rsp + frame.fd], rax

        mov rdi, rax
        lea rsi, [rsp + frame.st]
        call linux.fstat
        test rax, rax
        js .fail_fd
        mov r13, [rsp + frame.st + 48]  // st_size on x86-64 Linux struct stat (offset 48!)
        cmp r13, m3k.M3kHeader.SIZE
        jb .fail_fd

        xor edi, edi
        mov rsi, r13
        mov edx, sys.PROT_READ
        mov ecx, sys.MAP_PRIVATE
        mov r8, [rsp + frame.fd]
        xor r9d, r9d
        call linux.mmap
        cmp rax, -4096
        jae .fail_fd
        mov [rbx + M3Engine.m3k_map], rax
        mov [rbx + M3Engine.m3k_size], r13
        mov r14, rax                    // map base

        mov rdi, [rsp + frame.fd]
        call linux.close

        // Validate header & copy into eng.hdr
        cmp dword [r14 + m3k.M3kHeader.magic], m3k.M3K_MAGIC
        jne .fail
        cmp dword [r14 + m3k.M3kHeader.version], m3k.M3K_VERSION
        jne .fail
        lea rdi, [rbx + M3Engine.hdr]
        mov rsi, r14
        mov edx, m3k.M3kHeader.SIZE
        call mem.copy

        // Populate O(1) tensors[tid] table
        mov r15d, [rbx + M3Engine.hdr + m3k.M3kHeader.num_tensors]
        mov r12, [rbx + M3Engine.hdr + m3k.M3kHeader.tensor_table_off]
        add r12, r14
        xor ecx, ecx
    .t_lp:
        cmp ecx, r15d
        jae .t_done
        mov eax, [r12 + m3k.M3kTensorEntry.tensor_id]
        cmp eax, m3k.TID_MAX
        jae .t_next
        imul rax, m3k.M3kTensorEntry.SIZE
        lea rdi, [rbx + M3Engine.tensors]
        add rdi, rax
        mov rsi, r12
        mov edx, m3k.M3kTensorEntry.SIZE
        push rcx
        call mem.copy
        pop rcx
    .t_next:
        add r12, m3k.M3kTensorEntry.SIZE
        inc ecx
        jmp .t_lp
    .t_done:

        // Host-RAM WTE pointer directly into mmap
        mov rax, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_file_off + m3k.M3K_BO_WTE * 8]
        add rax, r14
        mov [rbx + M3Engine.wte_host], rax

        // 2. Open dedicated discrete AMDGPU (saturating sum of weights BOs, floor >= 1 GiB to reject iGPUs)
        mov rdx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + 0]
        add rdx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + 8]
        jc .vram_sat
        add rdx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + 16]
        jc .vram_sat
        add rdx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + 24]
        jnc .vram_sum_ok
    .vram_sat:
        mov rdx, -1
    .vram_sum_ok:
        mov eax, gdisp.GPU_MIN_DISCRETE_VRAM
        cmp rdx, rax
        jae .vram_floor_ok
        mov rdx, rax
    .vram_floor_ok:
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rsp + frame.dev_path]
        call gdisp.gpu_open_discrete
        test rax, rax
        jnz .fail
        mov [rbx + M3Engine.dev + amdgpu.AmdgpuDevice._pad0], rdx

        // 3. Allocate bo_code (256 KiB) and bo_io (64 MiB GTT)
        lea rdi, [rbx + M3Engine.dev]
        mov esi, 262144
        mov edx, gt.GPU_MEM_HOST_VISIBLE | gt.GPU_MEM_HOST_COHERENT | gt.GPU_MEM_SHADER_CODE
        lea rcx, [rbx + M3Engine.bo_code]
        call amdgpu.bo_alloc
        test rax, rax
        jnz .fail

        lea rdi, [rbx + M3Engine.dev]
        mov esi, ENG_IO_BYTES
        mov edx, gt.GPU_MEM_HOST_VISIBLE | gt.GPU_MEM_HOST_COHERENT | gt.GPU_MEM_STORAGE_BUF
        lea rcx, [rbx + M3Engine.bo_io]
        call amdgpu.bo_alloc
        test rax, rax
        jnz .fail

        // 4. Upload all 14 RDNA 2 shaders into bo_code
        mov qword [rsp + frame.code_cur], 0

        // Macro-free clean shader upload table via inline sequence
        mov r12, [rbx + M3Engine.bo_code + gt.GpuSlab.cpu_va]
        mov r13, [rbx + M3Engine.bo_code + gt.GpuSlab.gpu_va]

        // Helper pattern repeated for 0..13: copy code, fill ShaderMeta, align cursor 256B
        // #0 SH_GEMV_Q4
        mov r15, [rsp + frame.code_cur]
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_gemv_q4]
        mov edx, e_sh_gemv_q4.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.vgprs], e_sh_gemv_q4.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.lds_blocks], e_sh_gemv_q4.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.local_x], e_sh_gemv_q4.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.local_y], e_sh_gemv_q4.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q4 * 32 + ShaderMeta.local_z], e_sh_gemv_q4.LOCAL_Z
        add r15, e_sh_gemv_q4.SIZE + 255
        and r15, ~255
        mov [rsp + frame.code_cur], r15

        // #1 SH_GEMV_Q8
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_gemv_q8]
        mov edx, e_sh_gemv_q8.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.vgprs], e_sh_gemv_q8.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.lds_blocks], e_sh_gemv_q8.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.local_x], e_sh_gemv_q8.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.local_y], e_sh_gemv_q8.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GEMV_Q8 * 32 + ShaderMeta.local_z], e_sh_gemv_q8.LOCAL_Z
        add r15, e_sh_gemv_q8.SIZE + 255
        and r15, ~255

        // #2 SH_GEMM_Q4
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_gemm_q4]
        mov edx, e_sh_gemm_q4.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.vgprs], e_sh_gemm_q4.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.lds_blocks], e_sh_gemm_q4.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.local_x], e_sh_gemm_q4.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.local_y], e_sh_gemm_q4.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GEMM_Q4 * 32 + ShaderMeta.local_z], e_sh_gemm_q4.LOCAL_Z
        add r15, e_sh_gemm_q4.SIZE + 255
        and r15, ~255

        // #3 SH_GEMM_F16
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_gemm_f16]
        mov edx, e_sh_gemm_f16.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.vgprs], e_sh_gemm_f16.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.lds_blocks], e_sh_gemm_f16.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.local_x], e_sh_gemm_f16.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.local_y], e_sh_gemm_f16.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GEMM_F16 * 32 + ShaderMeta.local_z], e_sh_gemm_f16.LOCAL_Z
        add r15, e_sh_gemm_f16.SIZE + 255
        and r15, ~255

        // #4 SH_NORM
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_norm]
        mov edx, e_sh_norm.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.vgprs], e_sh_norm.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.lds_blocks], e_sh_norm.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.local_x], e_sh_norm.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.local_y], e_sh_norm.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_NORM * 32 + ShaderMeta.local_z], e_sh_norm.LOCAL_Z
        add r15, e_sh_norm.SIZE + 255
        and r15, ~255

        // #5 SH_SWIGLU
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_swiglu]
        mov edx, e_sh_swiglu.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.vgprs], e_sh_swiglu.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.lds_blocks], e_sh_swiglu.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.local_x], e_sh_swiglu.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.local_y], e_sh_swiglu.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_SWIGLU * 32 + ShaderMeta.local_z], e_sh_swiglu.LOCAL_Z
        add r15, e_sh_swiglu.SIZE + 255
        and r15, ~255

        // #6 SH_QK_ROPE
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_qk_rope]
        mov edx, e_sh_qk_rope.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.vgprs], e_sh_qk_rope.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.lds_blocks], e_sh_qk_rope.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.local_x], e_sh_qk_rope.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.local_y], e_sh_qk_rope.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_QK_ROPE * 32 + ShaderMeta.local_z], e_sh_qk_rope.LOCAL_Z
        add r15, e_sh_qk_rope.SIZE + 255
        and r15, ~255

        // #7 SH_ADD_VEC
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_add_vec]
        mov edx, e_sh_add_vec.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.vgprs], e_sh_add_vec.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.lds_blocks], e_sh_add_vec.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.local_x], e_sh_add_vec.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.local_y], e_sh_add_vec.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_ADD_VEC * 32 + ShaderMeta.local_z], e_sh_add_vec.LOCAL_Z
        add r15, e_sh_add_vec.SIZE + 255
        and r15, ~255

        // #8 SH_ARGMAX
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_argmax]
        mov edx, e_sh_argmax.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.vgprs], e_sh_argmax.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.lds_blocks], e_sh_argmax.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.local_x], e_sh_argmax.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.local_y], e_sh_argmax.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_ARGMAX * 32 + ShaderMeta.local_z], e_sh_argmax.LOCAL_Z
        add r15, e_sh_argmax.SIZE + 255
        and r15, ~255

        // #9 SH_ATTN_GQA
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_attn_gqa]
        mov edx, e_sh_attn_gqa.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.vgprs], e_sh_attn_gqa.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.lds_blocks], e_sh_attn_gqa.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.local_x], e_sh_attn_gqa.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.local_y], e_sh_attn_gqa.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_ATTN_GQA * 32 + ShaderMeta.local_z], e_sh_attn_gqa.LOCAL_Z
        add r15, e_sh_attn_gqa.SIZE + 255
        and r15, ~255

        // #10 SH_ATTN_VIT
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_attn_vit]
        mov edx, e_sh_attn_vit.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.vgprs], e_sh_attn_vit.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.lds_blocks], e_sh_attn_vit.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.local_x], e_sh_attn_vit.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.local_y], e_sh_attn_vit.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_ATTN_VIT * 32 + ShaderMeta.local_z], e_sh_attn_vit.LOCAL_Z
        add r15, e_sh_attn_vit.SIZE + 255
        and r15, ~255

        // #11 SH_ATTN_POOL
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_attn_pool]
        mov edx, e_sh_attn_pool.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.vgprs], e_sh_attn_pool.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.lds_blocks], e_sh_attn_pool.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.local_x], e_sh_attn_pool.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.local_y], e_sh_attn_pool.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_ATTN_POOL * 32 + ShaderMeta.local_z], e_sh_attn_pool.LOCAL_Z
        add r15, e_sh_attn_pool.SIZE + 255
        and r15, ~255

        // #12 SH_VIT_CONCAT
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_vit_concat]
        mov edx, e_sh_vit_concat.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.vgprs], e_sh_vit_concat.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.lds_blocks], e_sh_vit_concat.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.local_x], e_sh_vit_concat.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.local_y], e_sh_vit_concat.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_VIT_CONCAT * 32 + ShaderMeta.local_z], e_sh_vit_concat.LOCAL_Z
        add r15, e_sh_vit_concat.SIZE + 255
        and r15, ~255

        // #13 SH_CONN_GATHER
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_conn_gath]
        mov edx, e_sh_conn_gath.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.vgprs], e_sh_conn_gath.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.lds_blocks], e_sh_conn_gath.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.local_x], e_sh_conn_gath.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.local_y], e_sh_conn_gath.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_CONN_GATHER * 32 + ShaderMeta.local_z], e_sh_conn_gath.LOCAL_Z
        add r15, e_sh_conn_gath.SIZE + 255
        and r15, ~255

        // #14 SH_GRD_IM2COL
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_grd_im2col]
        mov edx, e_sh_grd_im2col.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.vgprs], e_sh_grd_im2col.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.lds_blocks], e_sh_grd_im2col.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.local_x], e_sh_grd_im2col.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.local_y], e_sh_grd_im2col.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GRD_IM2COL * 32 + ShaderMeta.local_z], e_sh_grd_im2col.LOCAL_Z
        add r15, e_sh_grd_im2col.SIZE + 255
        and r15, ~255

        // #15 SH_GRD_GATHER
        lea rdi, [r12 + r15]
        lea rsi, [rel e_sh_grd_gather]
        mov edx, e_sh_grd_gather.SIZE
        call mem.copy
        lea rax, [r13 + r15]
        mov [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.gpu_va], rax
        mov dword [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.vgprs], e_sh_grd_gather.FULLREGS
        mov dword [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.lds_blocks], e_sh_grd_gather.CONSTVEC4S
        mov dword [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.local_x], e_sh_grd_gather.LOCAL_X
        mov dword [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.local_y], e_sh_grd_gather.LOCAL_Y
        mov dword [rbx + M3Engine.shaders + SH_GRD_GATHER * 32 + ShaderMeta.local_z], e_sh_grd_gather.LOCAL_Z

        // 5. Allocate pure VRAM weight BOs (0..3) and stream-upload via CP-DMA!
        xor r12d, r12d
    .wbo_lp:
        cmp r12d, 4
        jae .wbo_done
        mov rsi, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + r12 * 8]
        test rsi, rsi
        jz .wbo_next
        lea rdi, [rbx + M3Engine.dev]
        mov edx, gt.GPU_MEM_DEVICE_LOCAL | gt.GPU_MEM_STORAGE_BUF
        imul rcx, r12, gt.GpuSlab.SIZE
        lea rcx, [rbx + M3Engine.bo_weights + rcx]
        call amdgpu.bo_alloc
        test rax, rax
        jnz .fail

        imul rax, r12, gt.GpuSlab.SIZE
        mov rsi, [rbx + M3Engine.bo_weights + rax + gt.GpuSlab.gpu_va]
        mov rdx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_file_off + r12 * 8]
        add rdx, r14
        mov rcx, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_byte_len + r12 * 8]
        mov rdi, rbx
        call _eng_dma_upload
        test rax, rax
        jz .fail
    .wbo_next:
        inc r12d
        jmp .wbo_lp
    .wbo_done:

        // 6. Compute derived scalars, max_ctx = min(hdr.max_pos, 16384), and allocate BO_KV
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.max_pos]
        cmp eax, 16384
        jbe .ctx_ok
        mov eax, 16384
    .ctx_ok:
        mov [rbx + M3Engine.max_ctx], eax
        // kv_v_off = max_ctx * nkv * (hd / 2) * 4 = max_ctx * nkv * hd * 2
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        imul rax, rcx
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        imul rax, rdx
        shl rax, 1
        mov [rbx + M3Engine.kv_v_off], eax
        shl rax, 1                      // 2 * kv_v_off per layer
        mov [rbx + M3Engine.kv_layer_bytes], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        imul rsi, rax, 1
        imul rsi, rcx
        lea rdi, [rbx + M3Engine.dev]
        mov edx, gt.GPU_MEM_DEVICE_LOCAL | gt.GPU_MEM_STORAGE_BUF
        lea rcx, [rbx + M3Engine.bo_kv]
        call amdgpu.bo_alloc
        test rax, rax
        jnz .fail

        // gqa_shift = ctz(nq / nkv)
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        xor edx, edx
        div dword [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        bsf ecx, eax
        mov [rbx + M3Engine.gqa_shift], ecx

        // Attention scales (1 / sqrt(hd)) & norm 1/D reciprocals
        cvtsi2ss xmm0, dword [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        sqrtss xmm0, xmm0
        movss xmm1, [rel e_c_one_f32]
        divss xmm1, xmm0
        movss [rbx + M3Engine.llm_scale_bits], xmm1

        cvtsi2ss xmm0, dword [rbx + M3Engine.hdr + m3k.M3kHeader.vit_head_dim]
        sqrtss xmm0, xmm0
        movss xmm1, [rel e_c_one_f32]
        divss xmm1, xmm0
        movss [rbx + M3Engine.vit_scale_bits], xmm1

        cvtsi2ss xmm0, dword [rbx + M3Engine.hdr + m3k.M3kHeader.conn_head_dim]
        sqrtss xmm0, xmm0
        movss xmm1, [rel e_c_one_f32]
        divss xmm1, xmm0
        movss [rbx + M3Engine.conn_scale_bits], xmm1

        cvtsi2ss xmm0, dword [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        movss xmm1, [rel e_c_one_f32]
        divss xmm1, xmm0
        movss [rbx + M3Engine.inv_llm_h_bits], xmm1

        cvtsi2ss xmm0, dword [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        movss xmm1, [rel e_c_one_f32]
        divss xmm1, xmm0
        movss [rbx + M3Engine.inv_vit_h_bits], xmm1

        // 7. Compute dynamic BO_SCRATCH offsets & allocate pure VRAM BO_SCRATCH
        // Persistent: qknorm (llm_layers*1024), rope (max_ctx*hd*4), img_feats, max_kv, argmax, logits
        mov qword [rbx + M3Engine.off_qknorm], 0
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        shl rax, 10                     // * 1024 B/layer
        add rax, 4095
        and rax, ~4095
        mov [rbx + M3Engine.off_rope], rax

        mov ecx, [rbx + M3Engine.max_ctx]
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        imul rcx, rdx
        shl rcx, 2                      // max_ctx * (hd/2) * 8 = max_ctx * hd * 4
        add rax, rcx
        add rax, 4095
        and rax, ~4095
        mov [rbx + M3Engine.off_img_feats], rax

        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rcx, ENG_MAX_IMG_TOKS * 4
        add rax, rcx
        add rax, 4095
        and rax, ~4095
        mov [rbx + M3Engine.off_max_kv], rax

        add rax, 8192                   // up to 2048 u32s (>= ENG_PREFILL_CHUNK = 1536)
        mov [rbx + M3Engine.off_argmax], rax
        add rax, 4096
        mov [rbx + M3Engine.off_logits], rax

        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        shl rcx, 2
        add rax, rcx
        add rax, 4095
        and rax, ~4095

        // Phase 2 Grounding persistent VRAM buffers (if has_grounding != 0):
        //   off_vit_sub, off_vplusc, off_x_img
        cmp dword [rbx + M3Engine.hdr + m3k.M3kHeader.has_grounding], 0
        je .no_grd_vram
        mov ecx, [rbx + M3Engine.tensors + m3k.TID_GRD_SUB_HID * m3k.M3kTensorEntry.SIZE + m3k.M3kTensorEntry.rows]
        mov [rbx + M3Engine.grd_sub_dim], ecx
        mov edx, [rbx + M3Engine.tensors + m3k.TID_GRD_PATCH_K * m3k.M3kTensorEntry.SIZE + m3k.M3kTensorEntry.rows]
        mov [rbx + M3Engine.grd_q_dim], edx
        mov edx, [rbx + M3Engine.tensors + m3k.TID_GRD_SUB_Q * m3k.M3kTensorEntry.SIZE + m3k.M3kTensorEntry.rows]
        mov [rbx + M3Engine.grd_s_dim], edx
        mov edx, [rbx + M3Engine.tensors + m3k.TID_GRD_SLK_IN1 * m3k.M3kTensorEntry.SIZE + m3k.M3kTensorEntry.rows]
        shr edx, 1
        mov [rbx + M3Engine.grd_slk_h], edx
        mov edx, [rbx + M3Engine.tensors + m3k.TID_GRD_SLK_OUT * m3k.M3kTensorEntry.SIZE + m3k.M3kTensorEntry.rows]
        mov [rbx + M3Engine.grd_slk_out], edx

        mov [rbx + M3Engine.off_vit_sub], rax
        imul rcx, ENG_MAX_IMG_TOKS * 16 // ENG_MAX_IMG_TOKS * 4 * grd_sub * 4
        add rcx, 4095
        and rcx, ~4095
        add rax, rcx
        mov [rbx + M3Engine.off_vplusc], rax
        add rax, rcx
        mov [rbx + M3Engine.off_x_img], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rcx, ENG_MAX_IMG_TOKS * 4
        add rcx, 4095
        and rcx, ~4095
        add rax, rcx
    .no_grd_vram:
        mov [rbx + M3Engine.off_work], rax

        // Working space: max(ViT+Conn need, LLM chunk need)
        // ViT max_patches = 9 * grid^2; peak ~ 8 * max_patches * vit_h * 4 + 2 * max_patches * 1536 * 4
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_grid]
        imul rcx, rcx
        imul rcx, 9                     // max_patches (6561 for 8B, 144 for tiny)
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        imul r8, rcx, 4
        imul r8, rdx
        imul r8, 12                     // generous 12x [N_tot, vit_h] (~360 MiB for 8B, 1.5 MiB for tiny)
        // Add 64 MiB floor for connector/LLM chunks if 8B (or 8 MiB if tiny)
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        imul r9, rdx, ENG_PREFILL_CHUNK * 20
        cmp r8, r9
        jae .ws_ok
        mov r8, r9
    .ws_ok:
        add r8, 16777216                // +16 MiB safety margin
        lea rsi, [rax + r8]
        lea rdi, [rbx + M3Engine.dev]
        mov edx, gt.GPU_MEM_DEVICE_LOCAL | gt.GPU_MEM_STORAGE_BUF
        lea rcx, [rbx + M3Engine.bo_scratch]
        call amdgpu.bo_alloc
        test rax, rax
        jnz .fail

        // 8. Copy every layer's q_norm||k_norm from .m3k into bo_scratch + off_qknorm + l*1024
        //    so qk_rms_rope_kv sees BOTH qk_norm AND rope_cs in buf1!
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        shl rcx, 10
        mov rdi, r12
        mov rsi, rcx
        call mem.zero

        xor r13d, r13d                  // l = 0..llm_layers-1
    .qkn_lp:
        cmp r13d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        jae .qkn_upload
        imul eax, r13d, m3k.TID_LLM_STRIDE
        add eax, m3k.TID_LLM_BASE + m3k.LLM_SLOT_QK_NORM
        imul rax, m3k.M3kTensorEntry.SIZE
        lea r8, [rbx + M3Engine.tensors]
        add r8, rax
        mov ecx, [r8 + m3k.M3kTensorEntry.bo_idx]
        mov rsi, [rbx + M3Engine.hdr + m3k.M3kHeader.bo_file_off + rcx * 8]
        add rsi, [r8 + m3k.M3kTensorEntry.off64]
        add rsi, r14                    // host mmap ptr to q_norm||k_norm
        mov rax, r13
        shl rax, 10
        lea rdi, [r12 + rax]
        mov rdx, [r8 + m3k.M3kTensorEntry.byte_len]
        call mem.copy
        inc r13d
        jmp .qkn_lp
    .qkn_upload:
        mov rdi, rbx
        mov rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_qknorm]
        mov rdx, r12
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        shl rcx, 10
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 9. Precompute exact 80-bit x87 -> f32 RoPE (cos, sin) table [max_ctx, hd/2, 2] and upload to off_rope!
        mov r15d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        shr r15d, 1                     // half_d
        // First precompute inv_freq[j] = 1.0 / theta^(2j / hd) into sin_div temporarily? No, use stack/staging!
        // Put inv_freq f64[64] right after rope buffer in staging!
        mov eax, [rbx + M3Engine.max_ctx]
        imul rax, r15
        shl rax, 3                      // rope_bytes
        lea r13, [r12 + rax]            // f64 inv_freq[half_d]
        xor r14d, r14d
    .rf_lp:
        cmp r14d, r15d
        jae .rf_done
        movss xmm0, [rbx + M3Engine.hdr + m3k.M3kHeader.rope_theta_bits]
        cvtss2sd xmm0, xmm0             // base = theta
        lea eax, [r14d * 2]
        cvtsi2sd xmm1, eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        cvtsi2sd xmm2, eax
        divsd xmm1, xmm2                // exp = 2j / hd
        call _x87_pow_f64               // xmm0 = theta^(2j/hd)
        movsd xmm1, [rel e_c_one_f64]
        divsd xmm1, xmm0
        movsd [r13 + r14 * 8], xmm1
        inc r14d
        jmp .rf_lp
    .rf_done:
        // Fill rope_cs[p, j] = (cos(p * inv_freq[j]), sin(p * inv_freq[j]))
        xor r8d, r8d                    // p = 0..max_ctx-1
    .rp_lp:
        cmp r8d, [rbx + M3Engine.max_ctx]
        jae .rp_upload
        cvtsi2sd xmm3, r8d
        xor r9d, r9d
    .rj_lp:
        cmp r9d, r15d
        jae .rp_next
        movsd xmm0, [r13 + r9 * 8]
        mulsd xmm0, xmm3
        mov rax, r8
        imul rax, r15
        add rax, r9
        shl rax, 3
        lea rdi, [r12 + rax]            // cos
        lea rsi, [r12 + rax + 4]        // sin
        push r8
        push r9
        call _x87_sincos_f64
        pop r9
        pop r8
        inc r9d
        jmp .rj_lp
    .rp_next:
        inc r8d
        jmp .rp_lp
    .rp_upload:
        mov rdi, rbx
        mov rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_rope]
        mov rdx, r12
        mov eax, [rbx + M3Engine.max_ctx]
        imul rax, r15
        shl rax, 3
        mov rcx, rax
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 10. Precompute sin_div[256] = 10000^(-2k / 512) for Molmo3SinusoidalPosEmbed
        xor r14d, r14d
    .sd_lp:
        cmp r14d, 256
        jae .sd_done
        movsd xmm0, [rel e_c_10000_f64]
        lea eax, [r14d * 2]
        cvtsi2sd xmm1, eax
        mulsd xmm1, [rel e_c_neg_inv512]
        call _x87_pow_f64
        movsd [rbx + M3Engine.sin_div + r14 * 8], xmm0
        inc r14d
        jmp .sd_lp
    .sd_done:

        // 11. Phase 2 Grounding host buffer + exact 80-bit x87 Pointer RoPE table (theta=50000)
        cmp dword [rbx + M3Engine.hdr + m3k.M3kHeader.has_grounding], 0
        je .ok
        mov edi, GRD_HOST_BYTES
        mov esi, sys.PROT_READ | sys.PROT_WRITE
        call linux.mmap_anon
        cmp rax, -4096
        jae .fail
        mov [rbx + M3Engine.grd_host], rax
        mov r12, rax                    // grd_host + GRD_PROPE_OFF (0)

        mov r15d, [rbx + M3Engine.grd_q_dim]
        shr r15d, 1                     // half_q (256 for 8B, 32 for tiny)
        // Store f64 inv_freq[half_q] temporarily at grd_host + GRD_PATCHK_OFF
        lea r13, [r12 + GRD_PATCHK_OFF]
        xor r14d, r14d
    .prf_lp:
        cmp r14d, r15d
        jae .prf_done
        movss xmm0, [rbx + M3Engine.hdr + m3k.M3kHeader.ptr_rope_bits]
        cvtss2sd xmm0, xmm0
        lea eax, [r14d * 2]
        cvtsi2sd xmm1, eax
        mov eax, [rbx + M3Engine.grd_q_dim]
        cvtsi2sd xmm2, eax
        divsd xmm1, xmm2
        call _x87_pow_f64
        movsd xmm1, [rel e_c_one_f64]
        divsd xmm1, xmm0
        movsd [r13 + r14 * 8], xmm1
        inc r14d
        jmp .prf_lp
    .prf_done:
        xor r8d, r8d                    // p = 0..ENG_MAX_IMG_TOKS-1
    .prp_lp:
        cmp r8d, ENG_MAX_IMG_TOKS
        jae .ok
        cvtsi2sd xmm3, r8d
        xor r9d, r9d
    .prj_lp:
        cmp r9d, r15d
        jae .prp_nx
        movsd xmm0, [r13 + r9 * 8]
        mulsd xmm0, xmm3
        mov rax, r8
        imul rax, r15
        add rax, r9
        shl rax, 3
        lea rdi, [r12 + rax]            // cos
        lea rsi, [r12 + rax + 4]        // sin
        push r8
        push r9
        call _x87_sincos_f64
        pop r9
        pop r8
        inc r9d
        jmp .prj_lp
    .prp_nx:
        inc r8d
        jmp .prp_lp

    .ok:
        mov eax, 1
        jmp .done
    .fail_fd:
        mov rdi, [rsp + frame.fd]
        call linux.close
    .fail:
        mov rdi, rbx
        call m3_engine_destroy
    .fail_early:
        xor eax, eax
    .done:
    end
    ret

// ============================================================================
// m3_engine_init(rdi=M3Engine*, rsi=const char* m3k_path) -> rax=1 ok / 0 fail
// ============================================================================
m3_engine_init:
    xor edx, edx
    jmp m3_engine_init_dev

// ============================================================================
// m3_engine_destroy(rdi=M3Engine*) — idempotent full cleanup of BOs, DRM fd, mmaps
// ============================================================================
m3_engine_destroy:
    frame save rbx, r12, align 16
        test rdi, rdi
        jz .done
        mov rbx, rdi
        xor r12d, r12d
    .wb_lp:
        cmp r12d, 4
        jae .wb_done
        imul rax, r12, gt.GpuSlab.SIZE
        cmp qword [rbx + M3Engine.bo_weights + rax + gt.GpuSlab.size], 0
        je .wb_nx
        lea rdi, [rbx + M3Engine.dev]
        lea rsi, [rbx + M3Engine.bo_weights + rax]
        call amdgpu.bo_free
    .wb_nx:
        inc r12d
        jmp .wb_lp
    .wb_done:
        cmp qword [rbx + M3Engine.bo_kv + gt.GpuSlab.size], 0
        je .no_kv_free
        lea rdi, [rbx + M3Engine.dev]
        lea rsi, [rbx + M3Engine.bo_kv]
        call amdgpu.bo_free
    .no_kv_free:
        cmp qword [rbx + M3Engine.bo_scratch + gt.GpuSlab.size], 0
        je .no_scr_free
        lea rdi, [rbx + M3Engine.dev]
        lea rsi, [rbx + M3Engine.bo_scratch]
        call amdgpu.bo_free
    .no_scr_free:
        cmp qword [rbx + M3Engine.bo_code + gt.GpuSlab.size], 0
        je .no_code_free
        lea rdi, [rbx + M3Engine.dev]
        lea rsi, [rbx + M3Engine.bo_code]
        call amdgpu.bo_free
    .no_code_free:
        cmp qword [rbx + M3Engine.bo_io + gt.GpuSlab.size], 0
        je .no_io_free
        lea rdi, [rbx + M3Engine.dev]
        lea rsi, [rbx + M3Engine.bo_io]
        call amdgpu.bo_free
    .no_io_free:
        lea rdi, [rbx + M3Engine.dev]
        call amdgpu.close
        mov rdi, [rbx + M3Engine.grd_host]
        test rdi, rdi
        jz .no_gh_free
        mov esi, GRD_HOST_BYTES
        call linux.munmap
        mov qword [rbx + M3Engine.grd_host], 0
    .no_gh_free:
        mov rdi, [rbx + M3Engine.m3k_map]
        test rdi, rdi
        jz .done
        mov rsi, [rbx + M3Engine.m3k_size]
        call linux.munmap
        mov qword [rbx + M3Engine.m3k_map], 0
        mov qword [rbx + M3Engine.m3k_size], 0
    .done:
    end
    ret

// ============================================================================
// m3_engine_encode_image(rdi=eng, rsi=pixels_f32, rdx=pooling_i32, rcx=pos_ids_i32, r8d=n_crops, r9d=n_img_tokens)
// Runs full SigLIP2 ViT + 3D Sinusoidal PosEmbed + Attention-Pooling Connector -> bo_scratch + off_img_feats
// ============================================================================
m3_engine_encode_image:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream, desc: acs.AmdCsDispatchDesc, pixels: u64, pooling: u64, pos_ids: u64, n_crops: u32, n_toks: u32, n_patches: u32, n_tot: u32, va_x: u64, va_norm: u64, va_q: u64, va_k: u64, va_v: u64, va_ao: u64, va_h0: u64, va_h1: u64, layer: u32, _p0: u32), align 16
        test rdi, rdi
        jz .fail
        test rsi, rsi
        jz .fail
        test rdx, rdx
        jz .fail
        test rcx, rcx
        jz .fail
        test r8d, r8d
        jz .fail
        cmp r8d, 9
        ja .fail
        test r9d, r9d
        jz .fail
        cmp r9d, ENG_MAX_IMG_TOKS
        ja .fail

        mov rbx, rdi
        mov [rsp + frame.pixels], rsi
        mov [rsp + frame.pooling], rdx
        mov [rsp + frame.pos_ids], rcx
        mov [rsp + frame.n_crops], r8d
        mov [rsp + frame.n_toks], r9d

        // n_patches = grid * grid, n_tot = n_crops * n_patches
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_grid]
        imul eax, eax
        test eax, eax
        jz .fail
        mov [rsp + frame.n_patches], eax
        imul eax, r8d
        mov [rsp + frame.n_tot], eax

        // Bounds-check every pooling[0 .. n_toks*4 - 1] entry on CPU before submitting ANY GPU work
        // (prevents out-of-bounds GPU page faults when vit_grid mismatches preprocessor!).
        mov r10d, r9d
        shl r10d, 2
        xor r11d, r11d
    .chk_pool_lp:
        cmp r11d, r10d
        jae .chk_pool_ok
        mov r12d, [rdx + r11 * 4]
        cmp r12d, -1
        je .chk_pool_nx
        cmp r12d, eax
        jae .fail
    .chk_pool_nx:
        inc r11d
        jmp .chk_pool_lp
    .chk_pool_ok:

        // Partition bo_scratch + off_work for ViT:
        //   chunk = align_up(n_tot * vit_hidden * 4, 4096)
        mov r12, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add r12, [rbx + M3Engine.off_work]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov r13d, eax                   // n_tot
        imul r13, rcx
        shl r13, 2
        add r13, 4095
        and r13, ~4095                  // r13 = chunk bytes (1x [n_tot, vit_h])

        mov [rsp + frame.va_x], r12
        add r12, r13
        mov [rsp + frame.va_norm], r12
        add r12, r13
        mov [rsp + frame.va_h0], r12
        add r12, r13
        mov [rsp + frame.va_h1], r12
        add r12, r13
        mov [rsp + frame.va_q], r12
        add r12, r13
        mov [rsp + frame.va_k], r12
        add r12, r13
        mov [rsp + frame.va_v], r12
        add r12, r13
        mov [rsp + frame.va_ao], r12
        // Note: va_q..va_ao spans 4*chunk (~120 MiB for 8B) -> aliases pixels (16.8 MiB) & FFN hidden (114 MiB)!

        // 1. DMA upload pixels_f32 [n_tot, vit_patch_dim_pad] to va_q
        mov rdi, rbx
        mov rsi, [rsp + frame.va_q]
        mov rdx, [rsp + frame.pixels]
        mov ecx, [rsp + frame.n_tot]
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_patch_dim_pad]
        imul rcx, rax
        shl rcx, 2
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 2. Patch embedding (gemm_f16_tiled + bias) + positional_embedding broadcast add
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_VIT_PATCH_EMB
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_patch_dim_pad]
        shr r8d, 5                      // k_blks = K / 32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1 // +bias
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // Add positional_embedding [n_patches * vit_hidden] broadcast across crops
        mov rdi, rbx
        mov esi, SH_ADD_VEC
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rdi, rbx
        mov esi, m3k.TID_VIT_POS_EMB
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rsp + frame.n_tot]
        imul eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rsp + frame.n_patches]
        imul ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        add eax, 255
        shr eax, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3. ViT 25 layers (flush IB every 4 layers so compositor stays silky smooth!)
        mov dword [rsp + frame.layer], 0
    .vit_lp:
        mov r14d, [rsp + frame.layer]
        cmp r14d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_layers]
        jae .vit_done
        imul r15d, r14d, m3k.TID_VIT_STRIDE
        add r15d, m3k.TID_VIT_BASE

        // 3a. attention_norm (LayerNorm mode=1) -> va_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_ATTN_LN]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.ln_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 1
        mov eax, [rbx + M3Engine.inv_vit_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3b. wq, wk, wv (gemm_f16_tiled + bias) -> va_q, va_k, va_v
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, ecx
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax

        // Q (no barrier needed between Q/K/V since they write disjoint buffers!)
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_WQ]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // K
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_WK]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov rax, [rsp + frame.va_k]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // V (barrier after V waits for all Q, K, V!)
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_WV]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov rax, [rsp + frame.va_v]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3c. attn_vit_bidir -> va_ao
        mov rdi, rbx
        mov esi, SH_ATTN_VIT
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_k]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_v]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov eax, [rsp + frame.n_patches]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_heads]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], edx
        mov edx, [rbx + M3Engine.vit_scale_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        mov eax, [rsp + frame.n_crops]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_z], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3d. wo (+bias +residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_WO]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, ecx
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 3 // bias | residual
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3e. ffn_norm (LayerNorm mode=1) -> va_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_FFN_LN]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.ln_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 1
        mov eax, [rbx + M3Engine.inv_vit_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3f. w1 (+bias +gelu_pytorch_tanh) -> va_q (FFN hidden aliases va_q..va_ao!)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_W1]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_inter_pad]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 5 // bias | gelu_tanh
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3g. w2 (+bias +residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.VIT_SLOT_W2]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_inter_pad]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 3 // bias | residual
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3h. Save layer output if layer == vit_feat_layer0 (va_h0) or vit_feat_layer1 (va_h1)
        cmp r14d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_feat_layer0]
        jne .chk_fl1
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rsp + frame.va_h0]
        mov rdx, [rsp + frame.va_x]
        mov rcx, r13
        call gdisp.gpu_emit_dma_copy
    .chk_fl1:
        cmp r14d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_feat_layer1]
        jne .chk_flush
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rsp + frame.va_h1]
        mov rdx, [rsp + frame.va_x]
        mov rcx, r13
        call gdisp.gpu_emit_dma_copy

    .chk_flush:
        // Submit IB every 4 layers to avoid TDR / compositor stutter
        mov eax, r14d
        and eax, 3
        cmp eax, 3
        jne .vit_next
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

    .vit_next:
        inc dword [rsp + frame.layer]
        jmp .vit_lp

    .vit_done:
        // 4. Concat va_h0 (layer0) + va_h1 (layer1) -> va_x (spans va_x + va_norm = 2*chunk!)
        mov rdi, rbx
        mov esi, SH_VIT_CONCAT
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_h0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_h1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        add eax, 255
        shr eax, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // Submit ViT + concat IB before writing staging for sinusoids
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        // 5. Compute 3D interleaved [sin, cos] pos embeddings [n_tot, 1536] on CPU -> DMA to va_h0!
        //    NOTE: va_h0..va_ao is now 6*chunk free (only va_x..va_x+2*chunk holds feats!)
        //    Wait: for tiny n_tot=16, 16*1536*4 = 96 KiB; for 8B n_tot=6561, 6561*1536*4 = 40.3 MiB!
        //    Compute directly into bo_io staging (64 MiB!) and DMA to va_h0 (at least 40+ MiB free in bo_scratch)!
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF
        mov r14, [rsp + frame.pos_ids]
        xor r15d, r15d                  // p = 0..n_tot-1
    .sp_p:
        cmp r15d, [rsp + frame.n_tot]
        jae .sp_upload
        xor r8d, r8d                    // ax = 0..2 (t, h, w)
    .sp_ax:
        cmp r8d, 3
        jae .sp_p_next
        imul eax, r15d, 3
        add eax, r8d
        mov eax, [r14 + rax * 4]
        test eax, eax
        jns .sp_clamped
        xor eax, eax                    // clamp(min=0)
    .sp_clamped:
        cvtsi2sd xmm3, eax
        xor r9d, r9d                    // k = 0..255
    .sp_k:
        cmp r9d, 256
        jae .sp_ax_next
        movsd xmm0, [rbx + M3Engine.sin_div + r9 * 8]
        mulsd xmm0, xmm3
        // dst offset = (p * 1536 + ax * 512 + 2 * k) * 4 -> [sin, cos] interleaved!
        imul rax, r15, 1536
        mov ecx, r8d
        shl ecx, 9
        add rax, rcx
        lea rcx, [r9 * 2]
        add rax, rcx
        shl rax, 2
        lea rsi, [r12 + rax]            // sin @ +0
        lea rdi, [r12 + rax + 4]        // cos @ +4
        push r8
        push r9
        call _x87_sincos_f64
        pop r9
        pop r8
        inc r9d
        jmp .sp_k
    .sp_ax_next:
        inc r8d
        jmp .sp_ax
    .sp_p_next:
        inc r15d
        jmp .sp_p

    .sp_upload:
        mov rdi, rbx
        mov rsi, [rsp + frame.va_h0]
        mov rdx, r12
        mov ecx, [rsp + frame.n_tot]
        imul rcx, 1536 * 4
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 6. Connector: subpatch_pos_embed (+bias +residual into va_x), gather+query, wq/wk/wv, attn_pool, SwiGLU projector -> off_img_feats!
        //    Upload pooling_i32 [n_toks*4] AND mask_u32 [n_toks*4] to bo_scratch right after c_to_pool+c_query
        //    Layout starting at va_h0 (free scratch, >= 200 MiB for 8B, >= 8 MiB for tiny):
        //      Wait: subpatch_pos_embed reads va_h0 [n_tot, 1536], writes residual into va_x [n_tot, d_vit].
        //      So run subpatch_pos_embed FIRST, then reuse va_h0 for connector buffers!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_SUBPATCH_POS
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_h0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shl ecx, 1                      // d_vit = 2 * vit_hidden
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 48
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 3 // bias | residual
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // Submit subpatch_pos_embed so we can freely upload pooling/mask into va_h0 region
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        // Prepare pooling_i32 [n_toks*4] + mask_u32 [n_toks*4] in staging & upload to va_h0
        mov r12, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r12, ENG_STG_OFF
        mov r14d, [rsp + frame.n_toks]
        shl r14d, 2                     // n_toks * 4 ints
        mov rdi, r12
        mov rsi, [rsp + frame.pooling]
        mov edx, r14d
        shl rdx, 2
        call mem.copy

        // Build mask_u32 right after pooling_i32 (aligned 4096)
        mov eax, r14d
        shl eax, 2
        add eax, 4095
        and eax, ~4095
        mov r15d, eax                   // rel offset of mask_u32
        mov rsi, [rsp + frame.pooling]
        lea r8, [r12 + r15]
        xor ecx, ecx
    .mk_lp:
        cmp ecx, r14d
        jae .mk_up
        xor eax, eax
        cmp dword [rsi + rcx * 4], 0
        jl .mk_st
        mov eax, 1
    .mk_st:
        mov [r8 + rcx * 4], eax
        inc ecx
        jmp .mk_lp
    .mk_up:
        lea rcx, [r15 + r15]
        mov rdi, rbx
        mov rsi, [rsp + frame.va_h0]
        mov rdx, r12
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 5b. Phase 2 Grounding image precompute (if has_grounding != 0):
        //     subpatch_hidden(va_x) -> g_sub, subpatch_conv(va_x) -> g_conv, grd_gather_sub -> off_vit_sub & off_vplusc!
        cmp dword [rbx + M3Engine.hdr + m3k.M3kHeader.has_grounding], 0
        je .grd_img_skip

        // Partition temp scratch starting at va_h0 + 2*r15:
        //   r12 = g_sub_raw  [n_tot, grd_sub]
        //   r13 = g_conv_raw [n_tot, grd_sub] (at g_sub_raw + conv_off!)
        //   r14 = g_cproj    [n_tot, grd_sub]
        //   va_ao = g_im2col [n_patches, 9*grd_sub]
        mov r12, [rsp + frame.va_h0]
        add r12, r15
        add r12, r15                    // g_sub_raw
        mov eax, [rsp + frame.n_tot]
        imul eax, [rbx + M3Engine.grd_sub_dim]
        shl rax, 2
        add rax, 4095
        and rax, ~4095                  // rax = conv_off (stride of 1x [n_tot, grd_sub])
        push rax                        // save conv_off on stack (popped right after grd_gather_sub? Wait: keep stack_net balanced, use frame.va_q/k/v!)
        pop rax
        mov [rsp + frame.va_q], rax     // va_q temporarily holds conv_off!
        lea r13, [r12 + rax]            // g_conv_raw
        lea r14, [r13 + rax]            // g_cproj
        lea r8,  [r14 + rax]
        mov [rsp + frame.va_ao], r8     // g_im2col

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        // 5b.1 subpatch_hidden(va_x) -> g_sub_raw (bias=1)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SUB_HID
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], r12
        mov eax, [rsp + frame.n_tot]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shr r8d, 4                      // (2*vit_h) / 32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // 5b.2 subpatch_conv.proj(va_x) -> g_cproj (bias | gelu = 5)
        mov rdi, rbx
        mov esi, m3k.TID_GRD_CONV_PROJ
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], r14
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 5
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 5b.3 Per-crop 3x3 im2col + conv GEMM: g_cproj[c] -> g_im2col -> g_conv_raw[c]
        mov dword [rsp + frame.layer], 0
    .gconv_lp:
        mov eax, [rsp + frame.layer]
        cmp eax, [rsp + frame.n_crops]
        jae .gconv_done
        mov ecx, [rsp + frame.n_patches]
        imul ecx, [rbx + M3Engine.grd_sub_dim]
        imul rax, rcx
        shl rax, 2                      // crop byte offset

        // im2col_3x3(g_cproj + off, g_im2col)
        mov [rsp + frame.va_k], rax     // save crop byte off
        mov rdi, rbx
        mov esi, SH_GRD_IM2COL
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_k]
        add rax, r14
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_grid]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_z], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // conv_w(g_im2col) -> g_conv_raw + off (bias=1)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_CONV_W
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_k]
        add rax, r13
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_patches]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        imul r8d, ecx, 9
        shr r8d, 5                      // (9 * grd_sub) / 32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        inc dword [rsp + frame.layer]
        jmp .gconv_lp
    .gconv_done:

        // 5b.4 grd_gather_sub(g_sub_raw, subpatch_hidden.bias, off_vit_sub, va_h0) -> off_vit_sub & off_vplusc!
        mov rdi, rbx
        mov esi, SH_GRD_GATHER
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], r12
        mov rdi, rbx
        mov esi, m3k.TID_GRD_SUB_HID
        call _eng_tensor_va
        add rax, rdx                    // subpatch_hidden.bias VA!
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_vit_sub]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rsp + frame.va_h0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov eax, [rsp + frame.va_q]     // conv_off
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov rax, [rbx + M3Engine.off_vplusc]
        sub rax, [rbx + M3Engine.off_vit_sub]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], eax
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov eax, [rsp + frame.n_toks]
        shl eax, 2                      // P * 4
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail
    .grd_img_skip:

        // Partition connector GPU buffers starting at va_h0 + 2*r15:
        //   va_pool = va_h0, va_mask = va_h0 + r15
        //   c_to_pool @ va_h1 (recompute cleanly from va_h0 + 2*r15):
        //     to_pool: n_toks * 4 * d_vit * 4
        //     query:   n_toks * d_vit * 4  (immediately after to_pool at u_q_off!)
        //     cq:      n_toks * vit_h * 4
        //     ck:      n_toks * 4 * vit_h * 4
        //     cv:      n_toks * 4 * vit_h * 4
        //     p1/p3:   alias to_pool+query AFTER attn_pool finishes!
        mov r12, [rsp + frame.va_h0]
        add r12, r15
        add r12, r15                    // c_to_pool VA
        mov [rsp + frame.va_h1], r12    // va_h1 = c_to_pool

        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shl ecx, 1                      // d_vit
        imul rax, rcx
        shl rax, 4                      // n_toks * 4 * d_vit * 4 = to_pool bytes
        add rax, 4095
        and rax, ~4095
        mov r13, rax                    // u_q_off (query relative to c_to_pool)
        lea r14, [r12 + r13]            // c_query VA
        mov [rsp + frame.va_norm], r14  // va_norm = c_query

        // cq/ck/cv after c_query
        mov eax, [rsp + frame.n_toks]
        imul rax, rcx
        shl rax, 2
        add rax, 4095
        and rax, ~4095
        add r14, rax
        mov [rsp + frame.va_q], r14     // cq
        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        imul rax, rcx
        shl rax, 2
        add rax, 4095
        and rax, ~4095
        add r14, rax
        mov [rsp + frame.va_k], r14     // ck
        shl rax, 2                      // 4x for [n_toks, 4, vit_h]
        add r14, rax
        mov [rsp + frame.va_v], r14     // cv

        // Record entire Connector pipeline in ONE IB!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        // 6a. conn_gather_query: va_x + pos_bias -> to_pool (va_h1) + query (va_h1 + r13)
        mov rdi, rbx
        mov esi, SH_CONN_GATHER
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        mov esi, m3k.TID_CONN_POS_BIAS
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_h1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rsp + frame.va_h0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shl ecx, 1
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], r13d
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov eax, [rsp + frame.n_toks]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 6b. Connector wq(query)->cq, wk(to_pool)->ck, wv(to_pool)->cv
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_CONN_WQ
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_toks]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, ecx
        shr r8d, 4                      // (2*vit_h)/32 = vit_h/16
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // wk & wv have M = n_toks * 4
        mov eax, [rsp + frame.n_toks]
        shl eax, 2
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        mov rax, [rsp + frame.va_h1]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax

        mov rdi, rbx
        mov esi, m3k.TID_CONN_WK
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov rax, [rsp + frame.va_k]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        mov rdi, rbx
        mov esi, m3k.TID_CONN_WV
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov rax, [rsp + frame.va_v]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 6c. attn_conn_pool (in-place on va_q!)
        mov rdi, rbx
        mov esi, SH_ATTN_POOL
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_q]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_k]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_v]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rsp + frame.va_h0]
        add rax, r15                    // mask_u32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 4
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_heads]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], edx
        mov edx, [rbx + M3Engine.conn_scale_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov eax, [rsp + frame.n_toks]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 6d. SwiGLU image_projector: w1(pooled)->p1, w3(pooled)->p3, swiglu(mode=1)->p1, w2(p1)->off_img_feats!
        //     Put p1 at va_x (start of off_work), p3 at va_x + align(n_toks*conn_inter*4) —
        //     wait: va_q is still live! Where is va_q? Above va_h0! Copy va_q to va_x? No, place p1 & p3 at va_k (above va_q)!
        //     Check size: p1 = n_toks * conn_inter * 4 (max 1600*12288*4 = 78 MiB), p3 = 78 MiB -> 156 MiB!
        //     Put p1 at va_k, and if va_k is near end? Better: copy pooled (only 1600*1152*4 = 7.4 MiB) to off_img_feats? No, copy to va_x (at start of off_work!), then p1 = va_x + 8 MiB, p3 = p1 + p_bytes!
        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        imul rax, rcx
        shl rax, 2
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rsp + frame.va_x]
        mov rdx, [rsp + frame.va_q]
        mov rcx, rax
        call gdisp.gpu_emit_dma_copy
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_barrier_l1

        // p1_va = va_x + align4k(n_toks * vit_h * 4), p3_va = p1_va + align4k(n_toks * conn_inter * 4)
        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        imul rax, rcx
        shl rax, 2
        add rax, 4095
        and rax, ~4095
        mov r12, [rsp + frame.va_x]
        add r12, rax                    // p1_va
        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_inter]
        imul rax, rcx
        shl rax, 2
        add rax, 4095
        and rax, ~4095
        lea r13, [r12 + rax]            // p3_va

        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov eax, [rsp + frame.n_toks]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_inter]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.vit_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 0 // no bias
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax

        // w1 -> p1
        mov rdi, rbx
        mov esi, m3k.TID_CONN_W1
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], r12
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

        // w3 -> p3
        mov rdi, rbx
        mov esi, m3k.TID_CONN_W3
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], r13
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // swiglu(mode=1): silu(p1) * p3 -> p1 (in-place!)
        mov rdi, rbx
        mov esi, SH_SWIGLU
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], r12
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], r13
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], r12
        mov eax, [rsp + frame.n_toks]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_inter]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 1
        imul eax, ecx
        add eax, 255
        shr eax, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // w2(p1) -> bo_scratch + off_img_feats!
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_CONN_W2
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], r12
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_img_feats]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.n_toks]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.conn_inter]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 0
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// ============================================================================
// m3_engine_prefill(rdi=eng, rsi=prompt_ids, rdx=max_kv_pos, ecx=prompt_len, r8d=n_img_tokens)
//   -> rax = next greedy token ID (or -1 on error)
// ============================================================================
m3_engine_prefill:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream, desc: acs.AmdCsDispatchDesc, pids: u64, mkvp: u64, plen: u32, nimg: u32, pos0: u32, m_cur: u32, img_cur: u32, img_out_cur: u32, layer: u32, _p0: u32, va_x: u64, va_norm: u64, va_qkv: u64, va_ao: u64, va_ff: u64, va_act: u64), align 16
        test rdi, rdi
        jz .fail
        test rsi, rsi
        jz .fail
        test rdx, rdx
        jz .fail
        test ecx, ecx
        jz .fail
        cmp ecx, [rdi + M3Engine.max_ctx]
        ja .fail
        cmp r8d, ENG_MAX_IMG_TOKS
        ja .fail
        // Verify actual count of img_patch_id/img_low_id placeholder tokens in prompt_ids <= n_img_tokens
        // so neither multi-image overflow nor injected special tokens can DMA past off_img_feats/off_x_img!
        xor r10d, r10d
        xor r11d, r11d
        mov r12d, [rdi + M3Engine.hdr + m3k.M3kHeader.img_patch_id]
        mov r13d, [rdi + M3Engine.hdr + m3k.M3kHeader.img_low_id]
    .chk_itok_lp:
        cmp r11d, ecx
        jae .chk_itok_done
        mov eax, [rsi + r11 * 4]
        cmp eax, r12d
        je .chk_itok_inc
        cmp eax, r13d
        jne .chk_itok_nx
    .chk_itok_inc:
        inc r10d
    .chk_itok_nx:
        inc r11d
        jmp .chk_itok_lp
    .chk_itok_done:
        cmp r10d, r8d
        ja .fail
        mov rbx, rdi
        mov [rsp + frame.pids], rsi
        mov [rsp + frame.mkvp], rdx
        mov [rsp + frame.plen], ecx
        mov [rsp + frame.nimg], r8d
        mov dword [rbx + M3Engine.kv_pos], 0
        mov dword [rsp + frame.pos0], 0
        mov dword [rsp + frame.img_cur], 0
        mov dword [rsp + frame.img_out_cur], 0

        // Reset Phase 2 Grounding state
        mov dword [rbx + M3Engine.grd_active], 0
        mov dword [rbx + M3Engine.grd_n_img], 0
        mov dword [rbx + M3Engine.grd_patch], 0
        mov dword [rbx + M3Engine.grd_subpatch], 0
        mov dword [rbx + M3Engine.grd_loc], 0
        mov dword [rbx + M3Engine.grd_rotate_by], 0
        mov dword [rbx + M3Engine.grd_patch_res], 0
        mov dword [rbx + M3Engine.grd_list_start], 0
        mov dword [rbx + M3Engine.grd_last_ptok], 0
        mov dword [rbx + M3Engine.grd_prev_tok], 0
        mov dword [rbx + M3Engine.grd_n_points], 0
        mov dword [rbx + M3Engine.grd_pt_valid], 0

        // If has_grounding && n_img_tokens > 0, build image_pos_ids & is_high_tok from prompt_ids!
        cmp dword [rbx + M3Engine.hdr + m3k.M3kHeader.has_grounding], 0
        je .grd_pref_init_done
        test r8d, r8d
        jz .grd_pref_init_done
        mov dword [rbx + M3Engine.grd_active], 1
        mov [rbx + M3Engine.grd_n_img], r8d
        mov r9, [rbx + M3Engine.grd_host]
        xor r10d, r10d                  // cur_img = 0
        xor r11d, r11d                  // local_hi = 0
        xor r12d, r12d                  // pos_offset = 0
        xor r13d, r13d                  // in_img = 0
        xor r14d, r14d                  // t = 0..plen-1
    .gpos_lp:
        cmp r14d, ecx
        jae .grd_pref_init_done
        mov eax, [rsi + r14 * 4]
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.low_start_id]
        je .gpos_start
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.frame_start_id]
        je .gpos_start
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.img_low_id]
        je .gpos_low
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.img_patch_id]
        je .gpos_high
        jmp .gpos_nx
    .gpos_start:
        test r13d, r13d
        jz .gpos_s0
        mov edx, r11d
        test edx, edx
        jnz .gpos_sadd
        mov edx, 1
    .gpos_sadd:
        add r12d, edx
    .gpos_s0:
        xor r11d, r11d
        mov r13d, 1
        jmp .gpos_nx
    .gpos_low:
        cmp r10d, ENG_MAX_IMG_TOKS
        jae .gpos_nx
        mov byte [r9 + GRD_ISHIGH_OFF + r10], 0
        mov edx, r11d
        test edx, edx
        jz .gpos_l0
        dec edx
    .gpos_l0:
        add edx, r12d
        mov [r9 + GRD_POSIDS_OFF + r10 * 4], edx
        inc r10d
        jmp .gpos_nx
    .gpos_high:
        cmp r10d, ENG_MAX_IMG_TOKS
        jae .gpos_nx
        mov byte [r9 + GRD_ISHIGH_OFF + r10], 1
        lea edx, [r12d + r11d]
        mov [r9 + GRD_POSIDS_OFF + r10 * 4], edx
        inc r11d
        inc r10d
    .gpos_nx:
        inc r14d
        jmp .gpos_lp
    .grd_pref_init_done:

        // Partition LLM working scratch starting at bo_scratch + off_work:
        //   va_x (512*H*4), va_norm (512*H*4), va_qkv (512*(nq+2*nkv)*hd*4), va_ao (512*nq*hd*4),
        //   va_ff (512*2*I*4), va_act (512*I*4)
        mov r12, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add r12, [rbx + M3Engine.off_work]
        mov [rsp + frame.va_x], r12
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rax, ENG_PREFILL_CHUNK * 4
        add rax, 4095
        and rax, ~4095
        add r12, rax
        mov [rsp + frame.va_norm], r12
        add r12, rax
        mov [rsp + frame.va_qkv], r12
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        shl eax, 1
        add eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        imul rax, ENG_PREFILL_CHUNK * 4
        add rax, 4095
        and rax, ~4095
        add r12, rax
        mov [rsp + frame.va_ao], r12
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        imul rax, ENG_PREFILL_CHUNK * 4
        add rax, 4095
        and rax, ~4095
        add r12, rax
        mov [rsp + frame.va_ff], r12
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        imul rax, ENG_PREFILL_CHUNK * 8
        add rax, 4095
        and rax, ~4095
        add r12, rax
        mov [rsp + frame.va_act], r12

        // Chunk loop over prompt_len (max ENG_PREFILL_CHUNK = 512 tokens/chunk)
    .chunk_lp:
        mov r13d, [rsp + frame.pos0]
        mov eax, [rsp + frame.plen]
        sub eax, r13d
        jbe .fail
        cmp eax, ENG_PREFILL_CHUNK
        jbe .m_ok
        mov eax, ENG_PREFILL_CHUNK
    .m_ok:
        mov [rsp + frame.m_cur], eax

        // 1. Dequantize host WTE rows for this chunk into bo_io staging + upload to va_x
        mov r14, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r14, ENG_STG_OFF
        xor r15d, r15d
    .emb_lp:
        cmp r15d, [rsp + frame.m_cur]
        jae .emb_up
        mov rcx, [rsp + frame.pids]
        lea eax, [r13d + r15d]
        mov esi, [rcx + rax * 4]
        mov edx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rdx, r15
        shl rdx, 2
        add rdx, r14
        mov rdi, rbx
        call _eng_lookup_wte_row
        inc r15d
        jmp .emb_lp
    .emb_up:
        mov rdi, rbx
        mov rsi, [rsp + frame.va_x]
        mov rdx, r14
        mov ecx, [rsp + frame.m_cur]
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rcx, rax
        shl rcx, 2
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // Clamp max_kv_pos[pos0 .. pos0+m_cur-1] to <= (pos0 + m_cur - 1) so attn_gqa NEVER reads
        // uncomputed future KV slots even if a vision span crosses a chunk boundary, then upload -> off_max_kv
        mov r14, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add r14, ENG_STG_OFF + 33554432 // upper staging half (safe from _eng_dma_upload into ENG_STG_OFF+0)
        mov r8, [rsp + frame.mkvp]
        lea r8, [r8 + r13 * 4]
        mov r9d, [rsp + frame.m_cur]
        lea r10d, [r13d + r9d - 1]      // chunk_end = pos0 + m_cur - 1
        xor r15d, r15d
    .mkvp_clp:
        cmp r15d, r9d
        jae .mkvp_up
        mov eax, [r8 + r15 * 4]
        cmp eax, r10d
        jbe .mkvp_st
        mov eax, r10d
    .mkvp_st:
        mov [r14 + r15 * 4], eax
        inc r15d
        jmp .mkvp_clp
    .mkvp_up:
        mov rdi, rbx
        mov rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_max_kv]
        mov rdx, r14
        mov ecx, r9d
        shl rcx, 2
        call _eng_dma_upload
        test rax, rax
        jz .fail

        // 2. Splice image_features into va_x for any img_patch_id / img_low_id tokens in this chunk via CP-DMA!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        cmp dword [rsp + frame.nimg], 0
        je .splice_done
        xor r15d, r15d
    .sp_lp:
        cmp r15d, [rsp + frame.m_cur]
        jae .splice_done
        mov rcx, [rsp + frame.pids]
        lea eax, [r13d + r15d]
        mov edx, [rcx + rax * 4]
        cmp edx, [rbx + M3Engine.hdr + m3k.M3kHeader.img_patch_id]
        je .do_splice
        cmp edx, [rbx + M3Engine.hdr + m3k.M3kHeader.img_low_id]
        jne .sp_nx
    .do_splice:
        mov eax, [rsp + frame.img_cur]
        cmp eax, [rsp + frame.nimg]
        jae .fail
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shl rcx, 2                      // 1 row bytes
        mov rsi, r15
        imul rsi, rcx
        add rsi, [rsp + frame.va_x]
        imul rdx, rax, 1
        imul rdx, rcx
        add rdx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rdx, [rbx + M3Engine.off_img_feats]
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_dma_copy
        inc dword [rsp + frame.img_cur]
    .sp_nx:
        inc r15d
        jmp .sp_lp
    .splice_done:
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_barrier_l1

        // 3. Run all llm_layers on this chunk (flush IB every 6 layers)
        mov dword [rsp + frame.layer], 0
    .llm_lp:
        mov r14d, [rsp + frame.layer]
        cmp r14d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        jae .llm_done
        imul r15d, r14d, m3k.TID_LLM_STRIDE
        add r15d, m3k.TID_LLM_BASE

        // 3a. attn_norm (RMSNorm mode=0) -> va_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATTN_NORM]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3b. att_proj (gemm_q4_w32_tiled) -> va_qkv
        mov rdi, rbx
        mov esi, SH_GEMM_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATT_PROJ]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        shl ecx, 1
        add ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 0
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3c. qk_rms_rope_kv (in-place Q, writes FP16 K/V into bo_kv + layer * kv_layer_bytes)
        mov rdi, rbx
        mov esi, SH_QK_ROPE
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, r14
        shl rax, 10                     // layer * 1024
        mov rcx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rcx, [rbx + M3Engine.off_qknorm]
        add rcx, rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rcx
        mov rdx, [rbx + M3Engine.off_rope]
        sub rdx, [rbx + M3Engine.off_qknorm]
        sub rdx, rax                    // u_rope_off relative to layer qk_norm!
        mov rax, r14
        imul rax, [rbx + M3Engine.kv_layer_bytes]
        add rax, [rbx + M3Engine.bo_kv + gt.GpuSlab.gpu_va]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov r8d, [rsp + frame.pos0]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], edx
        mov r8d, [rbx + M3Engine.kv_v_off]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 20], r8d
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 24], r8d
        lea eax, [eax + ecx * 2]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3d. attn_gqa_f16kv -> va_ao
        mov rdi, rbx
        mov esi, SH_ATTN_GQA
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, r14
        imul rax, [rbx + M3Engine.kv_layer_bytes]
        add rax, [rbx + M3Engine.bo_kv + gt.GpuSlab.gpu_va]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_max_kv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], ecx
        mov ecx, [rbx + M3Engine.gqa_shift]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], ecx
        mov ecx, [rbx + M3Engine.kv_v_off]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], ecx
        mov ecx, [rbx + M3Engine.llm_scale_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 20], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3e. attn_out (gemm_q4_w32_tiled + residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMM_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATTN_OUT]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1 // +residual
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3f. ff_norm -> va_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_NORM]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3g. ff_proj (gemm_q4_w32_tiled) -> va_ff
        mov rdi, rbx
        mov esi, SH_GEMM_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_PROJ]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_ff]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        shl ecx, 1
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 0
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3h. swiglu_f32 (mode=0, [h, gate]) -> va_act
        mov rdi, rbx
        mov esi, SH_SWIGLU
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_ff]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_act]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.m_cur]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        imul eax, ecx
        add eax, 255
        shr eax, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // 3i. ff_out (gemm_q4_w32_tiled + residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMM_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_OUT]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_act]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rsp + frame.m_cur]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1 // +residual
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // Flush IB every 6 layers
        mov eax, r14d
        xor edx, edx
        mov ecx, 6
        div ecx
        cmp edx, 5
        jne .llm_next
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

    .llm_next:
        inc dword [rsp + frame.layer]
        jmp .llm_lp

    .llm_done:
        // Phase 2: Save pre-ln_f hidden states of image tokens in this chunk into bo_scratch + off_x_img!
        cmp dword [rbx + M3Engine.grd_active], 0
        je .grd_save_done
        xor r15d, r15d
    .gsave_lp:
        cmp r15d, [rsp + frame.m_cur]
        jae .grd_save_done
        mov rcx, [rsp + frame.pids]
        mov eax, [rsp + frame.pos0]
        add eax, r15d
        mov edx, [rcx + rax * 4]
        cmp edx, [rbx + M3Engine.hdr + m3k.M3kHeader.img_patch_id]
        je .do_gsave
        cmp edx, [rbx + M3Engine.hdr + m3k.M3kHeader.img_low_id]
        jne .gsave_nx
    .do_gsave:
        mov eax, [rsp + frame.img_out_cur]
        cmp eax, [rsp + frame.nimg]
        jae .fail
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shl rcx, 2
        mov rdx, r15
        imul rdx, rcx
        add rdx, [rsp + frame.va_x]
        imul rsi, rax, 1
        imul rsi, rcx
        add rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_x_img]
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_dma_copy
        inc dword [rsp + frame.img_out_cur]
    .gsave_nx:
        inc r15d
        jmp .gsave_lp
    .grd_save_done:

        // Advance pos0; if NOT last chunk, submit IB and loop!
        mov eax, [rsp + frame.pos0]
        add eax, [rsp + frame.m_cur]
        mov [rsp + frame.pos0], eax
        cmp eax, [rsp + frame.plen]
        jae .final_head

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail
        jmp .chunk_lp

    .final_head:
        // Phase 2: if grd_active, normalize off_x_img via x_norm (in-place) and compute patch_k -> va_qkv!
        cmp dword [rbx + M3Engine.grd_active], 0
        je .grd_head_skip
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_barrier_l1

        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_x_img]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rdi, rbx
        mov esi, m3k.TID_GRD_XNORM
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov eax, [rbx + M3Engine.grd_n_img]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // patch_k(off_x_img) -> va_qkv [n_img, grd_q] (+bias)
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_PATCH_K
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_x_img]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.grd_n_img]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.grd_q_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 1
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        add eax, 31
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], eax
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch
    .grd_head_skip:

        // Final token = va_x + (m_cur - 1) * llm_hidden * 4 -> ln_f -> lm_head (gemv_q8_w32) -> argmax!
        mov eax, [rsp + frame.m_cur]
        dec eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rax, rcx
        shl rax, 2
        add rax, [rsp + frame.va_x]
        mov r12, rax                    // last_hidden_va

        // ln_f -> va_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], r12
        mov rdi, rbx
        mov esi, m3k.TID_LLM_LNF
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // lm_head (gemv_q8_w32) -> off_logits
        mov rdi, rbx
        mov esi, SH_GEMV_Q8
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_LM_HEAD
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_logits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        shr eax, 5                      // vocab / 32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // argmax_part_f32 (masking Phase 1 grounding tokens [pt_patch_id..corr_patch_id]) -> off_argmax
        mov rdi, rbx
        mov esi, SH_ARGMAX
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_logits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_argmax]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.corr_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], eax
        mov eax, GRD_MASK_ALL
        cmp dword [rbx + M3Engine.grd_active], 0
        je .pref_m_ok
        mov eax, GRD_MASK_NORMAL
    .pref_m_ok:
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 256
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // DMA 2 KiB argmax pairs to bo_io + ENG_STG_OFF!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rdx, [rbx + M3Engine.off_argmax]
        mov ecx, 2048
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        mov eax, [rsp + frame.plen]
        mov [rbx + M3Engine.kv_pos], eax

        // Pick first greedy token BEFORE reading patch_k (which uses bo_io staging!)
        mov rdi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdi, ENG_STG_OFF
        call _eng_pick_argmax
        mov r14, rax                    // save first greedy token!

        // Phase 2: Download patch_k [n_img, grd_q] to grd_host + GRD_PATCHK_OFF & apply pointer RoPE!
        cmp dword [rbx + M3Engine.grd_active], 0
        je .pref_ret
        mov rcx, [rsp + frame.pids]
        mov eax, [rsp + frame.plen]
        dec eax
        mov eax, [rcx + rax * 4]
        mov [rbx + M3Engine.grd_prev_tok], eax

        mov rdi, rbx
        mov rsi, [rsp + frame.va_qkv]
        mov rdx, [rbx + M3Engine.grd_host]
        add rdx, GRD_PATCHK_OFF
        mov ecx, [rbx + M3Engine.grd_n_img]
        imul ecx, [rbx + M3Engine.grd_q_dim]
        shl rcx, 2
        call m3_engine_read_vram
        test rax, rax
        jz .fail

        // Apply exact pointer RoPE to each row p = 0..n_img-1 using img_pos_ids[p]
        mov r12, [rbx + M3Engine.grd_host]
        xor r15d, r15d
    .prope_lp:
        cmp r15d, [rbx + M3Engine.grd_n_img]
        jae .pref_ret
        mov eax, [rbx + M3Engine.grd_q_dim]
        imul rax, r15
        shl rax, 2
        lea rsi, [r12 + GRD_PATCHK_OFF]
        add rsi, rax
        mov edx, [r12 + GRD_POSIDS_OFF + r15 * 4]
        mov rdi, rbx
        call _eng_apply_ptr_rope
        inc r15d
        jmp .prope_lp

    .pref_ret:
        mov rax, r14
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

// ============================================================================
// m3_engine_decode_step(rdi=eng, esi=token_id) -> rax = next greedy token ID (or -1)
// Records ALL 36 layers + ln_f + lm_head + argmax + DMA into ONE single PM4 IB!
// ============================================================================
m3_engine_decode_step:
    frame save rbx, r12, r13, r14, r15, locals(pm4: apm4.AmdPm4Stream, desc: acs.AmdCsDispatchDesc, pos: u32, layer: u32, cur_tok: u32, is_grd_tok: u32, va_x: u64, va_norm: u64, va_qkv: u64, va_ao: u64, va_ff: u64, va_act: u64), align 16
        mov rbx, rdi
        mov [rsp + frame.cur_tok], esi
        mov dword [rbx + M3Engine.grd_pt_valid], 0
        mov eax, [rbx + M3Engine.kv_pos]
        cmp eax, [rbx + M3Engine.max_ctx]
        jae .fail
        mov [rsp + frame.pos], eax

        // Determine if cur_tok is a Phase 2 grounding token needing resolution
        mov dword [rsp + frame.is_grd_tok], 0
        cmp dword [rbx + M3Engine.grd_active], 0
        je .not_gtok
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        je .yes_gtok
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .yes_gtok
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_sub_id]
        je .yes_gtok
        cmp esi, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        jne .not_gtok
    .yes_gtok:
        mov dword [rsp + frame.is_grd_tok], 1
    .not_gtok:

        // 1. Dequantize WTE[token_id] into bo_io + ENG_STG_OFF, and write max_kv_pos=pos at ENG_STG_OFF + 65536
        mov rdx, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdx, ENG_STG_OFF
        mov [rdx + 65536], eax          // u32 max_kv_pos[0] = pos
        call _eng_lookup_wte_row

        // Working VRAM offsets (same layout as prefill, tiny M=1!)
        mov r12, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add r12, [rbx + M3Engine.off_work]
        mov [rsp + frame.va_x], r12
        add r12, 65536
        mov [rsp + frame.va_norm], r12
        add r12, 65536
        mov [rsp + frame.va_qkv], r12
        add r12, 65536
        mov [rsp + frame.va_ao], r12
        add r12, 65536
        mov [rsp + frame.va_ff], r12
        add r12, 131072
        mov [rsp + frame.va_act], r12

        // 2. Record ONE SINGLE PM4 IB for the entire decode step!
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        mov edx, ENG_IB_BYTES >> 2
        call apm4.init
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_begin

        // DMA x_in -> va_x & max_kv_pos[0] -> off_max_kv
        lea rdi, [rsp + frame.pm4]
        mov rsi, [rsp + frame.va_x]
        mov rdx, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rdx, ENG_STG_OFF
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shl rcx, 2
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rsi, [rbx + M3Engine.off_max_kv]
        mov rdx, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rdx, ENG_STG_OFF + 65536
        mov ecx, 4
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_emit_barrier_l1

        // 2b. Phase 2 add_grounding_feedback onto va_x based on grd_prev_tok!
        cmp dword [rbx + M3Engine.grd_active], 0
        je .fb_done
        mov eax, [rbx + M3Engine.grd_prev_tok]
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        je .fb_patch
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .fb_patch
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_sub_id]
        je .fb_sub
        cmp eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        je .fb_loc
        jmp .fb_done

    .fb_patch:
        cmp dword [rbx + M3Engine.grd_patch_res], 0
        je .fb_done
        // va_x += image_features[grd_patch]
        mov rdi, rbx
        mov esi, SH_ADD_VEC
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.grd_patch]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul rax, rcx
        shl rax, 2
        add rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_img_feats]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], 0
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch
        jmp .fb_done

    .fb_sub:
        // va_x += build_subpatch_embeddings(vit_sub[grd_patch, grd_subpatch]) via flags=3 (bias | residual)!
        mov rdi, rbx
        mov esi, SH_GEMM_F16
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_GRD_BLD_SUB
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov eax, [rbx + M3Engine.grd_patch]
        shl eax, 2
        add eax, [rbx + M3Engine.grd_subpatch]
        mov ecx, [rbx + M3Engine.grd_sub_dim]
        imul rax, rcx
        shl rax, 2
        add rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_vit_sub]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.grd_sub_dim]
        shr r8d, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], 3 // bias | residual!
        add ecx, 63
        shr ecx, 6
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch
        jmp .fb_done

    .fb_loc:
        // va_x += build_location_embeddings[grd_loc]
        mov rdi, rbx
        mov esi, SH_ADD_VEC
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rdi, rbx
        mov esi, m3k.TID_GRD_BLD_LOC
        call _eng_tensor_va
        mov r8d, [rbx + M3Engine.grd_loc]
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        imul r8, rcx
        shl r8, 2
        add rax, r8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], 0
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch
    .fb_done:

        mov dword [rsp + frame.layer], 0
    .dec_lp:
        mov r14d, [rsp + frame.layer]
        cmp r14d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_layers]
        jae .dec_head
        imul r15d, r14d, m3k.TID_LLM_STRIDE
        add r15d, m3k.TID_LLM_BASE

        // a. attn_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATTN_NORM]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // b. att_proj (gemv_q4_w32)
        mov rdi, rbx
        mov esi, SH_GEMV_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATT_PROJ]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        shl eax, 1
        add eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // c. qk_rms_rope_kv (M=1 at pos)
        mov rdi, rbx
        mov esi, SH_QK_ROPE
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, r14
        shl rax, 10
        mov rcx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rcx, [rbx + M3Engine.off_qknorm]
        add rcx, rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rcx
        mov rdx, [rbx + M3Engine.off_rope]
        sub rdx, [rbx + M3Engine.off_qknorm]
        sub rdx, rax
        mov rax, r14
        imul rax, [rbx + M3Engine.kv_layer_bytes]
        add rax, [rbx + M3Engine.bo_kv + gt.GpuSlab.gpu_va]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], r8d
        mov r8d, [rsp + frame.pos]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], r8d
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], edx
        mov r8d, [rbx + M3Engine.kv_v_off]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 20], r8d
        mov r8d, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 24], r8d
        lea eax, [eax + ecx * 2]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // d. attn_gqa_f16kv (M=1)
        mov rdi, rbx
        mov esi, SH_ATTN_GQA
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_qkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, r14
        imul rax, [rbx + M3Engine.kv_layer_bytes]
        add rax, [rbx + M3Engine.bo_kv + gt.GpuSlab.gpu_va]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_max_kv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 24], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nkv]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], ecx
        mov ecx, [rbx + M3Engine.gqa_shift]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], ecx
        mov ecx, [rbx + M3Engine.kv_v_off]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 16], ecx
        mov ecx, [rbx + M3Engine.llm_scale_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 20], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // e. attn_out (gemv_q4_w32 + residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMV_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_ATTN_OUT]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_nq]
        imul ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_head_dim]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 1 // +residual
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // f. ff_norm
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_NORM]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // g. ff_proj (gemv_q4_w32)
        mov rdi, rbx
        mov esi, SH_GEMV_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_PROJ]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_ff]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        shr eax, 4                      // (2 * inter) / 32
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // h. swiglu (M=1, mode=0)
        mov rdi, rbx
        mov esi, SH_SWIGLU
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_ff]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_act]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], 1
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        add ecx, 255
        shr ecx, 8
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], ecx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        // i. ff_out (gemv_q4_w32 + residual into va_x!)
        mov rdi, rbx
        mov esi, SH_GEMV_Q4
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        lea esi, [r15d + m3k.LLM_SLOT_FF_OUT]
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_act]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_inter]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 1
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        inc dword [rsp + frame.layer]
        jmp .dec_lp

    .dec_head:
        // If grounding token, also emit x_norm(va_x) -> va_ao before ln_f+lm_head!
        cmp dword [rsp + frame.is_grd_tok], 0
        je .dec_lnf
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        mov esi, m3k.TID_GRD_XNORM
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_ao]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        mov edx, gdisp.GPU_FAST_NO_BARRIER
        call gdisp.gpu_emit_dispatch

    .dec_lnf:
        // ln_f -> lm_head -> (fast path: argmax + DMA; grounding path: submit & resolve_grounding!)
        mov rdi, rbx
        mov esi, SH_NORM
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rsp + frame.va_x]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rdi, rbx
        mov esi, m3k.TID_LLM_LNF
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.rms_eps_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.inv_llm_h_bits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 1
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        mov rdi, rbx
        mov esi, SH_GEMV_Q8
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rdi, rbx
        mov esi, m3k.TID_LM_HEAD
        call _eng_tensor_va
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rsp + frame.va_norm]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_logits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 16], rax
        mov ecx, [rbx + M3Engine.hdr + m3k.M3kHeader.llm_hidden]
        shr ecx, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], ecx
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], edx
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], 0
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        shr eax, 5
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        cmp dword [rsp + frame.is_grd_tok], 0
        jne .dec_submit_grd

        mov rdi, rbx
        mov esi, SH_ARGMAX
        lea rdx, [rsp + frame.desc]
        call _eng_fill_desc
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_logits]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 0], rax
        mov rax, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rax, [rbx + M3Engine.off_argmax]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.buf_va + 8], rax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.vocab_size]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 0], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 4], eax
        mov eax, [rbx + M3Engine.hdr + m3k.M3kHeader.corr_patch_id]
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 8], eax
        mov eax, GRD_MASK_ALL
        cmp dword [rbx + M3Engine.grd_active], 0
        je .dec_m_ok
        mov eax, GRD_MASK_NORMAL
    .dec_m_ok:
        mov [rsp + frame.desc + acs.AmdCsDispatchDesc.uniforms + 12], eax
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_x], 256
        mov dword [rsp + frame.desc + acs.AmdCsDispatchDesc.grid_y], 1
        lea rdi, [rsp + frame.pm4]
        lea rsi, [rsp + frame.desc]
        xor edx, edx
        call gdisp.gpu_emit_dispatch

        lea rdi, [rsp + frame.pm4]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        add rsi, ENG_STG_OFF
        mov rdx, [rbx + M3Engine.bo_scratch + gt.GpuSlab.gpu_va]
        add rdx, [rbx + M3Engine.off_argmax]
        mov ecx, 2048
        call gdisp.gpu_emit_dma_copy

        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        inc dword [rbx + M3Engine.kv_pos]
        mov eax, [rsp + frame.cur_tok]
        mov [rbx + M3Engine.grd_prev_tok], eax
        mov rdi, [rbx + M3Engine.bo_io + gt.GpuSlab.cpu_va]
        add rdi, ENG_STG_OFF
        call _eng_pick_argmax
        jmp .done

    .dec_submit_grd:
        lea rdi, [rsp + frame.pm4]
        call gdisp.gpu_ib_end
        lea rdi, [rsp + frame.pm4]
        call apm4.len_bytes
        mov edx, eax
        lea rdi, [rbx + M3Engine.dev]
        mov rsi, [rbx + M3Engine.bo_io + gt.GpuSlab.gpu_va]
        call gdisp.gpu_submit_and_wait
        test rax, rax
        jnz .fail

        inc dword [rbx + M3Engine.kv_pos]
        mov rdi, rbx
        mov esi, [rsp + frame.cur_tok]
        mov rdx, [rsp + frame.va_ao]
        call _eng_resolve_grounding
        mov edx, [rsp + frame.cur_tok]
        mov [rbx + M3Engine.grd_prev_tok], edx
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

end
end
