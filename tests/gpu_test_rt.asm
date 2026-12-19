// tests/gpu_test_rt.asm — Relocatable ELF64 Object Bridge for Live RX 6700 XT Shader Oracle Tests
// Links with C test harnesses ONLY (production engine is 100% zero-libc bare-metal ELF64).

bits 64

import "std/mem.asm" as mem
import "std/os/linux.asm" as linux
import "std/gpu/types.asm" as gt
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu
import "molmo3/gpu_dispatch.asm" as gdisp
import "molmo3/shaders/matmul.asm" as sh_mm
import "molmo3/shaders/ops.asm" as sh_ops
import "molmo3/shaders/attn.asm" as sh_attn

export k_gpu_open, function
export k_gpu_close, function
export k_gpu_bo_alloc, function
export k_gpu_bo_free, function
export k_gpu_query_ts, function
export k_pm4_init, function
export k_pm4_len_bytes, function
export k_gpu_ib_begin, function
export k_gpu_ib_end, function
export k_gpu_barrier_l1, function
export k_gpu_barrier_gl2, function
export k_gpu_dispatch, function
export k_gpu_dma_copy, function
export k_gpu_submit_wait, function
export k_matmul_shaders, object
export k_ops_shaders, object
export k_attn_shaders, object

region text, alloc, exec, align=16
k_gpu_open:
    xor esi, esi
    mov edx, gdisp.GPU_MIN_DISCRETE_VRAM
    jmp gdisp.gpu_open_discrete
k_gpu_close:       jmp amdgpu.close
k_gpu_bo_alloc:    jmp amdgpu.bo_alloc
k_gpu_bo_free:     jmp amdgpu.bo_free
k_gpu_query_ts:    jmp amdgpu.query_timestamp
k_pm4_init:        jmp apm4.init
k_pm4_len_bytes:   jmp apm4.len_bytes
k_gpu_ib_begin:    jmp gdisp.gpu_ib_begin
k_gpu_ib_end:      jmp gdisp.gpu_ib_end
k_gpu_barrier_l1:  jmp gdisp.gpu_emit_barrier_l1
k_gpu_barrier_gl2: jmp gdisp.gpu_emit_barrier_gl2
k_gpu_dispatch:    jmp gdisp.gpu_emit_dispatch
k_gpu_dma_copy:    jmp gdisp.gpu_emit_dma_copy
k_gpu_submit_wait: jmp gdisp.gpu_submit_and_wait

emit mem.text
emit linux.text
emit apm4.text
emit acs.text
emit amdgpu.text
emit gdisp.text
end

region rodata, alloc, align=256
align 256
sh_gemv_q4:
    emit sh_mm.gemv_q4_w32 as amd_rdna2

align 256
sh_gemv_q8:
    emit sh_mm.gemv_q8_w32 as amd_rdna2

align 256
sh_gemm_q4:
    emit sh_mm.gemm_q4_w32_tiled as amd_rdna2

align 256
sh_gemm_f16:
    emit sh_mm.gemm_f16_tiled as amd_rdna2

align 256
sh_norm:
    emit sh_ops.norm_f32 as amd_rdna2

align 256
sh_swiglu:
    emit sh_ops.swiglu_f32 as amd_rdna2

align 256
sh_qk_rope:
    emit sh_ops.qk_rms_rope_kv as amd_rdna2

align 256
sh_add_vec:
    emit sh_ops.add_vec_f32 as amd_rdna2

align 256
sh_argmax:
    emit sh_ops.argmax_part_f32 as amd_rdna2

align 256
sh_grd_im2col:
    emit sh_ops.grd_im2col_3x3 as amd_rdna2

align 256
sh_grd_gather:
    emit sh_ops.grd_gather_sub as amd_rdna2

align 256
sh_attn_gqa:
    emit sh_attn.attn_gqa_f16kv as amd_rdna2

align 256
sh_attn_vit:
    emit sh_attn.attn_vit_bidir as amd_rdna2

align 256
sh_attn_pool:
    emit sh_attn.attn_conn_pool as amd_rdna2
end

region data, alloc, write, align=16
// struct ShaderBlob { const void *code; uint32_t size, vgprs, lds_blocks, lx, ly, lz; } (32 bytes)
k_matmul_shaders:
    qword sh_gemv_q4
    dword sh_gemv_q4.SIZE, sh_gemv_q4.FULLREGS, sh_gemv_q4.CONSTVEC4S, sh_gemv_q4.LOCAL_X, sh_gemv_q4.LOCAL_Y, sh_gemv_q4.LOCAL_Z

    qword sh_gemv_q8
    dword sh_gemv_q8.SIZE, sh_gemv_q8.FULLREGS, sh_gemv_q8.CONSTVEC4S, sh_gemv_q8.LOCAL_X, sh_gemv_q8.LOCAL_Y, sh_gemv_q8.LOCAL_Z

    qword sh_gemm_q4
    dword sh_gemm_q4.SIZE, sh_gemm_q4.FULLREGS, sh_gemm_q4.CONSTVEC4S, sh_gemm_q4.LOCAL_X, sh_gemm_q4.LOCAL_Y, sh_gemm_q4.LOCAL_Z

    qword sh_gemm_f16
    dword sh_gemm_f16.SIZE, sh_gemm_f16.FULLREGS, sh_gemm_f16.CONSTVEC4S, sh_gemm_f16.LOCAL_X, sh_gemm_f16.LOCAL_Y, sh_gemm_f16.LOCAL_Z

k_ops_shaders:
    qword sh_norm
    dword sh_norm.SIZE, sh_norm.FULLREGS, sh_norm.CONSTVEC4S, sh_norm.LOCAL_X, sh_norm.LOCAL_Y, sh_norm.LOCAL_Z

    qword sh_swiglu
    dword sh_swiglu.SIZE, sh_swiglu.FULLREGS, sh_swiglu.CONSTVEC4S, sh_swiglu.LOCAL_X, sh_swiglu.LOCAL_Y, sh_swiglu.LOCAL_Z

    qword sh_qk_rope
    dword sh_qk_rope.SIZE, sh_qk_rope.FULLREGS, sh_qk_rope.CONSTVEC4S, sh_qk_rope.LOCAL_X, sh_qk_rope.LOCAL_Y, sh_qk_rope.LOCAL_Z

    qword sh_add_vec
    dword sh_add_vec.SIZE, sh_add_vec.FULLREGS, sh_add_vec.CONSTVEC4S, sh_add_vec.LOCAL_X, sh_add_vec.LOCAL_Y, sh_add_vec.LOCAL_Z

    qword sh_argmax
    dword sh_argmax.SIZE, sh_argmax.FULLREGS, sh_argmax.CONSTVEC4S, sh_argmax.LOCAL_X, sh_argmax.LOCAL_Y, sh_argmax.LOCAL_Z

    qword sh_grd_im2col
    dword sh_grd_im2col.SIZE, sh_grd_im2col.FULLREGS, sh_grd_im2col.CONSTVEC4S, sh_grd_im2col.LOCAL_X, sh_grd_im2col.LOCAL_Y, sh_grd_im2col.LOCAL_Z

    qword sh_grd_gather
    dword sh_grd_gather.SIZE, sh_grd_gather.FULLREGS, sh_grd_gather.CONSTVEC4S, sh_grd_gather.LOCAL_X, sh_grd_gather.LOCAL_Y, sh_grd_gather.LOCAL_Z

k_attn_shaders:
    qword sh_attn_gqa
    dword sh_attn_gqa.SIZE, sh_attn_gqa.FULLREGS, sh_attn_gqa.CONSTVEC4S, sh_attn_gqa.LOCAL_X, sh_attn_gqa.LOCAL_Y, sh_attn_gqa.LOCAL_Z

    qword sh_attn_vit
    dword sh_attn_vit.SIZE, sh_attn_vit.FULLREGS, sh_attn_vit.CONSTVEC4S, sh_attn_vit.LOCAL_X, sh_attn_vit.LOCAL_Y, sh_attn_vit.LOCAL_Z

    qword sh_attn_pool
    dword sh_attn_pool.SIZE, sh_attn_pool.FULLREGS, sh_attn_pool.CONSTVEC4S, sh_attn_pool.LOCAL_X, sh_attn_pool.LOCAL_Y, sh_attn_pool.LOCAL_Z
end
