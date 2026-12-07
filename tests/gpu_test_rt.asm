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

region text, alloc, exec, align=16
k_gpu_open:        jmp amdgpu.amdgpu_open_auto
k_gpu_close:       jmp amdgpu.amdgpu_close
k_gpu_bo_alloc:    jmp amdgpu.amdgpu_bo_alloc
k_gpu_bo_free:     jmp amdgpu.amdgpu_bo_free
k_gpu_query_ts:    jmp amdgpu.amdgpu_query_timestamp
k_pm4_init:        jmp apm4.amd_pm4_init
k_pm4_len_bytes:   jmp apm4.amd_pm4_len_bytes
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
end
