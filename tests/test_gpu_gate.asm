// tests/test_gpu_gate.asm — Day-1 Bare-Metal RDNA 2 Gate Test
// Verifies live on RX 6700 XT:
//   1. Pure GPU_MEM_DEVICE_LOCAL VRAM BO (NO_CPU_ACCESS, zero PCIe GTT spill)
//   2. CP-DMA upload (GTT staging -> pure VRAM) & readback (pure VRAM -> GTT staging)
//   3. Chaining 2 dependent compute dispatches inside 1 PM4 IB separated ONLY by
//      gpu_emit_barrier_l1 (keeping dirty activations hot in GL2 with zero GL2_WB!)
//   4. 16,384-element bit-exact verification: out[i] == ((in[i] * 3 + 7) ^ 0x5A5A5A5A)

bits 64
org 0x400000

import "std/elf64_exe.asm" as elf_exe
import "std/abi/linux.asm" as sys
import "std/mem.asm" as mem
import "std/os/linux.asm" as linux
import "std/gpu/types.asm" as gt
import "std/gpu/mem.asm" as gmem
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu
import "molmo3/gpu_dispatch.asm" as gdisp

N_ELEMS   = 16384
BUF_BYTES = N_ELEMS * 4             // 64 KiB
WG_SIZE   = 256
NUM_WGS   = N_ELEMS >> 8            // 64

// Pass 1: dst[i] = src[i] * 3 + 7 (writes dirty lines into GL2 in pure VRAM)
shader compute pass1_mul_add, local=(256, 1, 1)
    buffer src_buf @ 0
    buffer dst_buf @ 1
    uniform u_n    @ 0

    let gid @ v0, off @ v1, x @ v2, c3 @ v3, y @ v4, n @ v5
    gid = global_id.x
    n   = u_n
    if u32 gid < n then
        off = gid << 2
        x   = load32 src_buf[off]
        c3  = 3
        y   = x * c3
        y   = y + 7
        store32 dst_buf[off], y
    end
    end_shader
end

// Pass 2: dst[i] = src[i] ^ 0x5A5A5A5A (reads dirty GL2 lines written by Pass 1!)
shader compute pass2_xor, local=(256, 1, 1)
    buffer src_buf @ 0
    buffer dst_buf @ 1
    uniform u_n    @ 0

    let gid @ v0, off @ v1, x @ v2, mask @ v3, y @ v4, n @ v5
    gid = global_id.x
    n   = u_n
    if u32 gid < n then
        off  = gid << 2
        x    = load32 src_buf[off]
        mask = 0x5A5A5A5A
        y    = x ^ mask
        store32 dst_buf[off], y
    end
    end_shader
end

ehdr:
    emit elf_exe.wx(entry=_start, text_end=text_end, mem_end=bss_end)

contract print_str
    inputs    rdi, rsi
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 16
    stack_net 0
end

contract _start
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r15, flags
    noreturn
end

align 16
print_str:
    frame save align 16
        mov rdx, rsi
        mov rsi, rdi
        mov edi, sys.STDOUT
        call linux.write_all
    end
    ret

_start:
    // 0. Negative test: impossible 1 TiB VRAM floor must reject all GPUs and leave fd == -1
    lea rdi, [rel g_dev]
    xor esi, esi
    mov rdx, 1099511627776          // 1 TiB
    call gdisp.gpu_open_discrete
    cmp rax, gt.GPU_ERR_NO_DEVICE
    jne .fail_open
    cmp qword [rel g_dev + amdgpu.AmdgpuDevice.fd], -1
    jne .fail_open

    // 1. Open discrete AMDGPU (RX 6700 XT, >= 1 GiB VRAM; never 512 MiB iGPU)
    lea rdi, [rel g_dev]
    xor esi, esi
    mov edx, gdisp.GPU_MIN_DISCRETE_VRAM
    call gdisp.gpu_open_discrete
    test rax, rax
    jnz .fail_open
    mov rax, [rel g_dev + amdgpu.AmdgpuDevice.vram_bytes]
    cmp rax, gdisp.GPU_MIN_DISCRETE_VRAM
    jb .fail_open
    cmp dword [rel g_dev + amdgpu.AmdgpuDevice.cu_count], 8
    jb .fail_open

    // 2. Allocate GTT host-visible staging/IB/shader slab (512 KiB)
    lea rdi, [rel g_dev]
    mov esi, 524288
    mov edx, gt.GPU_MEM_HOST_VISIBLE | gt.GPU_MEM_HOST_COHERENT | gt.GPU_MEM_STORAGE_BUF | gt.GPU_MEM_SHADER_CODE
    lea rcx, [rel g_gtt_slab]
    call amdgpu.bo_alloc
    test rax, rax
    jnz .fail_alloc

    // 3. Allocate PURE DEVICE-LOCAL VRAM BO (NO_CPU_ACCESS, 256 KiB -> 3x 64 KiB buffers)
    lea rdi, [rel g_dev]
    mov esi, 262144
    mov edx, gt.GPU_MEM_DEVICE_LOCAL | gt.GPU_MEM_STORAGE_BUF
    lea rcx, [rel g_vram_slab]
    call amdgpu.bo_alloc
    test rax, rax
    jnz .fail_alloc
    // Verify it truly has NO CPU mapping (pure VRAM!)
    cmp qword [rel g_vram_slab + gt.GpuSlab.cpu_va], 0
    jne .fail_vram_flag

    // 4. Sub-allocate IB, shaders, and staging buffers from GTT slab
    lea rdi, [rel g_gtt_arena]
    lea rsi, [rel g_gtt_slab]
    call gmem.arena_init
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_gtt_arena]
    mov esi, 8192
    mov edx, 256
    mov ecx, gt.GPU_MEM_CMD_BUFFER
    lea r8, [rel g_ib_buf]
    call gmem.arena_alloc
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_gtt_arena]
    mov esi, sh_pass1.SIZE
    mov edx, 256
    mov ecx, gt.GPU_MEM_SHADER_CODE
    lea r8, [rel g_sh1_buf]
    call gmem.arena_alloc
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_gtt_arena]
    mov esi, sh_pass2.SIZE
    mov edx, 256
    mov ecx, gt.GPU_MEM_SHADER_CODE
    lea r8, [rel g_sh2_buf]
    call gmem.arena_alloc
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_gtt_arena]
    mov esi, BUF_BYTES
    mov edx, 256
    mov ecx, gt.GPU_MEM_STORAGE_BUF
    lea r8, [rel g_stage_in]
    call gmem.arena_alloc
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_gtt_arena]
    mov esi, BUF_BYTES
    mov edx, 256
    mov ecx, gt.GPU_MEM_STORAGE_BUF
    lea r8, [rel g_stage_out]
    call gmem.arena_alloc
    test rax, rax
    jnz .fail_alloc

    // Upload shader code
    lea rdi, [rel g_sh1_buf]
    xor esi, esi
    lea rdx, [rel sh_pass1]
    mov ecx, sh_pass1.SIZE
    call gmem.buf_upload
    test rax, rax
    jnz .fail_alloc

    lea rdi, [rel g_sh2_buf]
    xor esi, esi
    lea rdx, [rel sh_pass2]
    mov ecx, sh_pass2.SIZE
    call gmem.buf_upload
    test rax, rax
    jnz .fail_alloc

    // Fill stage_in with pattern i * 17 + 5, zero stage_out
    mov r8, [rel g_stage_in + gt.GpuBuffer.cpu_va]
    mov r9, [rel g_stage_out + gt.GpuBuffer.cpu_va]
    xor ecx, ecx
.init_lp:
    cmp ecx, N_ELEMS
    jae .init_done
    imul eax, ecx, 17
    add eax, 5
    mov [r8 + rcx * 4], eax
    mov dword [r9 + rcx * 4], 0
    inc ecx
    jmp .init_lp
.init_done:

    // Compute 3 pure-VRAM buffer VAs: vram+0, vram+64K, vram+128K
    mov r12, [rel g_vram_slab + gt.GpuSlab.gpu_va]          // v_a
    lea r13, [r12 + BUF_BYTES]                              // v_b
    lea r14, [r13 + BUF_BYTES]                              // v_c

    // 5. Record ONE PM4 IB: begin -> DMA GTT->VRAM -> pass1 -> L1-barrier -> pass2 -> GL2-barrier -> DMA VRAM->GTT -> end
    lea rdi, [rel g_pm4]
    mov rsi, [rel g_ib_buf + gt.GpuBuffer.cpu_va]
    mov edx, 2048
    call apm4.init
    test rax, rax
    jz .fail_pm4

    lea rdi, [rel g_pm4]
    call gdisp.gpu_ib_begin
    test rax, rax
    jz .fail_pm4

    // DMA upload stage_in -> v_a
    lea rdi, [rel g_pm4]
    mov rsi, r12
    mov rdx, [rel g_stage_in + gt.GpuBuffer.gpu_va]
    mov ecx, BUF_BYTES
    call gdisp.gpu_emit_dma_copy
    test rax, rax
    jz .fail_pm4

    // Ensure shader L1 sees freshly DMA'd data in GL2
    lea rdi, [rel g_pm4]
    call gdisp.gpu_emit_barrier_l1
    test rax, rax
    jz .fail_pm4

    // Dispatch Pass 1: v_a -> v_b with L1-only post-barrier (dirty lines stay in GL2!)
    lea rdi, [rel g_desc]
    mov esi, acs.AmdCsDispatchDesc.SIZE
    call mem.zero
    mov rax, [rel g_sh1_buf + gt.GpuBuffer.gpu_va]
    mov [rel g_desc + acs.AmdCsDispatchDesc.shader_gpu_va], rax
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.vgprs], sh_pass1.FULLREGS
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.lds_blocks], sh_pass1.CONSTVEC4S
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.local_x], sh_pass1.LOCAL_X
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.local_y], 1
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.local_z], 1
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.grid_x], NUM_WGS
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.grid_y], 1
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.grid_z], 1
    mov [rel g_desc + acs.AmdCsDispatchDesc.buf_va + 0], r12
    mov [rel g_desc + acs.AmdCsDispatchDesc.buf_va + 8], r13
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.uniforms + 0], N_ELEMS

    lea rdi, [rel g_pm4]
    lea rsi, [rel g_desc]
    mov edx, gdisp.GPU_FAST_BARRIER_L1
    call gdisp.gpu_emit_dispatch
    test rax, rax
    jz .fail_pm4

    // Dispatch Pass 2: v_b -> v_c (reads dirty GL2 directly!), followed by L1 barrier
    mov rax, [rel g_sh2_buf + gt.GpuBuffer.gpu_va]
    mov [rel g_desc + acs.AmdCsDispatchDesc.shader_gpu_va], rax
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.vgprs], sh_pass2.FULLREGS
    mov dword [rel g_desc + acs.AmdCsDispatchDesc.lds_blocks], sh_pass2.CONSTVEC4S
    mov [rel g_desc + acs.AmdCsDispatchDesc.buf_va + 0], r13
    mov [rel g_desc + acs.AmdCsDispatchDesc.buf_va + 8], r14

    lea rdi, [rel g_pm4]
    lea rsi, [rel g_desc]
    mov edx, gdisp.GPU_FAST_BARRIER_L1
    call gdisp.gpu_emit_dispatch
    test rax, rax
    jz .fail_pm4

    // DMA readback v_c -> stage_out (reads straight from GL2 via SRC_TC_L2!)
    lea rdi, [rel g_pm4]
    mov rsi, [rel g_stage_out + gt.GpuBuffer.gpu_va]
    mov rdx, r14
    mov ecx, BUF_BYTES
    call gdisp.gpu_emit_dma_copy
    test rax, rax
    jz .fail_pm4

    // Final GL2 WB+INV + 8-dword pad
    lea rdi, [rel g_pm4]
    call gdisp.gpu_ib_end
    test rax, rax
    jz .fail_pm4

    // 6. Submit & wait
    lea rdi, [rel g_pm4]
    call apm4.len_bytes
    mov edx, eax
    lea rdi, [rel g_dev]
    mov rsi, [rel g_ib_buf + gt.GpuBuffer.gpu_va]
    call gdisp.gpu_submit_and_wait
    test rax, rax
    jnz .fail_submit

    // 7. Verify all 16,384 outputs bit-for-bit
    mov r9, [rel g_stage_out + gt.GpuBuffer.cpu_va]
    xor ecx, ecx
.ver_lp:
    cmp ecx, N_ELEMS
    jae .ver_ok
    imul eax, ecx, 17
    add eax, 5
    imul eax, eax, 3
    add eax, 7
    xor eax, 0x5A5A5A5A
    cmp eax, [r9 + rcx * 4]
    jne .fail_mismatch
    inc ecx
    jmp .ver_lp

.ver_ok:
    lea rdi, [rel msg_pass]
    mov esi, msg_pass_end - msg_pass
    call print_str
    lea rdi, [rel g_dev]
    lea rsi, [rel g_vram_slab]
    call amdgpu.bo_free
    lea rdi, [rel g_dev]
    lea rsi, [rel g_gtt_slab]
    call amdgpu.bo_free
    lea rdi, [rel g_dev]
    call amdgpu.close
    xor edi, edi
    call linux.exit

.fail_open:
    mov r15d, 1
    jmp .die
.fail_alloc:
    mov r15d, 2
    jmp .die
.fail_vram_flag:
    mov r15d, 3
    jmp .die
.fail_pm4:
    mov r15d, 4
    jmp .die
.fail_submit:
    mov r15d, 5
    jmp .die
.fail_mismatch:
    mov r15d, 6
.die:
    lea rdi, [rel msg_fail]
    mov esi, msg_fail_end - msg_fail
    call print_str
    mov edi, r15d
    call linux.exit

emit mem.text
emit linux.text
emit gmem.text
emit apm4.text
emit acs.text
emit amdgpu.text
emit gdisp.text

align 256
sh_pass1:
    emit pass1_mul_add as amd_rdna2

align 256
sh_pass2:
    emit pass2_xor as amd_rdna2

msg_pass:
    byte "GPU_GATE_PASS: pure_vram_dma + l1_chained_gl2_hot (16384/16384 exact)\n"
msg_pass_end:

msg_fail:
    byte "GPU_GATE_FAIL\n"
msg_fail_end:

align 0x1000
text_end:

region bss, address=text_end
    g_dev:       reserve amdgpu.AmdgpuDevice, align=16
    g_gtt_slab:  reserve gt.GpuSlab, align=16
    g_vram_slab: reserve gt.GpuSlab, align=16
    g_gtt_arena: reserve gt.GpuArena, align=16
    g_ib_buf:    reserve gt.GpuBuffer, align=16
    g_sh1_buf:   reserve gt.GpuBuffer, align=16
    g_sh2_buf:   reserve gt.GpuBuffer, align=16
    g_stage_in:  reserve gt.GpuBuffer, align=16
    g_stage_out: reserve gt.GpuBuffer, align=16
    g_pm4:       reserve apm4.AmdPm4Stream, align=16
    g_desc:      reserve acs.AmdCsDispatchDesc, align=16
    bss_end:
end
