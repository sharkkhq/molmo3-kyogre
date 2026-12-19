// src/gpu_dispatch.asm — Fast Bare-Metal RDNA 2 Compute Dispatch, Discrete GPU Picker & CP-DMA Helpers (x86-64)
// Keeps chained ML layers hot in 4 MiB GL2 + 96 MiB Infinity Cache (MALL) + shader I-cache,
// and explicitly targets the discrete AMDGPU (highest VRAM & CU count, rejecting under-sized iGPUs).
// Dependencies: std/gpu/amd/{pm4_regs,gfx10_regs,pm4,compute}, std/gpu/drm/amdgpu_rt, std/abi/drm.

import "std/abi/drm.asm" as drm
import "std/gpu/types.asm" as gt
import "std/gpu/amd/pm4_regs.asm" as apm4r
import "std/gpu/amd/gfx10_regs.asm" as ag10r
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu

// Dispatch barrier flags for gpu_emit_dispatch
GPU_FAST_BARRIER_L1   = 0       // Default: CS_PARTIAL_FLUSH + GLK/GLV/GL1 inv (keeps GL2 + I-cache hot)
GPU_FAST_NO_BARRIER   = 1       // Independent concurrent dispatches
GPU_FAST_BARRIER_GL2  = 2       // Full CS_PARTIAL_FLUSH + GL2 WB + INV

// Minimum VRAM floor for discrete GPU enforcement (1 GiB rejects 512 MiB iGPUs like Radeon 610M)
GPU_MIN_DISCRETE_VRAM = 1073741824

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts (x86-64 SysV AMD64)
// ============================================================================

// gpu_open_discrete(rdi=AmdgpuDevice*, rsi=const char* path_or_null, rdx=u64 min_vram_bytes) -> (rax=GPU_OK/-err, rdx=render_node_num_or_0)
contract gpu_open_discrete
	inputs    rdi, rsi, rdx
	outputs   rax, rdx
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 1280
	stack_net 0
end

// gpu_ib_begin(rdi=AmdPm4Stream*) -> rax=1 ok / 0 fail
contract gpu_ib_begin
	inputs    rdi
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 32
	stack_net 0
end

// gpu_emit_barrier_l1(rdi=AmdPm4Stream*) -> rax=1 ok / 0 fail
contract gpu_emit_barrier_l1
	inputs    rdi
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 32
	stack_net 0
end

// gpu_emit_barrier_gl2(rdi=AmdPm4Stream*) -> rax=1 ok / 0 fail
contract gpu_emit_barrier_gl2
	inputs    rdi
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 32
	stack_net 0
end

// gpu_ib_end(rdi=AmdPm4Stream*) -> rax=1 ok / 0 fail
contract gpu_ib_end
	inputs    rdi
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 48
	stack_net 0
end

// gpu_emit_dispatch(rdi=AmdPm4Stream*, rsi=AmdCsDispatchDesc*, edx=flags) -> rax=1 ok / 0 fail
contract gpu_emit_dispatch
	inputs    rdi, rsi, rdx
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 160
	stack_net 0
end

// gpu_emit_dma_copy(rdi=AmdPm4Stream*, rsi=dst_va, rdx=src_va, rcx=byte_len) -> rax=1 ok / 0 fail
contract gpu_emit_dma_copy
	inputs    rdi, rsi, rdx, rcx
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, r8..r11, flags
	stack_max 32
	stack_net 0
end

// gpu_submit_and_wait(rdi=AmdgpuDevice*, rsi=ib_gpu_va, edx=ib_bytes) -> rax=GPU_OK / -err
contract gpu_submit_and_wait
	inputs    rdi, rsi, rdx
	outputs   rax
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
	stack_max 224
	stack_net 0
end

// ============================================================================
// Implementation
// ============================================================================

region text, align=16

// Explicitly open the dedicated discrete AMDGPU (never accidentally selecting an iGPU).
// If path_or_null != 0, opens that exact DRM render node and validates compute_rings != 0 and vram_bytes >= min_vram_bytes.
// If path_or_null == 0, scans /dev/dri/renderD128..135 and picks the AMDGPU with:
//   - compute_rings != 0 and vram_bytes >= min_vram_bytes
//   - Highest vram_bytes (tie-break: highest cu_count), guaranteeing discrete RX 6700 XT over iGPU.
// Returns (rax=GPU_OK/-err, rdx=render_node_num_or_0).
gpu_open_discrete:
	frame save rbx, r12, r13, r14, r15, locals(probe: amdgpu.AmdgpuDevice, path_buf: u8[32], min_vram: u64, best_vram: u64, best_cu: u32, best_idx: i32), align 16
		test rdi, rdi
		jz .bad_arg
		mov rbx, rdi                // caller dev*
		mov r12, rsi                // explicit path or 0
		mov [rsp + frame.min_vram], rdx

		// Explicit device path override?
		test r12, r12
		jz .auto_scan
		mov rdi, rbx
		mov rsi, r12
		call amdgpu.open_path
		test rax, rax
		jnz .ret_err
		cmp dword [rbx + amdgpu.AmdgpuDevice.compute_rings], 0
		je .explicit_reject
		mov rcx, [rbx + amdgpu.AmdgpuDevice.vram_bytes]
		cmp rcx, [rsp + frame.min_vram]
		jb .explicit_reject_oom
		xor edx, edx
		xor eax, eax
		jmp .done
	.explicit_reject:
		mov rdi, rbx
		call amdgpu.close
		mov rax, gt.GPU_ERR_NO_DEVICE
		xor edx, edx
		jmp .done
	.explicit_reject_oom:
		mov rdi, rbx
		call amdgpu.close
		mov rax, gt.GPU_ERR_OOM
		xor edx, edx
		jmp .done

	.auto_scan:
		mov qword [rbx + amdgpu.AmdgpuDevice.fd], -1
		mov qword [rsp + frame.best_vram], 0
		mov dword [rsp + frame.best_cu], 0
		mov dword [rsp + frame.best_idx], -1

		// Build "/dev/dri/renderD128\0" in path_buf (20 bytes)
		mov dword [rsp + frame.path_buf + 0],  0x7665642f   // "/dev"
		mov dword [rsp + frame.path_buf + 4],  0x6972642f   // "/dri"
		mov dword [rsp + frame.path_buf + 8],  0x6e65722f   // "/ren"
		mov dword [rsp + frame.path_buf + 12], 0x44726564   // "derD"
		mov dword [rsp + frame.path_buf + 16], 0x00383231   // "128\0"

		xor r13d, r13d              // idx = 0..7 -> renderD128..135
	.scan_lp:
		cmp r13d, 8
		jae .scan_done
		lea eax, [r13d + 128]
		cmp eax, 130
		jae .d130
		mov byte [rsp + frame.path_buf + 17], '2'
		sub eax, 120
		add eax, '0'
		mov [rsp + frame.path_buf + 18], al
		jmp .do_probe
	.d130:
		mov byte [rsp + frame.path_buf + 17], '3'
		sub eax, 130
		add eax, '0'
		mov [rsp + frame.path_buf + 18], al
	.do_probe:
		lea rdi, [rsp + frame.probe]
		lea rsi, [rsp + frame.path_buf]
		call amdgpu.open_path
		test rax, rax
		jnz .next_idx

		// Require active compute ring & sufficient VRAM
		cmp dword [rsp + frame.probe + amdgpu.AmdgpuDevice.compute_rings], 0
		je .close_probe
		mov r14, [rsp + frame.probe + amdgpu.AmdgpuDevice.vram_bytes]
		cmp r14, [rsp + frame.min_vram]
		jb .close_probe
		mov r15d, [rsp + frame.probe + amdgpu.AmdgpuDevice.cu_count]

		// Rank by (vram_bytes, cu_count) descending
		cmp dword [rsp + frame.best_idx], -1
		je .take_best
		cmp r14, [rsp + frame.best_vram]
		ja .take_best
		jb .close_probe
		cmp r15d, [rsp + frame.best_cu]
		jbe .close_probe
	.take_best:
		mov [rsp + frame.best_idx], r13d
		mov [rsp + frame.best_vram], r14
		mov [rsp + frame.best_cu], r15d

	.close_probe:
		lea rdi, [rsp + frame.probe]
		call amdgpu.close
	.next_idx:
		inc r13d
		jmp .scan_lp

	.scan_done:
		mov r13d, [rsp + frame.best_idx]
		cmp r13d, -1
		je .no_dev

		// Re-open winning discrete render node directly into caller's dev
		lea eax, [r13d + 128]
		mov r14d, eax
		cmp eax, 130
		jae .w130
		mov byte [rsp + frame.path_buf + 17], '2'
		sub eax, 120
		add eax, '0'
		mov [rsp + frame.path_buf + 18], al
		jmp .open_win
	.w130:
		mov byte [rsp + frame.path_buf + 17], '3'
		sub eax, 130
		add eax, '0'
		mov [rsp + frame.path_buf + 18], al
	.open_win:
		mov rdi, rbx
		lea rsi, [rsp + frame.path_buf]
		call amdgpu.open_path
		test rax, rax
		jnz .ret_err
		mov edx, r14d               // winning render node number (128..135)
		xor eax, eax
		jmp .done

	.no_dev:
		mov qword [rbx + amdgpu.AmdgpuDevice.fd], -1
		mov rax, gt.GPU_ERR_NO_DEVICE
		xor edx, edx
		jmp .done
	.bad_arg:
		mov rax, gt.GPU_ERR_INVALID
	.ret_err:
		xor edx, edx
	.done:
	end
	ret

// Emit once at the beginning of a compute IB: flush/inv I-cache, K/V/L1, and GL2,
// and initialize invariant zero compute SH registers (RSRC3, RESOURCE_LIMITS, TMPRING_SIZE) once per IB.
// Atomic rollback on PM4 stream overflow.
gpu_ib_begin:
	frame save rbx, r12, align 16
		test rdi, rdi
		jz .fail_no_rb
		mov rbx, rdi
		mov r12, [rbx + apm4.AmdPm4Stream.dwords]
		mov esi, apm4r.GCR_GLI_INV_ALL | apm4r.GCR_GLK_INV | apm4r.GCR_GLV_INV | apm4r.GCR_GL1_INV | apm4r.GCR_GL2_WB | apm4r.GCR_GL2_INV
		mov edx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_acquire_mem
		test rax, rax
		jz .fail_rb

		mov rdi, rbx
		mov esi, ag10r.COMPUTE_PGM_RSRC3
		xor edx, edx
		mov ecx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_reg1
		test rax, rax
		jz .fail_rb

		mov rdi, rbx
		mov esi, ag10r.COMPUTE_RESOURCE_LIMITS
		xor edx, edx
		mov ecx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_reg1
		test rax, rax
		jz .fail_rb

		mov rdi, rbx
		mov esi, ag10r.COMPUTE_TMPRING_SIZE
		xor edx, edx
		mov ecx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_reg1
		test rax, rax
		jz .fail_rb
		jmp .done
	.fail_rb:
		mov [rbx + apm4.AmdPm4Stream.dwords], r12
	.fail_no_rb:
		xor eax, eax
	.done:
	end
	ret

// GPU-to-GPU barrier between dependent dispatches: wait for compute waves, inv GLK/GLV/GL1 only.
// Keeps dirty output lines hot in 4 MiB GL2 + 96 MiB Infinity Cache and keeps I-cache hot!
gpu_emit_barrier_l1:
	frame save rbx, align 16
		test rdi, rdi
		jz .fail
		mov rbx, rdi
		mov esi, ag10r.CS_PARTIAL_FLUSH
		mov edx, apm4r.EVENT_INDEX_PARTIAL_FLUSH
		mov ecx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_event_write
		test rax, rax
		jz .fail
		mov rdi, rbx
		mov esi, apm4r.GCR_GLK_INV | apm4r.GCR_GLV_INV | apm4r.GCR_GL1_INV
		mov edx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_acquire_mem
		jmp .done
	.fail:
		xor eax, eax
	.done:
	end
	ret

// Full GPU-to-host / DMA-visible barrier: CS_PARTIAL_FLUSH + GLK/GLV/GL1/GL2 WB+INV.
gpu_emit_barrier_gl2:
	frame save rbx, align 16
		test rdi, rdi
		jz .fail
		mov rbx, rdi
		mov esi, ag10r.CS_PARTIAL_FLUSH
		mov edx, apm4r.EVENT_INDEX_PARTIAL_FLUSH
		mov ecx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_event_write
		test rax, rax
		jz .fail
		mov rdi, rbx
		mov esi, apm4r.GCR_GLK_INV | apm4r.GCR_GLV_INV | apm4r.GCR_GL1_INV | apm4r.GCR_GL2_WB | apm4r.GCR_GL2_INV
		mov edx, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_acquire_mem
		jmp .done
	.fail:
		xor eax, eax
	.done:
	end
	ret

// Emit once at the end of a compute IB: full GL2 writeback/invalidate + 8-dword alignment pad.
gpu_ib_end:
	frame save rbx, align 16
		test rdi, rdi
		jz .fail
		mov rbx, rdi
		call gpu_emit_barrier_gl2
		test rax, rax
		jz .fail
		mov rdi, rbx
		mov esi, 8
		call apm4.emit_pad_align
		jmp .done
	.fail:
		xor eax, eax
	.done:
	end
	ret

// Fast Wave32 compute dispatch without pre-dispatch GL2_INV or I-cache flush.
// Atomic rollback on PM4 stream overflow.
gpu_emit_dispatch:
	frame save rbx, r12, r13, r14, locals(regs: u32[16]), align 16
		test rdi, rdi
		jz .fail_no_rb
		test rsi, rsi
		jz .fail_no_rb
		mov rbx, rdi                // stream
		mov r12, rsi                // desc
		mov r14d, edx               // flags
		mov r13, [rbx + apm4.AmdPm4Stream.dwords]

		// Validate shader VA (256B aligned, nonzero), vgprs, lds_blocks, local & grid dims
		mov rax, [r12 + acs.AmdCsDispatchDesc.shader_gpu_va]
		test rax, rax
		jz .fail_rb
		test rax, 255
		jnz .fail_rb
		mov eax, [r12 + acs.AmdCsDispatchDesc.vgprs]
		test eax, eax
		jz .fail_rb
		cmp eax, 256
		ja .fail_rb
		cmp dword [r12 + acs.AmdCsDispatchDesc.lds_blocks], 128
		ja .fail_rb
		mov eax, [r12 + acs.AmdCsDispatchDesc.local_x]
		test eax, eax
		jz .fail_rb
		mov ecx, [r12 + acs.AmdCsDispatchDesc.local_y]
		test ecx, ecx
		jz .fail_rb
		mov r8d, [r12 + acs.AmdCsDispatchDesc.local_z]
		test r8d, r8d
		jz .fail_rb
		mul rcx
		cmp rax, 1024
		ja .fail_rb
		mul r8
		cmp rax, 1024
		ja .fail_rb
		cmp dword [r12 + acs.AmdCsDispatchDesc.grid_x], 0
		je .fail_rb
		cmp dword [r12 + acs.AmdCsDispatchDesc.grid_y], 0
		je .fail_rb
		cmp dword [r12 + acs.AmdCsDispatchDesc.grid_z], 0
		je .fail_rb

		// 1. COMPUTE_PGM_LO / HI (va >> 8)
		mov rax, [r12 + acs.AmdCsDispatchDesc.shader_gpu_va]
		shr rax, 8
		mov [rsp + frame.regs + 0], eax
		shr rax, 32
		and eax, 0xff
		mov [rsp + frame.regs + 4], eax
		mov rdi, rbx
		mov esi, ag10r.COMPUTE_PGM_LO
		lea rdx, [rsp + frame.regs]
		mov ecx, 2
		mov r8d, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_regs
		test rax, rax
		jz .fail_rb

		// 2. COMPUTE_PGM_RSRC1 & COMPUTE_PGM_RSRC2
		mov eax, [r12 + acs.AmdCsDispatchDesc.vgprs]
		add eax, 7
		shr eax, 3
		sub eax, 1
		and eax, 0x3f
		or eax, (0xc0 << ag10r.COMPUTE_PGM_RSRC1_FLOAT_MODE_SHIFT) | ag10r.COMPUTE_PGM_RSRC1_WGP_MODE_MASK | ag10r.COMPUTE_PGM_RSRC1_MEM_ORDERED_MASK | ag10r.COMPUTE_PGM_RSRC1_FWD_PROGRESS_MASK
		mov [rsp + frame.regs + 0], eax

		mov eax, [r12 + acs.AmdCsDispatchDesc.lds_blocks]
		and eax, 0x1ff
		shl eax, ag10r.COMPUTE_PGM_RSRC2_LDS_SIZE_SHIFT
		or eax, (16 << ag10r.COMPUTE_PGM_RSRC2_USER_SGPR_SHIFT) | ag10r.COMPUTE_PGM_RSRC2_TGID_X_EN_MASK | ag10r.COMPUTE_PGM_RSRC2_TGID_Y_EN_MASK | ag10r.COMPUTE_PGM_RSRC2_TGID_Z_EN_MASK | (2 << ag10r.COMPUTE_PGM_RSRC2_TIDIG_COMP_CNT_SHIFT)
		mov [rsp + frame.regs + 4], eax
		mov rdi, rbx
		mov esi, ag10r.COMPUTE_PGM_RSRC1
		lea rdx, [rsp + frame.regs]
		mov ecx, 2
		mov r8d, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_regs
		test rax, rax
		jz .fail_rb

		// 3. COMPUTE_START_X/Y/Z = 0, COMPUTE_NUM_THREAD_X/Y/Z = local_x/y/z
		//    (COMPUTE_PGM_RSRC3, RESOURCE_LIMITS, TMPRING_SIZE are zeroed once in gpu_ib_begin)
		xor eax, eax
		mov [rsp + frame.regs + 0], eax
		mov [rsp + frame.regs + 4], eax
		mov [rsp + frame.regs + 8], eax
		mov eax, [r12 + acs.AmdCsDispatchDesc.local_x]
		mov [rsp + frame.regs + 12], eax
		mov eax, [r12 + acs.AmdCsDispatchDesc.local_y]
		mov [rsp + frame.regs + 16], eax
		mov eax, [r12 + acs.AmdCsDispatchDesc.local_z]
		mov [rsp + frame.regs + 20], eax
		mov rdi, rbx
		mov esi, ag10r.COMPUTE_START_X
		lea rdx, [rsp + frame.regs]
		mov ecx, 6
		mov r8d, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_regs
		test rax, rax
		jz .fail_rb

		// 5. COMPUTE_USER_DATA_0..15 (buf_va[0..3] in s0..s7 + uniforms[0..7] in s8..s15)
		mov rdi, rbx
		mov esi, ag10r.COMPUTE_USER_DATA_0
		lea rdx, [r12 + acs.AmdCsDispatchDesc.buf_va]
		mov ecx, 16
		mov r8d, apm4r.PM4_SHADER_TYPE_COMPUTE
		call apm4.emit_set_sh_regs
		test rax, rax
		jz .fail_rb

		// 6. PKT3_DISPATCH_DIRECT (Wave32)
		mov rdi, rbx
		mov esi, [r12 + acs.AmdCsDispatchDesc.grid_x]
		mov edx, [r12 + acs.AmdCsDispatchDesc.grid_y]
		mov ecx, [r12 + acs.AmdCsDispatchDesc.grid_z]
		mov r8d, ag10r.COMPUTE_DISPATCH_INITIATOR_COMPUTE_SHADER_EN_MASK | ag10r.COMPUTE_DISPATCH_INITIATOR_FORCE_START_AT_000_MASK | ag10r.COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_MASK
		call apm4.emit_dispatch_direct
		test rax, rax
		jz .fail_rb

		// 7. Post-dispatch barrier policy
		test r14d, GPU_FAST_NO_BARRIER
		jnz .ok
		mov rdi, rbx
		test r14d, GPU_FAST_BARRIER_GL2
		jnz .gl2_bar
		call gpu_emit_barrier_l1
		jmp .chk_bar
	.gl2_bar:
		call gpu_emit_barrier_gl2
	.chk_bar:
		test rax, rax
		jz .fail_rb
	.ok:
		mov eax, 1
		jmp .done

	.fail_rb:
		mov [rbx + apm4.AmdPm4Stream.dwords], r13
	.fail_no_rb:
		xor eax, eax
	.done:
	end
	ret

// CP-DMA GPU-to-GPU / GTT<->VRAM copy on the compute ring.
// gpu_emit_dma_copy(rdi=stream, rsi=dst_va, rdx=src_va, rcx=byte_len) -> rax=1/0
gpu_emit_dma_copy:
	frame save rbx, r12, align 16
		test rdi, rdi
		jz .fail_no_rb
		test rsi, rsi
		jz .fail_no_rb
		test rdx, rdx
		jz .fail_no_rb
		test rcx, rcx
		jz .ok
		mov rbx, [rdi + apm4.AmdPm4Stream.dwords]
		mov r12, [rdi + apm4.AmdPm4Stream.base]
		test r12, r12
		jz .fail_no_rb
		mov r8d, (3 << apm4r.PM4_TYPE3_SHIFT) | (5 << apm4r.PM4_COUNT_SHIFT) | (apm4r.PKT3_DMA_DATA << apm4r.PM4_OPCODE_SHIFT) | (apm4r.PM4_SHADER_TYPE_COMPUTE << apm4r.PM4_SHADER_TYPE_SHIFT)

	.chunk_lp:
		test rcx, rcx
		jz .ok
		mov r9, [rdi + apm4.AmdPm4Stream.dwords]
		lea r10, [r9 + 7]
		cmp r10, [rdi + apm4.AmdPm4Stream.cap]
		ja .fail_rb
		mov rax, rcx
		mov r11d, apm4r.DMA_DATA_MAX_CHUNK
		cmp rax, r11
		jbe .have_chunk
		mov rax, r11
	.have_chunk:
		lea r11, [r12 + r9 * 4]
		mov [r11 + 0], r8d          // PKT3(PKT3_DMA_DATA, 5, COMPUTE)
		mov dword [r11 + 4], apm4r.DMA_DATA_CP_SYNC | apm4r.DMA_DATA_SRC_TC_L2 | apm4r.DMA_DATA_DST_TC_L2
		mov [r11 + 8], edx          // src_lo
		mov r9, rdx
		shr r9, 32
		mov [r11 + 12], r9d         // src_hi
		mov [r11 + 16], esi         // dst_lo
		mov r9, rsi
		shr r9, 32
		mov [r11 + 20], r9d         // dst_hi
		mov [r11 + 24], eax         // byte_count
		mov [rdi + apm4.AmdPm4Stream.dwords], r10
		add rsi, rax
		add rdx, rax
		sub rcx, rax
		jmp .chunk_lp

	.ok:
		mov eax, 1
		jmp .done
	.fail_rb:
		mov [rdi + apm4.AmdPm4Stream.dwords], rbx
	.fail_no_rb:
		xor eax, eax
	.done:
	end
	ret

// Submit a compute IB to ring 0 and wait synchronously with AMDGPU_TIMEOUT_INFINITE.
// gpu_submit_and_wait(rdi=AmdgpuDevice*, rsi=ib_gpu_va, edx=ib_bytes) -> rax=GPU_OK / -err
gpu_submit_and_wait:
	frame save rbx, locals(seq: u64), align 16
		mov rbx, rdi
		mov rcx, rsi
		mov r8d, edx
		mov esi, drm.AMDGPU_HW_IP_COMPUTE
		xor edx, edx
		lea r9, [rsp + frame.seq]
		call amdgpu.submit_ib
		test rax, rax
		jnz .done

		mov rdi, rbx
		mov esi, drm.AMDGPU_HW_IP_COMPUTE
		xor edx, edx
		mov rcx, [rsp + frame.seq]
		mov r8, drm.AMDGPU_TIMEOUT_INFINITE
		call amdgpu.wait_cs
	.done:
	end
	ret

end
end
