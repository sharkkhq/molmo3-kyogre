// src/shaders/matmul.asm — Bare-Metal AMD RDNA 2 Quantized & FP16 Matmul Shaders (Scoreboard-Pipelined)
// Zero bytes emitted on import; explicitly emit each shader via `emit <name> as amd_rdna2`.
//
// Exploits Sapphire rdna.asm's deferred VMEM/LGKM scoreboard (RdnaSb) and native v_bfe_u32:
//   - Consecutive global/LDS loads target distinct VGPRs (xr0..xr7, pak0..pak3) so all loads
//     issue back-to-back in flight with a single s_waitcnt instead of serializing per load.
//   - Weight nibble/byte unpacking uses 1-instruction bfe_u32 (v_bfe_u32).
//   - All shaders stay <= 64 VGPRs (16-20 waves/SIMD32) with 100% uniform barriers.
//
// Weight Layouts (all 100% Wave32 128B cache-line coalesced, zero unaligned loads):
//   Q4_W32 (5.00 bpw, affine group=32, w = q * scale + min, q in 0..15):
//     q_data  @ 0        : [N/32][K/32][sub_k=4][lane=32] of u32 (8 K-nibbles/u32)
//     sm_data @ u_sm_off : [N/32][K/32][lane=32] of u32 = pack_f16(scale, min)
//   Q8_W32 (9.00 bpw, biased group=32, w = (q - 128) * scale, q in 0..255):
//     q_data  @ 0        : [N/32][K/32][sub_k=8][lane=32] of u32 (4 K-bytes/u32)
//     s_data  @ u_s_off  : [N/32][K/32][lane=32] of f32 scale
//   F16_W32 (16.0 bpw):
//     w_data  @ 0        : [N/32][K/2][lane=32] of u32 = pack_f16(w_{2k}, w_{2k+1})
//     bias    @ u_bias   : optional f32[N]

// ============================================================================
// 1. gemv_q4_w32: Y[N] = W_q4[N, K] * X[K] (+ Y[N] if u_flags & 1)
//    local=(32, 4, 1), shared=512 B, grid=(N/32, 1, 1)
//    max_vreg = 32 -> FULLREGS = 48 (20 waves/SIMD32)
// ============================================================================
shader compute gemv_q4_w32, local=(32, 4, 1), shared=512
	buffer w_buf @ 0
	buffer x_buf @ 1
	buffer y_buf @ 2
	uniform u_k_blks @ 0
	uniform u_sm_off @ 1
	uniform u_flags  @ 2

	let tx      @ v0
	let ty      @ v1
	let wg      @ v2
	let acc     @ v3
	let b       @ v4
	let k_blks  @ v5
	let q_off   @ v6
	let sm_off  @ v7
	let x_off   @ v8
	let sm_pak  @ v9
	let scale   @ v10
	let wmin    @ v11
	let bsum    @ v12
	let xsum    @ v13
	let q       @ v14
	let qf      @ v15
	let s128    @ v16
	let s512    @ v17
	let s1536   @ v18
	let x0      @ v19
	let x1      @ v20
	let x2      @ v21
	let x3      @ v22
	let x4      @ v23
	let x5      @ v24
	let x6      @ v25
	let x7      @ v26
	let tmp     @ v27
	let pak0    @ v28
	let pak1    @ v29
	let pak2    @ v30
	let pak3    @ v31
	let s384    @ v32

	tx     = local_id.x
	ty     = local_id.y
	wg     = wg_id.x
	k_blks = u_k_blks

	s128   = 128
	s384   = 384
	s512   = 512
	s1536  = 1536

	// Block index base for this WG + wave: blk0 = wg * k_blks + ty
	tmp    = wg * k_blks
	tmp    = tmp + ty
	q_off  = tmp << 9
	pak0   = tx << 2
	q_off  = q_off + pak0
	sm_off = tmp << 7
	sm_off = sm_off + pak0
	tmp    = u_sm_off
	sm_off = sm_off + tmp
	x_off  = ty << 7

	acc    = 0.0
	b      = ty

	while u32 b < k_blks do
		// Issue all 5 weight global loads for this 32-K block in flight simultaneously!
		sm_pak = load32 w_buf[sm_off]
		pak0   = load32 w_buf[q_off]
		q_off  = q_off + s128
		pak1   = load32 w_buf[q_off]
		q_off  = q_off + s128
		pak2   = load32 w_buf[q_off]
		q_off  = q_off + s128
		pak3   = load32 w_buf[q_off]
		q_off  = q_off + s128

		// Sub-block 0 (8 weights)
		x0 = load32 x_buf[x_off]
		x_off = x_off + 4
		x1 = load32 x_buf[x_off]
		x_off = x_off + 4
		x2 = load32 x_buf[x_off]
		x_off = x_off + 4
		x3 = load32 x_buf[x_off]
		x_off = x_off + 4
		x4 = load32 x_buf[x_off]
		x_off = x_off + 4
		x5 = load32 x_buf[x_off]
		x_off = x_off + 4
		x6 = load32 x_buf[x_off]
		x_off = x_off + 4
		x7 = load32 x_buf[x_off]
		x_off = x_off + 4

		scale = f16_lo(sm_pak)
		wmin  = f16_hi(sm_pak)
		bsum  = 0.0
		xsum  = 0.0

		q    = pak0 & 15
		qf   = u32_to_f32(q)
		bsum = fma(qf, x0, bsum)
		xsum = fadd(xsum, x0)
		q    = bfe_u32(pak0, 4, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x1, bsum)
		xsum = fadd(xsum, x1)
		q    = bfe_u32(pak0, 8, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x2, bsum)
		xsum = fadd(xsum, x2)
		q    = bfe_u32(pak0, 12, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x3, bsum)
		xsum = fadd(xsum, x3)
		q    = bfe_u32(pak0, 16, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x4, bsum)
		xsum = fadd(xsum, x4)
		q    = bfe_u32(pak0, 20, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x5, bsum)
		xsum = fadd(xsum, x5)
		q    = bfe_u32(pak0, 24, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x6, bsum)
		xsum = fadd(xsum, x6)
		q    = pak0 >> 28
		qf   = u32_to_f32(q)
		bsum = fma(qf, x7, bsum)
		xsum = fadd(xsum, x7)

		// Sub-block 1 (8 weights)
		x0 = load32 x_buf[x_off]
		x_off = x_off + 4
		x1 = load32 x_buf[x_off]
		x_off = x_off + 4
		x2 = load32 x_buf[x_off]
		x_off = x_off + 4
		x3 = load32 x_buf[x_off]
		x_off = x_off + 4
		x4 = load32 x_buf[x_off]
		x_off = x_off + 4
		x5 = load32 x_buf[x_off]
		x_off = x_off + 4
		x6 = load32 x_buf[x_off]
		x_off = x_off + 4
		x7 = load32 x_buf[x_off]
		x_off = x_off + 4

		q    = pak1 & 15
		qf   = u32_to_f32(q)
		bsum = fma(qf, x0, bsum)
		xsum = fadd(xsum, x0)
		q    = bfe_u32(pak1, 4, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x1, bsum)
		xsum = fadd(xsum, x1)
		q    = bfe_u32(pak1, 8, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x2, bsum)
		xsum = fadd(xsum, x2)
		q    = bfe_u32(pak1, 12, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x3, bsum)
		xsum = fadd(xsum, x3)
		q    = bfe_u32(pak1, 16, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x4, bsum)
		xsum = fadd(xsum, x4)
		q    = bfe_u32(pak1, 20, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x5, bsum)
		xsum = fadd(xsum, x5)
		q    = bfe_u32(pak1, 24, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x6, bsum)
		xsum = fadd(xsum, x6)
		q    = pak1 >> 28
		qf   = u32_to_f32(q)
		bsum = fma(qf, x7, bsum)
		xsum = fadd(xsum, x7)

		// Sub-block 2 (8 weights)
		x0 = load32 x_buf[x_off]
		x_off = x_off + 4
		x1 = load32 x_buf[x_off]
		x_off = x_off + 4
		x2 = load32 x_buf[x_off]
		x_off = x_off + 4
		x3 = load32 x_buf[x_off]
		x_off = x_off + 4
		x4 = load32 x_buf[x_off]
		x_off = x_off + 4
		x5 = load32 x_buf[x_off]
		x_off = x_off + 4
		x6 = load32 x_buf[x_off]
		x_off = x_off + 4
		x7 = load32 x_buf[x_off]
		x_off = x_off + 4

		q    = pak2 & 15
		qf   = u32_to_f32(q)
		bsum = fma(qf, x0, bsum)
		xsum = fadd(xsum, x0)
		q    = bfe_u32(pak2, 4, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x1, bsum)
		xsum = fadd(xsum, x1)
		q    = bfe_u32(pak2, 8, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x2, bsum)
		xsum = fadd(xsum, x2)
		q    = bfe_u32(pak2, 12, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x3, bsum)
		xsum = fadd(xsum, x3)
		q    = bfe_u32(pak2, 16, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x4, bsum)
		xsum = fadd(xsum, x4)
		q    = bfe_u32(pak2, 20, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x5, bsum)
		xsum = fadd(xsum, x5)
		q    = bfe_u32(pak2, 24, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x6, bsum)
		xsum = fadd(xsum, x6)
		q    = pak2 >> 28
		qf   = u32_to_f32(q)
		bsum = fma(qf, x7, bsum)
		xsum = fadd(xsum, x7)

		// Sub-block 3 (8 weights)
		x0 = load32 x_buf[x_off]
		x_off = x_off + 4
		x1 = load32 x_buf[x_off]
		x_off = x_off + 4
		x2 = load32 x_buf[x_off]
		x_off = x_off + 4
		x3 = load32 x_buf[x_off]
		x_off = x_off + 4
		x4 = load32 x_buf[x_off]
		x_off = x_off + 4
		x5 = load32 x_buf[x_off]
		x_off = x_off + 4
		x6 = load32 x_buf[x_off]
		x_off = x_off + 4
		x7 = load32 x_buf[x_off]
		x_off = x_off + 4

		q    = pak3 & 15
		qf   = u32_to_f32(q)
		bsum = fma(qf, x0, bsum)
		xsum = fadd(xsum, x0)
		q    = bfe_u32(pak3, 4, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x1, bsum)
		xsum = fadd(xsum, x1)
		q    = bfe_u32(pak3, 8, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x2, bsum)
		xsum = fadd(xsum, x2)
		q    = bfe_u32(pak3, 12, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x3, bsum)
		xsum = fadd(xsum, x3)
		q    = bfe_u32(pak3, 16, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x4, bsum)
		xsum = fadd(xsum, x4)
		q    = bfe_u32(pak3, 20, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x5, bsum)
		xsum = fadd(xsum, x5)
		q    = bfe_u32(pak3, 24, 4)
		qf   = u32_to_f32(q)
		bsum = fma(qf, x6, bsum)
		xsum = fadd(xsum, x6)
		q    = pak3 >> 28
		qf   = u32_to_f32(q)
		bsum = fma(qf, x7, bsum)
		xsum = fadd(xsum, x7)

		acc    = fma(bsum, scale, acc)
		acc    = fma(xsum, wmin, acc)

		q_off  = q_off + s1536
		sm_off = sm_off + s512
		x_off  = x_off + s384
		b      = b + 4
	end

	// Reduce 4 waves via LDS (batch all 3 LDS loads in flight -> single lgkmcnt(0)!)
	tmp  = ty << 7
	pak0 = tx << 2
	tmp  = tmp + pak0
	store_shared32 [tmp], acc
	barrier

	pak1 = 0
	if u32 ty == pak1 then
		tmp = pak0 + s128
		x0  = load_shared32 [tmp]
		tmp = tmp + s128
		x1  = load_shared32 [tmp]
		tmp = tmp + s128
		x2  = load_shared32 [tmp]

		acc = fadd(acc, x0)
		acc = fadd(acc, x1)
		acc = fadd(acc, x2)

		tmp = wg << 7
		tmp = tmp + pak0

		x3  = u_flags
		x3  = x3 & 1
		if u32 x3 ~= pak1 then
			x4  = load32 y_buf[tmp]
			acc = fadd(acc, x4)
		end
		store32 y_buf[tmp], acc
	end
	end_shader
end

// ============================================================================
// 2. gemv_q8_w32: Y[N] = W_q8[N, K] * X[K] (lm_head decode)
//    local=(32, 4, 1), shared=512 B, grid=(N/32, 1, 1)
//    max_vreg = 30 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute gemv_q8_w32, local=(32, 4, 1), shared=512
	buffer w_buf @ 0
	buffer x_buf @ 1
	buffer y_buf @ 2
	uniform u_k_blks @ 0
	uniform u_s_off  @ 1
	uniform u_flags  @ 2

	let tx       @ v0
	let ty       @ v1
	let wg       @ v2
	let acc      @ v3
	let b        @ v4
	let k_blks   @ v5
	let q_off    @ v6
	let s_off    @ v7
	let x_off    @ v8
	let pak0     @ v9
	let scale    @ v10
	let bsum     @ v11
	let xsum     @ v12
	let q        @ v13
	let qf       @ v14
	let s128     @ v15
	let s512     @ v16
	let s3072    @ v17
	let s384     @ v18
	let neg128f  @ v19
	let x0       @ v20
	let x1       @ v21
	let x2       @ v22
	let x3       @ v23
	let tmp      @ v24
	let half_k   @ v25
	let pak1     @ v26
	let pak2     @ v27
	let pak3     @ v28
	let m255     @ v29
	let two      @ v30

	tx      = local_id.x
	ty      = local_id.y
	wg      = wg_id.x
	k_blks  = u_k_blks

	s128    = 128
	s384    = 384
	s512    = 512
	s3072   = 3072
	m255    = 255
	two     = 2
	neg128f = -128.0

	tmp     = wg * k_blks
	tmp     = tmp + ty
	q_off   = tmp << 10
	pak0    = tx << 2
	q_off   = q_off + pak0
	s_off   = tmp << 7
	s_off   = s_off + pak0
	tmp     = u_s_off
	s_off   = s_off + tmp
	x_off   = ty << 7

	acc     = 0.0
	b       = ty

	while u32 b < k_blks do
		scale = load32 w_buf[s_off]
		bsum  = 0.0
		xsum  = 0.0

		// 2 half-blocks of 16 weights each (4 weight dwords in flight per half-block!)
		half_k = 0
		while u32 half_k < two do
			pak0  = load32 w_buf[q_off]
			q_off = q_off + s128
			pak1  = load32 w_buf[q_off]
			q_off = q_off + s128
			pak2  = load32 w_buf[q_off]
			q_off = q_off + s128
			pak3  = load32 w_buf[q_off]
			q_off = q_off + s128

			// Word 0 (4 weights)
			x0 = load32 x_buf[x_off]
			x_off = x_off + 4
			x1 = load32 x_buf[x_off]
			x_off = x_off + 4
			x2 = load32 x_buf[x_off]
			x_off = x_off + 4
			x3 = load32 x_buf[x_off]
			x_off = x_off + 4

			q    = pak0 & m255
			qf   = u32_to_f32(q)
			bsum = fma(qf, x0, bsum)
			xsum = fadd(xsum, x0)
			q    = bfe_u32(pak0, 8, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x1, bsum)
			xsum = fadd(xsum, x1)
			q    = bfe_u32(pak0, 16, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x2, bsum)
			xsum = fadd(xsum, x2)
			q    = pak0 >> 24
			qf   = u32_to_f32(q)
			bsum = fma(qf, x3, bsum)
			xsum = fadd(xsum, x3)

			// Word 1 (4 weights)
			x0 = load32 x_buf[x_off]
			x_off = x_off + 4
			x1 = load32 x_buf[x_off]
			x_off = x_off + 4
			x2 = load32 x_buf[x_off]
			x_off = x_off + 4
			x3 = load32 x_buf[x_off]
			x_off = x_off + 4

			q    = pak1 & m255
			qf   = u32_to_f32(q)
			bsum = fma(qf, x0, bsum)
			xsum = fadd(xsum, x0)
			q    = bfe_u32(pak1, 8, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x1, bsum)
			xsum = fadd(xsum, x1)
			q    = bfe_u32(pak1, 16, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x2, bsum)
			xsum = fadd(xsum, x2)
			q    = pak1 >> 24
			qf   = u32_to_f32(q)
			bsum = fma(qf, x3, bsum)
			xsum = fadd(xsum, x3)

			// Word 2 (4 weights)
			x0 = load32 x_buf[x_off]
			x_off = x_off + 4
			x1 = load32 x_buf[x_off]
			x_off = x_off + 4
			x2 = load32 x_buf[x_off]
			x_off = x_off + 4
			x3 = load32 x_buf[x_off]
			x_off = x_off + 4

			q    = pak2 & m255
			qf   = u32_to_f32(q)
			bsum = fma(qf, x0, bsum)
			xsum = fadd(xsum, x0)
			q    = bfe_u32(pak2, 8, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x1, bsum)
			xsum = fadd(xsum, x1)
			q    = bfe_u32(pak2, 16, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x2, bsum)
			xsum = fadd(xsum, x2)
			q    = pak2 >> 24
			qf   = u32_to_f32(q)
			bsum = fma(qf, x3, bsum)
			xsum = fadd(xsum, x3)

			// Word 3 (4 weights)
			x0 = load32 x_buf[x_off]
			x_off = x_off + 4
			x1 = load32 x_buf[x_off]
			x_off = x_off + 4
			x2 = load32 x_buf[x_off]
			x_off = x_off + 4
			x3 = load32 x_buf[x_off]
			x_off = x_off + 4

			q    = pak3 & m255
			qf   = u32_to_f32(q)
			bsum = fma(qf, x0, bsum)
			xsum = fadd(xsum, x0)
			q    = bfe_u32(pak3, 8, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x1, bsum)
			xsum = fadd(xsum, x1)
			q    = bfe_u32(pak3, 16, 8)
			qf   = u32_to_f32(q)
			bsum = fma(qf, x2, bsum)
			xsum = fadd(xsum, x2)
			q    = pak3 >> 24
			qf   = u32_to_f32(q)
			bsum = fma(qf, x3, bsum)
			xsum = fadd(xsum, x3)

			half_k = half_k + 1
		end

		bsum  = fma(neg128f, xsum, bsum)
		acc   = fma(bsum, scale, acc)

		q_off = q_off + s3072
		s_off = s_off + s512
		x_off = x_off + s384
		b     = b + 4
	end

	tmp  = ty << 7
	pak0 = tx << 2
	tmp  = tmp + pak0
	store_shared32 [tmp], acc
	barrier

	half_k = 0
	if u32 ty == half_k then
		tmp = pak0 + s128
		x0  = load_shared32 [tmp]
		tmp = tmp + s128
		x1  = load_shared32 [tmp]
		tmp = tmp + s128
		x2  = load_shared32 [tmp]
		acc = fadd(acc, x0)
		acc = fadd(acc, x1)
		acc = fadd(acc, x2)

		tmp = wg << 7
		tmp = tmp + pak0
		x3  = u_flags
		x3  = x3 & 1
		if u32 x3 ~= half_k then
			x3  = load32 y_buf[tmp]
			acc = fadd(acc, x3)
		end
		store32 y_buf[tmp], acc
	end
	end_shader
end

// ============================================================================
// 3. gemm_q4_w32_tiled: Y[M, N] = X[M, K] * W_q4[N, K]^T (+ Y if u_flags & 1)
//    BM=32, BN=64, BK=32; local=(32, 8, 1), shared=4608 B
//    LDS layout: X_sh[32][33] @ 0..4223 (stride 132 B/row), X_sum[32] @ 4224..4351
//    Scoreboard-batched: 8 in-flight LDS loads (xr0..xr7) per weight, 8-wide X_sum reduction!
//    grid=((N + 63)/64, (M + 31)/32, 1)
//    max_vreg = 50 -> FULLREGS = 64 (16 waves/SIMD32)
// ============================================================================
shader compute gemm_q4_w32_tiled, local=(32, 8, 1), shared=4608
	buffer w_buf @ 0
	buffer x_buf @ 1
	buffer y_buf @ 2
	uniform u_m      @ 0
	uniform u_n      @ 1
	uniform u_k_blks @ 2
	uniform u_sm_off @ 3
	uniform u_flags  @ 4

	let tx     @ v0
	let ty     @ v1
	let m_base @ v2
	let n_tile @ v3
	let col    @ v4
	let m_own  @ v5
	let b      @ v6
	let k_blks @ v7
	let q_off  @ v8
	let sm_off @ v9
	let acc0   @ v10
	let acc1   @ v11
	let acc2   @ v12
	let acc3   @ v13
	let acc4   @ v14
	let acc5   @ v15
	let acc6   @ v16
	let acc7   @ v17
	let bsum0  @ v18
	let bsum1  @ v19
	let bsum2  @ v20
	let bsum3  @ v21
	let bsum4  @ v22
	let bsum5  @ v23
	let bsum6  @ v24
	let bsum7  @ v25
	let pak0   @ v26
	let scale  @ v27
	let wmin   @ v28
	let q      @ v29
	let qf     @ v30
	let xr0    @ v31
	let xr1    @ v32
	let xr2    @ v33
	let xr3    @ v34
	let xr4    @ v35
	let xr5    @ v36
	let xr6    @ v37
	let xr7    @ v38
	let s128   @ v39
	let s132   @ v40
	let s4224  @ v41
	let loff   @ v42
	let k_idx  @ v43
	let sub_k  @ v44
	let t0     @ v45
	let t1     @ v46
	let t2     @ v47
	let q2     @ v48
	let qf2    @ v49
	let n_lim  @ v50

	tx     = local_id.x
	ty     = local_id.y
	m_base = wg_id.y
	m_base = m_base << 5                // wg_y * 32
	t0     = wg_id.x
	t0     = t0 << 1                    // wg_x * 2
	t1     = ty & 1                     // wave_n (0..1)
	n_tile = t0 + t1
	col    = n_tile << 5
	col    = col + tx
	m_own  = ty >> 1                    // wave_m (0..3)
	m_own  = m_own << 3                 // 0, 8, 16, 24

	k_blks = u_k_blks
	n_lim  = u_n
	s128   = 128
	s132   = 132
	s4224  = 4224

	// Base weight offsets for n_tile, b=0
	t0     = n_tile * k_blks
	q_off  = t0 << 9
	t1     = tx << 2
	q_off  = q_off + t1
	sm_off = t0 << 7
	sm_off = sm_off + t1
	t2     = u_sm_off
	sm_off = sm_off + t2

	acc0 = 0.0
	acc1 = 0.0
	acc2 = 0.0
	acc3 = 0.0
	acc4 = 0.0
	acc5 = 0.0
	acc6 = 0.0
	acc7 = 0.0

	b = 0
	while u32 b < k_blks do
		// 1. Cooperative load X_sh[32][33]: issue all 4 global rows in flight simultaneously!
		//    Each thread loads rows r0=ty, r1=ty+8, r2=ty+16, r3=ty+24.
		sub_k = k_blks << 7             // k_str = K * 4 bytes/row of X
		k_idx = b << 7                  // b * 32 * 4
		t2    = tx << 2
		k_idx = k_idx + t2              // col byte offset within row
		t2    = u_m                     // m_lim

		// Row 0: ty
		t0 = m_base + ty
		if u32 t0 < t2 then
			loff = t0 * sub_k
			loff = loff + k_idx
			xr0  = load32 x_buf[loff]
		else
			xr0  = 0.0
		end
		// Row 1: ty + 8
		t0 = t0 + 8
		if u32 t0 < t2 then
			loff = t0 * sub_k
			loff = loff + k_idx
			xr1  = load32 x_buf[loff]
		else
			xr1  = 0.0
		end
		// Row 2: ty + 16
		t0 = t0 + 8
		if u32 t0 < t2 then
			loff = t0 * sub_k
			loff = loff + k_idx
			xr2  = load32 x_buf[loff]
		else
			xr2  = 0.0
		end
		// Row 3: ty + 24
		t0 = t0 + 8
		if u32 t0 < t2 then
			loff = t0 * sub_k
			loff = loff + k_idx
			xr3  = load32 x_buf[loff]
		else
			xr3  = 0.0
		end

		// Store all 4 rows into LDS (8 rows * 132 B = 1056 B stride)
		loff = ty * s132
		t0   = tx << 2
		loff = loff + t0
		t1   = 1056
		store_shared32 [loff], xr0
		loff = loff + t1
		store_shared32 [loff], xr1
		loff = loff + t1
		store_shared32 [loff], xr2
		loff = loff + t1
		store_shared32 [loff], xr3
		barrier

		// 2. First wave (ty == 0) computes X_sum[tx] across k=0..31 in 4 batched 8-load chunks!
		t2 = 0
		if u32 ty == t2 then
			loff  = tx * s132
			scale = 0.0
			k_idx = 0
			t1    = 4
			while u32 k_idx < t1 do
				xr0 = load_shared32 [loff]
				loff = loff + 4
				xr1 = load_shared32 [loff]
				loff = loff + 4
				xr2 = load_shared32 [loff]
				loff = loff + 4
				xr3 = load_shared32 [loff]
				loff = loff + 4
				xr4 = load_shared32 [loff]
				loff = loff + 4
				xr5 = load_shared32 [loff]
				loff = loff + 4
				xr6 = load_shared32 [loff]
				loff = loff + 4
				xr7 = load_shared32 [loff]
				loff = loff + 4
				xr0   = fadd(xr0, xr1)
				xr2   = fadd(xr2, xr3)
				xr4   = fadd(xr4, xr5)
				xr6   = fadd(xr6, xr7)
				xr0   = fadd(xr0, xr2)
				xr4   = fadd(xr4, xr6)
				xr0   = fadd(xr0, xr4)
				scale = fadd(scale, xr0)
				k_idx = k_idx + 1
			end
			loff = tx << 2
			loff = loff + s4224
			store_shared32 [loff], scale
		end
		barrier

		// 3. Load scale/min + compute 8 rows x 1 col for this 32-K block
		if u32 col < n_lim then
			pak0  = load32 w_buf[sm_off]
			scale = f16_lo(pak0)
			wmin  = f16_hi(pak0)
		else
			scale = 0.0
			wmin  = 0.0
		end
		sm_off = sm_off + s128

		bsum0 = 0.0
		bsum1 = 0.0
		bsum2 = 0.0
		bsum3 = 0.0
		bsum4 = 0.0
		bsum5 = 0.0
		bsum6 = 0.0
		bsum7 = 0.0

		// Base LDS byte offset for row m_own, k=0
		t2 = m_own * s132

		sub_k = 0
		t1    = 4
		while u32 sub_k < t1 do
			if u32 col < n_lim then
				pak0 = load32 w_buf[q_off]
			else
				pak0 = 0
			end
			q_off = q_off + s128

			// Inner 8-nibble loop unrolled 2x (4 iters x 2 nibbles): half the loop branches + batched xr0..xr7!
			k_idx = 0
			t0    = 4
			while u32 k_idx < t0 do
				q    = pak0 & 15
				q2   = bfe_u32(pak0, 4, 4)
				pak0 = pak0 >> 8
				qf   = u32_to_f32(q)
				qf2  = u32_to_f32(q2)

				loff = t2
				xr0  = load_shared32 [loff]
				loff = loff + s132
				xr1  = load_shared32 [loff]
				loff = loff + s132
				xr2  = load_shared32 [loff]
				loff = loff + s132
				xr3  = load_shared32 [loff]
				loff = loff + s132
				xr4  = load_shared32 [loff]
				loff = loff + s132
				xr5  = load_shared32 [loff]
				loff = loff + s132
				xr6  = load_shared32 [loff]
				loff = loff + s132
				xr7  = load_shared32 [loff]

				bsum0 = fma(qf, xr0, bsum0)
				bsum1 = fma(qf, xr1, bsum1)
				bsum2 = fma(qf, xr2, bsum2)
				bsum3 = fma(qf, xr3, bsum3)
				bsum4 = fma(qf, xr4, bsum4)
				bsum5 = fma(qf, xr5, bsum5)
				bsum6 = fma(qf, xr6, bsum6)
				bsum7 = fma(qf, xr7, bsum7)
				t2    = t2 + 4

				loff = t2
				xr0  = load_shared32 [loff]
				loff = loff + s132
				xr1  = load_shared32 [loff]
				loff = loff + s132
				xr2  = load_shared32 [loff]
				loff = loff + s132
				xr3  = load_shared32 [loff]
				loff = loff + s132
				xr4  = load_shared32 [loff]
				loff = loff + s132
				xr5  = load_shared32 [loff]
				loff = loff + s132
				xr6  = load_shared32 [loff]
				loff = loff + s132
				xr7  = load_shared32 [loff]

				bsum0 = fma(qf2, xr0, bsum0)
				bsum1 = fma(qf2, xr1, bsum1)
				bsum2 = fma(qf2, xr2, bsum2)
				bsum3 = fma(qf2, xr3, bsum3)
				bsum4 = fma(qf2, xr4, bsum4)
				bsum5 = fma(qf2, xr5, bsum5)
				bsum6 = fma(qf2, xr6, bsum6)
				bsum7 = fma(qf2, xr7, bsum7)

				t2    = t2 + 4
				k_idx = k_idx + 1
			end

			sub_k = sub_k + 1
		end

		// Fold scale & min once per 32-weight block (batch all 8 X_sum LDS loads into xr0..xr7!)
		loff = m_own << 2
		loff = loff + s4224
		xr0  = load_shared32 [loff]
		loff = loff + 4
		xr1  = load_shared32 [loff]
		loff = loff + 4
		xr2  = load_shared32 [loff]
		loff = loff + 4
		xr3  = load_shared32 [loff]
		loff = loff + 4
		xr4  = load_shared32 [loff]
		loff = loff + 4
		xr5  = load_shared32 [loff]
		loff = loff + 4
		xr6  = load_shared32 [loff]
		loff = loff + 4
		xr7  = load_shared32 [loff]

		acc0 = fma(bsum0, scale, acc0)
		acc0 = fma(xr0, wmin, acc0)
		acc1 = fma(bsum1, scale, acc1)
		acc1 = fma(xr1, wmin, acc1)
		acc2 = fma(bsum2, scale, acc2)
		acc2 = fma(xr2, wmin, acc2)
		acc3 = fma(bsum3, scale, acc3)
		acc3 = fma(xr3, wmin, acc3)
		acc4 = fma(bsum4, scale, acc4)
		acc4 = fma(xr4, wmin, acc4)
		acc5 = fma(bsum5, scale, acc5)
		acc5 = fma(xr5, wmin, acc5)
		acc6 = fma(bsum6, scale, acc6)
		acc6 = fma(xr6, wmin, acc6)
		acc7 = fma(bsum7, scale, acc7)
		acc7 = fma(xr7, wmin, acc7)

		barrier
		b = b + 1
	end

	// Store 8 output rows for col
	t0 = u_n
	if u32 col < t0 then
		sub_k = u_m                     // m_lim
		t1    = u_flags
		t1    = t1 & 1
		k_idx = 0
		t2    = m_base + m_own

		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr0  = load32 y_buf[loff]
				acc0 = fadd(acc0, xr0)
			end
			store32 y_buf[loff], acc0
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr1  = load32 y_buf[loff]
				acc1 = fadd(acc1, xr1)
			end
			store32 y_buf[loff], acc1
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr2  = load32 y_buf[loff]
				acc2 = fadd(acc2, xr2)
			end
			store32 y_buf[loff], acc2
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr3  = load32 y_buf[loff]
				acc3 = fadd(acc3, xr3)
			end
			store32 y_buf[loff], acc3
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr4  = load32 y_buf[loff]
				acc4 = fadd(acc4, xr4)
			end
			store32 y_buf[loff], acc4
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr5  = load32 y_buf[loff]
				acc5 = fadd(acc5, xr5)
			end
			store32 y_buf[loff], acc5
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr6  = load32 y_buf[loff]
				acc6 = fadd(acc6, xr6)
			end
			store32 y_buf[loff], acc6
		end
		t2 = t2 + 1
		if u32 t2 < sub_k then
			loff = t2 * t0
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= k_idx then
				xr7  = load32 y_buf[loff]
				acc7 = fadd(acc7, xr7)
			end
			store32 y_buf[loff], acc7
		end
	end
	end_shader
end

// ============================================================================
// 4. gemm_f16_tiled: Y[M, N] = X[M, K] * W_f16[N, K]^T (+ bias) (+ residual) (gelu_tanh)
//    BM=32, BN=64, BK=32; local=(32, 8, 1), shared=4224 B (X_sh[32][33])
//    u_flags: bit0=+bias (@ u_bias_off in w_buf), bit1=+residual (y_buf), bit2=gelu_pytorch_tanh
//    Scoreboard-batched: 4 in-flight FP16-pair W loads, 8 in-flight LDS loads (xr0..xr7)!
//    grid=((N + 63)/64, (M + 31)/32, 1)
//    max_vreg = 45 -> FULLREGS = 56 (18 waves/SIMD32)
// ============================================================================
shader compute gemm_f16_tiled, local=(32, 8, 1), shared=4224
	buffer w_buf @ 0
	buffer x_buf @ 1
	buffer y_buf @ 2
	uniform u_m        @ 0
	uniform u_n        @ 1
	uniform u_k_blks   @ 2      // K / 32
	uniform u_bias_off @ 3      // byte offset of bias[N] inside w_buf
	uniform u_flags    @ 4

	let tx     @ v0
	let ty     @ v1
	let m_base @ v2
	let n_tile @ v3
	let col    @ v4
	let m_own  @ v5
	let b      @ v6
	let k_blks @ v7
	let w_off  @ v8
	let acc0   @ v9
	let acc1   @ v10
	let acc2   @ v11
	let acc3   @ v12
	let acc4   @ v13
	let acc5   @ v14
	let acc6   @ v15
	let acc7   @ v16
	let pak0   @ v17
	let pak1   @ v18
	let pak2   @ v19
	let pak3   @ v20
	let w0     @ v21
	let w1     @ v22
	let xr0    @ v23
	let xr1    @ v24
	let xr2    @ v25
	let xr3    @ v26
	let xr4    @ v27
	let xr5    @ v28
	let xr6    @ v29
	let xr7    @ v30
	let s128   @ v31
	let s132   @ v32
	let loff   @ v33
	let k_idx  @ v34
	let t0     @ v35
	let t1     @ v36
	let t2     @ v37
	let m_lim  @ v38
	let k_str  @ v39
	let bias_v @ v40
	let flg    @ v41
	let z0     @ v42
	let gtmp   @ v43
	let s1056  @ v44
	let n_lim  @ v45

	tx     = local_id.x
	ty     = local_id.y
	m_base = wg_id.y
	m_base = m_base << 5
	t0     = wg_id.x
	t0     = t0 << 1
	t1     = ty & 1
	n_tile = t0 + t1
	col    = n_tile << 5
	col    = col + tx
	m_own  = ty >> 1
	m_own  = m_own << 3

	k_blks = u_k_blks
	m_lim  = u_m
	n_lim  = u_n
	k_str  = k_blks << 7                // K * 4 bytes/row of X
	s128   = 128
	s132   = 132
	s1056  = 1056

	// W_f16 layout: [N/32][K/2][32] of u32 -> 16 dwords/lane per 32-K block -> 2048 B/block
	t0     = n_tile * k_blks
	w_off  = t0 << 11                   // * 2048
	t1     = tx << 2
	w_off  = w_off + t1

	acc0 = 0.0
	acc1 = 0.0
	acc2 = 0.0
	acc3 = 0.0
	acc4 = 0.0
	acc5 = 0.0
	acc6 = 0.0
	acc7 = 0.0

	b = 0
	while u32 b < k_blks do
		// 1. Cooperative load X_sh[32][33]: all 4 global rows in flight simultaneously!
		k_idx = b << 7
		t1    = tx << 2
		k_idx = k_idx + t1

		t0 = m_base + ty
		if u32 t0 < m_lim then
			loff = t0 * k_str
			loff = loff + k_idx
			xr0  = load32 x_buf[loff]
		else
			xr0  = 0.0
		end
		t0 = t0 + 8
		if u32 t0 < m_lim then
			loff = t0 * k_str
			loff = loff + k_idx
			xr1  = load32 x_buf[loff]
		else
			xr1  = 0.0
		end
		t0 = t0 + 8
		if u32 t0 < m_lim then
			loff = t0 * k_str
			loff = loff + k_idx
			xr2  = load32 x_buf[loff]
		else
			xr2  = 0.0
		end
		t0 = t0 + 8
		if u32 t0 < m_lim then
			loff = t0 * k_str
			loff = loff + k_idx
			xr3  = load32 x_buf[loff]
		else
			xr3  = 0.0
		end

		loff = ty * s132
		loff = loff + t1
		store_shared32 [loff], xr0
		loff = loff + s1056
		store_shared32 [loff], xr1
		loff = loff + s1056
		store_shared32 [loff], xr2
		loff = loff + s1056
		store_shared32 [loff], xr3
		barrier

		// 2. 4 iterations x 4 FP16-pair loads (= 32 K elements): 4 VMEM loads in flight + 8 batched LDS loads!
		t2    = m_own * s132
		k_idx = 0
		t1    = 4
		while u32 k_idx < t1 do
			if u32 col < n_lim then
				pak0  = load32 w_buf[w_off]
				w_off = w_off + s128
				pak1  = load32 w_buf[w_off]
				w_off = w_off + s128
				pak2  = load32 w_buf[w_off]
				w_off = w_off + s128
				pak3  = load32 w_buf[w_off]
				w_off = w_off + s128
			else
				pak0  = 0
				pak1  = 0
				pak2  = 0
				pak3  = 0
				w_off = w_off + 512
			end

			// Pair 0 (pak0): even K
			w0   = f16_lo(pak0)
			w1   = f16_hi(pak0)
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w0, xr0, acc0)
			acc1 = fma(w0, xr1, acc1)
			acc2 = fma(w0, xr2, acc2)
			acc3 = fma(w0, xr3, acc3)
			acc4 = fma(w0, xr4, acc4)
			acc5 = fma(w0, xr5, acc5)
			acc6 = fma(w0, xr6, acc6)
			acc7 = fma(w0, xr7, acc7)
			t2   = t2 + 4
			// Pair 0: odd K
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w1, xr0, acc0)
			acc1 = fma(w1, xr1, acc1)
			acc2 = fma(w1, xr2, acc2)
			acc3 = fma(w1, xr3, acc3)
			acc4 = fma(w1, xr4, acc4)
			acc5 = fma(w1, xr5, acc5)
			acc6 = fma(w1, xr6, acc6)
			acc7 = fma(w1, xr7, acc7)
			t2   = t2 + 4

			// Pair 1 (pak1): even K
			w0   = f16_lo(pak1)
			w1   = f16_hi(pak1)
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w0, xr0, acc0)
			acc1 = fma(w0, xr1, acc1)
			acc2 = fma(w0, xr2, acc2)
			acc3 = fma(w0, xr3, acc3)
			acc4 = fma(w0, xr4, acc4)
			acc5 = fma(w0, xr5, acc5)
			acc6 = fma(w0, xr6, acc6)
			acc7 = fma(w0, xr7, acc7)
			t2   = t2 + 4
			// Pair 1: odd K
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w1, xr0, acc0)
			acc1 = fma(w1, xr1, acc1)
			acc2 = fma(w1, xr2, acc2)
			acc3 = fma(w1, xr3, acc3)
			acc4 = fma(w1, xr4, acc4)
			acc5 = fma(w1, xr5, acc5)
			acc6 = fma(w1, xr6, acc6)
			acc7 = fma(w1, xr7, acc7)
			t2   = t2 + 4

			// Pair 2 (pak2): even K
			w0   = f16_lo(pak2)
			w1   = f16_hi(pak2)
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w0, xr0, acc0)
			acc1 = fma(w0, xr1, acc1)
			acc2 = fma(w0, xr2, acc2)
			acc3 = fma(w0, xr3, acc3)
			acc4 = fma(w0, xr4, acc4)
			acc5 = fma(w0, xr5, acc5)
			acc6 = fma(w0, xr6, acc6)
			acc7 = fma(w0, xr7, acc7)
			t2   = t2 + 4
			// Pair 2: odd K
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w1, xr0, acc0)
			acc1 = fma(w1, xr1, acc1)
			acc2 = fma(w1, xr2, acc2)
			acc3 = fma(w1, xr3, acc3)
			acc4 = fma(w1, xr4, acc4)
			acc5 = fma(w1, xr5, acc5)
			acc6 = fma(w1, xr6, acc6)
			acc7 = fma(w1, xr7, acc7)
			t2   = t2 + 4

			// Pair 3 (pak3): even K
			w0   = f16_lo(pak3)
			w1   = f16_hi(pak3)
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w0, xr0, acc0)
			acc1 = fma(w0, xr1, acc1)
			acc2 = fma(w0, xr2, acc2)
			acc3 = fma(w0, xr3, acc3)
			acc4 = fma(w0, xr4, acc4)
			acc5 = fma(w0, xr5, acc5)
			acc6 = fma(w0, xr6, acc6)
			acc7 = fma(w0, xr7, acc7)
			t2   = t2 + 4
			// Pair 3: odd K
			loff = t2
			xr0  = load_shared32 [loff]
			loff = loff + s132
			xr1  = load_shared32 [loff]
			loff = loff + s132
			xr2  = load_shared32 [loff]
			loff = loff + s132
			xr3  = load_shared32 [loff]
			loff = loff + s132
			xr4  = load_shared32 [loff]
			loff = loff + s132
			xr5  = load_shared32 [loff]
			loff = loff + s132
			xr6  = load_shared32 [loff]
			loff = loff + s132
			xr7  = load_shared32 [loff]
			acc0 = fma(w1, xr0, acc0)
			acc1 = fma(w1, xr1, acc1)
			acc2 = fma(w1, xr2, acc2)
			acc3 = fma(w1, xr3, acc3)
			acc4 = fma(w1, xr4, acc4)
			acc5 = fma(w1, xr5, acc5)
			acc6 = fma(w1, xr6, acc6)
			acc7 = fma(w1, xr7, acc7)
			t2   = t2 + 4

			k_idx = k_idx + 1
		end

		barrier
		b = b + 1
	end

	// Epilogue: optional bias, optional gelu_pytorch_tanh, optional residual add
	if u32 col < n_lim then
		flg = u_flags
		z0  = 0

		// Optional +bias[col]
		t1 = flg & 1
		if u32 t1 ~= z0 then
			loff   = col << 2
			t2     = u_bias_off
			loff   = loff + t2
			bias_v = load32 w_buf[loff]
			acc0   = fadd(acc0, bias_v)
			acc1   = fadd(acc1, bias_v)
			acc2   = fadd(acc2, bias_v)
			acc3   = fadd(acc3, bias_v)
			acc4   = fadd(acc4, bias_v)
			acc5   = fadd(acc5, bias_v)
			acc6   = fadd(acc6, bias_v)
			acc7   = fadd(acc7, bias_v)
		end

		// Optional gelu_pytorch_tanh: 0.5*x*(1 + tanh(z)) == x / (1 + exp(-2z))
		t1 = flg & 4
		if u32 t1 ~= z0 then
			gtmp = fmul(acc0, acc0)
			gtmp = fmul(gtmp, acc0)
			gtmp = fma(gtmp, 0.044715, acc0)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc0 = fmul(acc0, gtmp)

			gtmp = fmul(acc1, acc1)
			gtmp = fmul(gtmp, acc1)
			gtmp = fma(gtmp, 0.044715, acc1)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc1 = fmul(acc1, gtmp)

			gtmp = fmul(acc2, acc2)
			gtmp = fmul(gtmp, acc2)
			gtmp = fma(gtmp, 0.044715, acc2)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc2 = fmul(acc2, gtmp)

			gtmp = fmul(acc3, acc3)
			gtmp = fmul(gtmp, acc3)
			gtmp = fma(gtmp, 0.044715, acc3)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc3 = fmul(acc3, gtmp)

			gtmp = fmul(acc4, acc4)
			gtmp = fmul(gtmp, acc4)
			gtmp = fma(gtmp, 0.044715, acc4)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc4 = fmul(acc4, gtmp)

			gtmp = fmul(acc5, acc5)
			gtmp = fmul(gtmp, acc5)
			gtmp = fma(gtmp, 0.044715, acc5)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc5 = fmul(acc5, gtmp)

			gtmp = fmul(acc6, acc6)
			gtmp = fmul(gtmp, acc6)
			gtmp = fma(gtmp, 0.044715, acc6)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc6 = fmul(acc6, gtmp)

			gtmp = fmul(acc7, acc7)
			gtmp = fmul(gtmp, acc7)
			gtmp = fma(gtmp, 0.044715, acc7)
			gtmp = fmul(gtmp, -2.3022067)
			gtmp = fmax(gtmp, -40.0)
			gtmp = fmin(gtmp, 40.0)
			gtmp = fexp2(gtmp)
			gtmp = fadd(gtmp, 1.0)
			gtmp = frcp(gtmp)
			acc7 = fmul(acc7, gtmp)
		end

		t1 = flg & 2
		t2 = m_base + m_own

		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr0  = load32 y_buf[loff]
				acc0 = fadd(acc0, xr0)
			end
			store32 y_buf[loff], acc0
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr1  = load32 y_buf[loff]
				acc1 = fadd(acc1, xr1)
			end
			store32 y_buf[loff], acc1
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr2  = load32 y_buf[loff]
				acc2 = fadd(acc2, xr2)
			end
			store32 y_buf[loff], acc2
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr3  = load32 y_buf[loff]
				acc3 = fadd(acc3, xr3)
			end
			store32 y_buf[loff], acc3
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr4  = load32 y_buf[loff]
				acc4 = fadd(acc4, xr4)
			end
			store32 y_buf[loff], acc4
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr5  = load32 y_buf[loff]
				acc5 = fadd(acc5, xr5)
			end
			store32 y_buf[loff], acc5
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr6  = load32 y_buf[loff]
				acc6 = fadd(acc6, xr6)
			end
			store32 y_buf[loff], acc6
		end
		t2 = t2 + 1
		if u32 t2 < m_lim then
			loff = t2 * n_lim
			loff = loff + col
			loff = loff << 2
			if u32 t1 ~= z0 then
				xr7  = load32 y_buf[loff]
				acc7 = fadd(acc7, xr7)
			end
			store32 y_buf[loff], acc7
		end
	end
	end_shader
end
