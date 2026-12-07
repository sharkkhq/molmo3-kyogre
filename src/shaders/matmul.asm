// src/shaders/matmul.asm — Bare-Metal AMD RDNA 2 Quantized & FP16 Matmul Shaders
// Zero bytes emitted on import; explicitly emit each shader via `emit <name> as amd_rdna2`.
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
//
// Occupancy discipline (hiding rdna.asm per-load s_waitcnt vmcnt(0)/lgkmcnt(0)):
//   All shaders keep max_vreg <= 47 (FULLREGS <= 56) and shared <= 4608 B -> 18-20 waves/SIMD32.

// ============================================================================
// 1. gemv_q4_w32: Y[N] = W_q4[N, K] * X[K] (+ Y[N] if u_flags & 1)
//    local=(32, 4, 1), shared=512 B, grid=(N/32, 1, 1)
//    max_vreg = 28 -> FULLREGS = 40 (20 waves/SIMD32)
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
    let pak     @ v9
    let scale   @ v10
    let wmin    @ v11
    let bsum    @ v12
    let xsum    @ v13
    let q       @ v14
    let qf      @ v15
    let s128    @ v16
    let s512    @ v17
    let s2048   @ v18
    let x0      @ v19
    let x1      @ v20
    let x2      @ v21
    let x3      @ v22
    let x4      @ v23
    let x5      @ v24
    let x6      @ v25
    let x7      @ v26
    let tmp     @ v27
    let sub_k   @ v28

    tx     = local_id.x
    ty     = local_id.y
    wg     = wg_id.x
    k_blks = u_k_blks

    // Hoist constants > 64 to keep inner loop 4-byte VOP2
    s128   = 128
    s512   = 512
    s2048  = 2048

    // Block index base for this WG + wave: blk0 = wg * k_blks + ty
    tmp    = wg * k_blks
    tmp    = tmp + ty
    // q_off = blk0 * 512 + tx * 4
    q_off  = tmp << 9
    pak    = tx << 2
    q_off  = q_off + pak
    // sm_off = u_sm_off + blk0 * 128 + tx * 4
    sm_off = tmp << 7
    sm_off = sm_off + pak
    tmp    = u_sm_off
    sm_off = sm_off + tmp
    // x_off = ty * 128 (32 floats = 128 bytes per block)
    x_off  = ty << 7

    acc    = 0.0
    b      = ty

    while u32 b < k_blks do
        pak   = load32 w_buf[sm_off]
        scale = f16_lo(pak)
        wmin  = f16_hi(pak)
        bsum  = 0.0
        xsum  = 0.0

        // 4 sub-blocks of 8 weights each (total 32 weights)
        sub_k = 0
        tmp   = 4
        while u32 sub_k < tmp do
            pak = load32 w_buf[q_off]
            q_off = q_off + s128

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

            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x0, bsum)
            xsum = fadd(xsum, x0)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x1, bsum)
            xsum = fadd(xsum, x1)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x2, bsum)
            xsum = fadd(xsum, x2)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x3, bsum)
            xsum = fadd(xsum, x3)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x4, bsum)
            xsum = fadd(xsum, x4)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x5, bsum)
            xsum = fadd(xsum, x5)

            pak  = pak >> 4
            q    = pak & 15
            qf   = u32_to_f32(q)
            bsum = fma(qf, x6, bsum)
            xsum = fadd(xsum, x6)

            q    = pak >> 4
            qf   = u32_to_f32(q)
            bsum = fma(qf, x7, bsum)
            xsum = fadd(xsum, x7)

            sub_k = sub_k + 1
        end

        acc    = fma(bsum, scale, acc)
        acc    = fma(xsum, wmin, acc)

        // Advance by 4 blocks: q_off already advanced +512, needs +1536 more; sm_off +512; x_off already +128, needs +384
        q_off  = q_off + s512
        q_off  = q_off + s512
        q_off  = q_off + s512
        sm_off = sm_off + s512
        x_off  = x_off + s128
        x_off  = x_off + s128
        x_off  = x_off + s128
        b      = b + 4
    end

    // Reduce 4 waves via LDS (barrier outside loop -> 100% uniform)
    tmp = ty << 7
    pak = tx << 2
    tmp = tmp + pak
    store_shared32 [tmp], acc
    barrier

    sub_k = 0
    if u32 ty == sub_k then
        tmp = pak + s128
        x0  = load_shared32 [tmp]
        acc = fadd(acc, x0)
        tmp = tmp + s128
        x1  = load_shared32 [tmp]
        acc = fadd(acc, x1)
        tmp = tmp + s128
        x2  = load_shared32 [tmp]
        acc = fadd(acc, x2)

        // Output byte offset = (wg * 32 + tx) * 4
        tmp = wg << 7
        tmp = tmp + pak

        x3  = u_flags
        x3  = x3 & 1
        if u32 x3 ~= sub_k then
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
//    max_vreg = 25 -> FULLREGS = 40 (20 waves/SIMD32)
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
    let pak      @ v9
    let scale    @ v10
    let bsum     @ v11
    let xsum     @ v12
    let q        @ v13
    let qf       @ v14
    let s128     @ v15
    let s512     @ v16
    let s3072    @ v17
    let m255     @ v18
    let neg128f  @ v19
    let x0       @ v20
    let x1       @ v21
    let x2       @ v22
    let x3       @ v23
    let tmp      @ v24
    let sub_k    @ v25

    tx      = local_id.x
    ty      = local_id.y
    wg      = wg_id.x
    k_blks  = u_k_blks

    s128    = 128
    s512    = 512
    s3072   = 3072
    m255    = 255
    neg128f = -128.0

    tmp     = wg * k_blks
    tmp     = tmp + ty
    // q_off = blk0 * 1024 + tx * 4
    q_off   = tmp << 10
    pak     = tx << 2
    q_off   = q_off + pak
    // s_off = u_s_off + blk0 * 128 + tx * 4
    s_off   = tmp << 7
    s_off   = s_off + pak
    tmp     = u_s_off
    s_off   = s_off + tmp
    // x_off = ty * 128
    x_off   = ty << 7

    acc     = 0.0
    b       = ty

    while u32 b < k_blks do
        scale = load32 w_buf[s_off]
        bsum  = 0.0
        xsum  = 0.0

        // 8 sub-blocks of 4 weights each (total 32 weights)
        sub_k = 0
        tmp   = 8
        while u32 sub_k < tmp do
            pak   = load32 w_buf[q_off]
            q_off = q_off + s128

            x0 = load32 x_buf[x_off]
            x_off = x_off + 4
            x1 = load32 x_buf[x_off]
            x_off = x_off + 4
            x2 = load32 x_buf[x_off]
            x_off = x_off + 4
            x3 = load32 x_buf[x_off]
            x_off = x_off + 4

            q    = pak & m255
            qf   = u32_to_f32(q)
            bsum = fma(qf, x0, bsum)
            xsum = fadd(xsum, x0)

            pak  = pak >> 8
            q    = pak & m255
            qf   = u32_to_f32(q)
            bsum = fma(qf, x1, bsum)
            xsum = fadd(xsum, x1)

            pak  = pak >> 8
            q    = pak & m255
            qf   = u32_to_f32(q)
            bsum = fma(qf, x2, bsum)
            xsum = fadd(xsum, x2)

            q    = pak >> 8
            qf   = u32_to_f32(q)
            bsum = fma(qf, x3, bsum)
            xsum = fadd(xsum, x3)

            sub_k = sub_k + 1
        end

        bsum  = fma(neg128f, xsum, bsum)
        acc   = fma(bsum, scale, acc)

        // Advance by 4 blocks: q_off advanced +1024, needs +3072; s_off +512; x_off advanced +128, needs +384
        q_off = q_off + s3072
        s_off = s_off + s512
        x_off = x_off + s128
        x_off = x_off + s128
        x_off = x_off + s128
        b     = b + 4
    end

    tmp = ty << 7
    pak = tx << 2
    tmp = tmp + pak
    store_shared32 [tmp], acc
    barrier

    sub_k = 0
    if u32 ty == sub_k then
        tmp = pak + s128
        x0  = load_shared32 [tmp]
        acc = fadd(acc, x0)
        tmp = tmp + s128
        x1  = load_shared32 [tmp]
        acc = fadd(acc, x1)
        tmp = tmp + s128
        x2  = load_shared32 [tmp]
        acc = fadd(acc, x2)

        tmp = wg << 7
        tmp = tmp + pak
        x3  = u_flags
        x3  = x3 & 1
        if u32 x3 ~= sub_k then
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
//    grid=((N + 63)/64, (M + 31)/32, 1)
//    max_vreg = 42 -> FULLREGS = 56 (18 waves/SIMD32)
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
    let pak    @ v26
    let scale  @ v27
    let wmin   @ v28
    let q      @ v29
    let qf     @ v30
    let xr     @ v31
    let s128   @ v32
    let s132   @ v33
    let s4224  @ v34
    let loff   @ v35
    let k_idx  @ v36
    let sub_k  @ v37
    let t0     @ v38
    let t1     @ v39
    let t2     @ v40
    let m_lim  @ v41
    let k_str  @ v42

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
    m_lim  = u_m
    k_str  = k_blks << 7                // K * 4 bytes/row of X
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
        // 1. Cooperative load X_sh[32][33]: each thread loads 4 rows (r = ty, ty+8, ty+16, ty+24)
        sub_k = 0
        t2    = 4
        while u32 sub_k < t2 do
            t0   = sub_k << 3
            t0   = t0 + ty              // r = 0..31
            t1   = m_base + t0          // global row
            if u32 t1 < m_lim then
                loff = t1 * k_str
                k_idx = b << 7          // b * 32 * 4
                loff = loff + k_idx
                k_idx = tx << 2
                loff = loff + k_idx
                xr   = load32 x_buf[loff]
            else
                xr   = 0.0
            end
            loff = t0 * s132
            k_idx = tx << 2
            loff = loff + k_idx
            store_shared32 [loff], xr
            sub_k = sub_k + 1
        end
        barrier

        // 2. First wave (ty == 0) computes X_sum[tx] across k = 0..31 (zero bank conflicts!)
        t2 = 0
        if u32 ty == t2 then
            loff  = tx * s132
            scale = 0.0
            k_idx = 0
            t1    = 32
            while u32 k_idx < t1 do
                xr    = load_shared32 [loff]
                scale = fadd(scale, xr)
                loff  = loff + 4
                k_idx = k_idx + 1
            end
            loff = tx << 2
            loff = loff + s4224
            store_shared32 [loff], scale
        end
        barrier

        // 3. Compute 8 rows x 1 col for this 32-K block
        t0 = u_n
        if u32 col < t0 then
            pak   = load32 w_buf[sm_off]
            scale = f16_lo(pak)
            wmin  = f16_hi(pak)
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
            t0 = u_n
            if u32 col < t0 then
                pak = load32 w_buf[q_off]
            else
                pak = 0
            end
            q_off = q_off + s128

            // Inner 8-nibble loop: unpack 1 weight, FMA across 8 token rows!
            k_idx = 0
            t0    = 8
            while u32 k_idx < t0 do
                q    = pak & 15
                qf   = u32_to_f32(q)
                pak  = pak >> 4

                loff  = t2
                xr    = load_shared32 [loff]
                bsum0 = fma(qf, xr, bsum0)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum1 = fma(qf, xr, bsum1)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum2 = fma(qf, xr, bsum2)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum3 = fma(qf, xr, bsum3)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum4 = fma(qf, xr, bsum4)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum5 = fma(qf, xr, bsum5)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum6 = fma(qf, xr, bsum6)
                loff  = loff + s132
                xr    = load_shared32 [loff]
                bsum7 = fma(qf, xr, bsum7)

                t2    = t2 + 4
                k_idx = k_idx + 1
            end

            sub_k = sub_k + 1
        end

        // Fold scale & min once per 32-weight block
        loff = m_own << 2
        loff = loff + s4224
        xr   = load_shared32 [loff]
        acc0 = fma(bsum0, scale, acc0)
        acc0 = fma(xr, wmin, acc0)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc1 = fma(bsum1, scale, acc1)
        acc1 = fma(xr, wmin, acc1)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc2 = fma(bsum2, scale, acc2)
        acc2 = fma(xr, wmin, acc2)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc3 = fma(bsum3, scale, acc3)
        acc3 = fma(xr, wmin, acc3)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc4 = fma(bsum4, scale, acc4)
        acc4 = fma(xr, wmin, acc4)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc5 = fma(bsum5, scale, acc5)
        acc5 = fma(xr, wmin, acc5)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc6 = fma(bsum6, scale, acc6)
        acc6 = fma(xr, wmin, acc6)
        loff = loff + 4
        xr   = load_shared32 [loff]
        acc7 = fma(bsum7, scale, acc7)
        acc7 = fma(xr, wmin, acc7)

        barrier
        b = b + 1
    end

    // Store 8 output rows for col
    t0 = u_n
    if u32 col < t0 then
        t1    = u_flags
        t1    = t1 & 1
        k_idx = 0                       // zero constant for flag check
        t2    = m_base + m_own          // row 0

        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc0 = fadd(acc0, xr)
            end
            store32 y_buf[loff], acc0
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc1 = fadd(acc1, xr)
            end
            store32 y_buf[loff], acc1
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc2 = fadd(acc2, xr)
            end
            store32 y_buf[loff], acc2
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc3 = fadd(acc3, xr)
            end
            store32 y_buf[loff], acc3
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc4 = fadd(acc4, xr)
            end
            store32 y_buf[loff], acc4
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc5 = fadd(acc5, xr)
            end
            store32 y_buf[loff], acc5
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc6 = fadd(acc6, xr)
            end
            store32 y_buf[loff], acc6
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= k_idx then
                xr   = load32 y_buf[loff]
                acc7 = fadd(acc7, xr)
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
//    grid=((N + 63)/64, (M + 31)/32, 1)
//    max_vreg = 35 -> FULLREGS = 48 (20 waves/SIMD32)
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
    let pak    @ v17
    let w0     @ v18
    let w1     @ v19
    let xr     @ v20
    let s128   @ v21
    let s132   @ v22
    let loff   @ v23
    let k_idx  @ v24
    let sub_k  @ v25
    let t0     @ v26
    let t1     @ v27
    let t2     @ v28
    let m_lim  @ v29
    let k_str  @ v30
    let bias_v @ v31
    let flg    @ v32
    let z0     @ v33
    let gtmp   @ v34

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
    k_str  = k_blks << 7                // K * 4 bytes/row of X
    s128   = 128
    s132   = 132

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
        // 1. Cooperative load X_sh[32][33]
        sub_k = 0
        t2    = 4
        while u32 sub_k < t2 do
            t0 = sub_k << 3
            t0 = t0 + ty
            t1 = m_base + t0
            if u32 t1 < m_lim then
                loff  = t1 * k_str
                k_idx = b << 7
                loff  = loff + k_idx
                k_idx = tx << 2
                loff  = loff + k_idx
                xr    = load32 x_buf[loff]
            else
                xr    = 0.0
            end
            loff  = t0 * s132
            k_idx = tx << 2
            loff  = loff + k_idx
            store_shared32 [loff], xr
            sub_k = sub_k + 1
        end
        barrier

        // 2. 16 pairs of FP16 weights = 32 K elements
        t2    = m_own * s132
        k_idx = 0
        t1    = 16
        while u32 k_idx < t1 do
            t0 = u_n
            if u32 col < t0 then
                pak = load32 w_buf[w_off]
                w0  = f16_lo(pak)
                w1  = f16_hi(pak)
            else
                w0  = 0.0
                w1  = 0.0
            end
            w_off = w_off + s128

            // Even K (w0) across 8 rows
            loff = t2
            xr   = load_shared32 [loff]
            acc0 = fma(w0, xr, acc0)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc1 = fma(w0, xr, acc1)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc2 = fma(w0, xr, acc2)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc3 = fma(w0, xr, acc3)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc4 = fma(w0, xr, acc4)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc5 = fma(w0, xr, acc5)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc6 = fma(w0, xr, acc6)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc7 = fma(w0, xr, acc7)

            t2   = t2 + 4

            // Odd K (w1) across 8 rows
            loff = t2
            xr   = load_shared32 [loff]
            acc0 = fma(w1, xr, acc0)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc1 = fma(w1, xr, acc1)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc2 = fma(w1, xr, acc2)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc3 = fma(w1, xr, acc3)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc4 = fma(w1, xr, acc4)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc5 = fma(w1, xr, acc5)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc6 = fma(w1, xr, acc6)
            loff = loff + s132
            xr   = load_shared32 [loff]
            acc7 = fma(w1, xr, acc7)

            t2    = t2 + 4
            k_idx = k_idx + 1
        end

        barrier
        b = b + 1
    end

    // Epilogue: optional bias, optional gelu_pytorch_tanh, optional residual add
    t0 = u_n
    if u32 col < t0 then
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

        // Store 8 rows (applying optional gelu_tanh & residual per row via a tiny 8-iter loop using LDS!)
        // Re-use LDS[0..255] per-thread? No, store directly in a clean unrolled epilogue without LDS!
        // First apply gelu_pytorch_tanh if (flg & 4):
        //   gelu(x) = x * (1 / (1 + exp2(-2 * sqrt(2/pi) * log2(e) * (x + 0.044715 * x^3))))
        //   Wait: 0.5 * x * (1 + tanh(z)) = x * sigmoid(2z) = x / (1 + exp(-2z))!
        //   Identity: 0.5 * (1 + tanh(z)) == 1 / (1 + exp(-2z)) EXACTLY!
        //   2 * sqrt(2/pi) * log2(e) = 2 * 0.7978845608 * 1.4426950409 = 2.3022066942
        t1 = flg & 4
        if u32 t1 ~= z0 then
            // Row 0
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
            // Row 1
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
            // Row 2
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
            // Row 3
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
            // Row 4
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
            // Row 5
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
            // Row 6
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
            // Row 7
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
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc0 = fadd(acc0, xr)
            end
            store32 y_buf[loff], acc0
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc1 = fadd(acc1, xr)
            end
            store32 y_buf[loff], acc1
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc2 = fadd(acc2, xr)
            end
            store32 y_buf[loff], acc2
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc3 = fadd(acc3, xr)
            end
            store32 y_buf[loff], acc3
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc4 = fadd(acc4, xr)
            end
            store32 y_buf[loff], acc4
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc5 = fadd(acc5, xr)
            end
            store32 y_buf[loff], acc5
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc6 = fadd(acc6, xr)
            end
            store32 y_buf[loff], acc6
        end
        t2 = t2 + 1
        if u32 t2 < m_lim then
            loff = t2 * t0
            loff = loff + col
            loff = loff << 2
            if u32 t1 ~= z0 then
                xr   = load32 y_buf[loff]
                acc7 = fadd(acc7, xr)
            end
            store32 y_buf[loff], acc7
        end
    end
    end_shader
end
