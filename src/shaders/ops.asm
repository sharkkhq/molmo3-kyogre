// src/shaders/ops.asm — Bare-Metal AMD RDNA 2 Norm, Activation, RoPE & Utility Shaders
// Zero bytes emitted on import; explicitly emit each shader via `emit <name> as amd_rdna2`.

// ============================================================================
// 1. norm_f32: RMSNorm (u_mode=0) or LayerNorm with bias (u_mode=1)
//    x_buf[M, D], w_buf[D] (+ bias[D] at D*4 if LayerNorm), out_buf[M, D]
//    local=(256, 1, 1), shared=2048 B, grid=(M, 1, 1)
//    Unrolled 256-thread LDS reduction tree; batched x/w/b loads in normalize pass.
//    max_vreg = 18 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute norm_f32, local=(256, 1, 1), shared=2048
    buffer x_buf   @ 0
    buffer w_buf   @ 1
    buffer out_buf @ 2
    uniform u_d        @ 0
    uniform u_eps_bits @ 1
    uniform u_mode     @ 2      // 0 = RMSNorm, 1 = LayerNorm (with bias @ D*4)
    uniform u_inv_d    @ 3      // f32 bits of (1.0 / D)

    let tid     @ v0
    let row     @ v1
    let d       @ v2
    let row_off @ v3
    let i       @ v4
    let off     @ v5
    let x       @ v6
    let acc     @ v7
    let mean    @ v8
    let inv_std @ v9
    let w       @ v10
    let b       @ v11
    let s256    @ v12
    let lim     @ v13
    let zero    @ v14
    let mode    @ v15
    let t0      @ v16
    let t1      @ v17
    let t2      @ v18

    tid     = local_id.x
    row     = wg_id.x
    d       = u_d
    mode    = u_mode
    s256    = 256
    zero    = 0

    // row_off = row * d * 4
    row_off = row * d
    row_off = row_off << 2
    off     = tid << 2
    mean    = 0.0

    // If LayerNorm (mode != 0), pass 1: compute mean = sum(x) / D
    if u32 mode ~= zero then
        acc = 0.0
        i   = tid
        while u32 i < d do
            t0  = i << 2
            t0  = t0 + row_off
            x   = load32 x_buf[t0]
            acc = fadd(acc, x)
            i   = i + s256
        end
        store_shared32 [off], acc
        barrier

        lim = 128
        if u32 tid < lim then
            t0  = off + 512
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 64
        if u32 tid < lim then
            t0  = off + 256
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 32
        if u32 tid < lim then
            t0  = off + 128
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 16
        if u32 tid < lim then
            t0  = off + 64
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 8
        if u32 tid < lim then
            t0  = off + 32
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 4
        if u32 tid < lim then
            t0  = off + 16
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 2
        if u32 tid < lim then
            t0  = off + 8
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        lim = 1
        if u32 tid < lim then
            t0  = off + 4
            t1  = load_shared32 [t0]
            acc = fadd(acc, t1)
            store_shared32 [off], acc
        end
        barrier
        mean = load_shared32 [zero]
        t0   = u_inv_d
        mean = fmul(mean, t0)
    end

    // Pass 2 (or Pass 1 for RMSNorm): sum((x - mean)^2)
    acc = 0.0
    i   = tid
    while u32 i < d do
        t0  = i << 2
        t0  = t0 + row_off
        x   = load32 x_buf[t0]
        x   = fsub(x, mean)
        acc = fma(x, x, acc)
        i   = i + s256
    end
    store_shared32 [off], acc
    barrier

    lim = 128
    if u32 tid < lim then
        t0  = off + 512
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 64
    if u32 tid < lim then
        t0  = off + 256
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 32
    if u32 tid < lim then
        t0  = off + 128
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 16
    if u32 tid < lim then
        t0  = off + 64
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 8
    if u32 tid < lim then
        t0  = off + 32
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 4
    if u32 tid < lim then
        t0  = off + 16
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 2
    if u32 tid < lim then
        t0  = off + 8
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier
    lim = 1
    if u32 tid < lim then
        t0  = off + 4
        t1  = load_shared32 [t0]
        acc = fadd(acc, t1)
        store_shared32 [off], acc
    end
    barrier

    t0      = load_shared32 [zero]
    t1      = u_inv_d
    t0      = fmul(t0, t1)
    t1      = u_eps_bits
    t0      = fadd(t0, t1)
    inv_std = frsq(t0)

    // Normalize + scale (+ optional bias), split on uniform mode; loads batched in flight
    if u32 mode ~= zero then
        t2 = d << 2                     // byte offset to bias in w_buf
        i  = tid
        while u32 i < d do
            off = i << 2
            t0  = off + row_off
            x   = load32 x_buf[t0]
            w   = load32 w_buf[off]
            t1  = off + t2
            b   = load32 w_buf[t1]
            x   = fsub(x, mean)
            x   = fmul(x, inv_std)
            x   = fmul(x, w)
            x   = fadd(x, b)
            store32 out_buf[t0], x
            i = i + s256
        end
    else
        i = tid
        while u32 i < d do
            off = i << 2
            t0  = off + row_off
            x   = load32 x_buf[t0]
            w   = load32 w_buf[off]
            x   = fsub(x, mean)
            x   = fmul(x, inv_std)
            x   = fmul(x, w)
            store32 out_buf[t0], x
            i = i + s256
        end
    end
    end_shader
end

// ============================================================================
// 2. swiglu_f32: Fused SwiGLU for Qwen3-8B (u_mode=0) & Connector (u_mode=1)
//    u_mode=0: in_a is [M, 2*inter] split as [h, gate] -> out = silu(gate) * h
//    u_mode=1: in_a is w1 [M, inter] (gate), in_b is w3 [M, inter] (h) -> out = silu(in_a) * in_b
//    local=(256, 1, 1), grid=((M * inter + 255)/256, 1, 1)
//    max_vreg = 15 -> FULLREGS = 24 (20 waves/SIMD32)
// ============================================================================
shader compute swiglu_f32, local=(256, 1, 1)
    buffer in_a    @ 0
    buffer in_b    @ 1
    buffer out_buf @ 2
    uniform u_m     @ 0
    uniform u_inter @ 1
    uniform u_mode  @ 2

    let gid   @ v0
    let m     @ v1
    let inter @ v2
    let total @ v3
    let mode  @ v4
    let zero  @ v5
    let row   @ v6
    let col   @ v7
    let h     @ v8
    let gate  @ v9
    let s     @ v10
    let off0  @ v11
    let off1  @ v12
    let inv_i @ v13

    gid   = global_id.x
    m     = u_m
    inter = u_inter
    total = m * inter
    zero  = 0

    if u32 gid < total then
        mode = u_mode
        if u32 mode == zero then
            // Compute row = gid / inter, col = gid % inter using float reciprocal + correction
            // (exact for total <= 16M since inter is a multiple of 64)
            s     = u32_to_f32(gid)
            inv_i = u32_to_f32(inter)
            inv_i = frcp(inv_i)
            s     = fmul(s, inv_i)
            row   = f32_to_u32(s)
            // Correct potential +/-1 rounding
            off0  = row * inter
            if u32 off0 > gid then
                row  = row - 1
                off0 = row * inter
            end
            col   = gid - off0
            if u32 col >= inter then
                row = row + 1
                col = col - inter
            end

            // in_a[row, 0..inter-1] = h, in_a[row, inter..2*inter-1] = gate
            off0 = row * inter
            off0 = off0 << 1
            off0 = off0 + col
            off1 = off0 + inter
            off0 = off0 << 2
            off1 = off1 << 2
            h    = load32 in_a[off0]
            gate = load32 in_a[off1]
        else
            off0 = gid << 2
            gate = load32 in_a[off0]
            h    = load32 in_b[off0]
        end

        // silu(gate) = gate / (1 + exp2(clamp(-gate * log2(e), -40, 40)))
        s    = fmul(gate, -1.44269504)
        s    = fmax(s, -40.0)
        s    = fmin(s, 40.0)
        s    = fexp2(s)
        s    = fadd(s, 1.0)
        s    = frcp(s)
        s    = fmul(gate, s)
        s    = fmul(s, h)

        off0 = gid << 2
        store32 out_buf[off0], s
    end
    end_shader
end

// ============================================================================
// 3. qk_rms_rope_kv: Fused Qwen3 per-head q_norm/k_norm + split-half RoPE + FP16 KV write
//    buf0 = qkv_buf [M, (n_q + 2*n_kv) * head_dim] (Q updated in-place!)
//    buf1 = param_buf: q_norm[hd] @ 0, k_norm[hd] @ hd*4, rope_cs[max_pos, hd/2, 2] @ u_rope_off
//    buf2 = kv_buf: K_f16[max_ctx, n_kv, hd/2] @ 0, V_f16 @ u_v_off
//    local=(32, 1, 1), shared=512 B, grid=(n_q + 2*n_kv, M, 1)
//    Supports any even head_dim <= 128 (e.g. 128 for Molmo3-8B, 32 for Tiny-Molmo3).
//    Wave32 single-wave: 2 split-half pairs per lane (pair A j=tx, pair B j=tx+32).
//    max_vreg = 36 -> FULLREGS = 48 (20 waves/SIMD32)
// ============================================================================
shader compute qk_rms_rope_kv, local=(32, 1, 1), shared=512
    buffer qkv_buf   @ 0
    buffer param_buf @ 1
    buffer kv_buf    @ 2
    uniform u_nq       @ 0
    uniform u_nkv      @ 1
    uniform u_hd       @ 2
    uniform u_pos0     @ 3
    uniform u_rope_off @ 4
    uniform u_v_off    @ 5
    uniform u_eps_bits @ 6

    let tx       @ v0
    let head     @ v1
    let row      @ v2
    let hd       @ v3
    let half_d   @ v4
    let qkv_base @ v5
    let pos      @ v6
    let x0a      @ v7
    let x1a      @ v8
    let x0b      @ v9
    let x1b      @ v10
    let r0a      @ v11
    let r1a      @ v12
    let r0b      @ v13
    let r1b      @ v14
    let sum_sq   @ v15
    let inv_rms  @ v16
    let zero     @ v17
    let tx32     @ v18
    let off0a    @ v19
    let off1a    @ v20
    let off0b    @ v21
    let off1b    @ v22
    let lim      @ v23
    let wbase    @ v24
    let nq       @ v25
    let nkv      @ v26
    let nq_nkv   @ v27
    let t0       @ v28
    let t1       @ v29
    let t2       @ v30
    let t3       @ v31
    let w0       @ v32
    let w1       @ v33
    let cosv     @ v34
    let sinv     @ v35
    let tmp      @ v36

    tx     = local_id.x
    head   = wg_id.x
    row    = wg_id.y
    tx32   = tx + 32
    nq     = u_nq
    nkv    = u_nkv
    hd     = u_hd
    half_d = hd >> 1
    zero   = 0
    nq_nkv = nq + nkv

    // qkv_base = (row * (nq + 2*nkv) + head) * hd * 4
    t0       = nkv << 1
    t0       = t0 + nq
    t0       = row * t0
    t0       = t0 + head
    qkv_base = t0 * hd
    qkv_base = qkv_base << 2

    t0  = u_pos0
    pos = t0 + row

    if u32 head < nq_nkv then
        // Q head (head < nq) or K head (nq <= head < nq + nkv)
        // Load split-half pairs (j, j + half_d) for j=tx and j=tx+32
        t0 = half_d << 2
        if u32 tx < half_d then
            t1    = tx << 2
            off0a = qkv_base + t1
            off1a = off0a + t0
            x0a   = load32 qkv_buf[off0a]
            x1a   = load32 qkv_buf[off1a]
        else
            off0a = qkv_base
            off1a = qkv_base
            x0a   = 0.0
            x1a   = 0.0
        end
        if u32 tx32 < half_d then
            t1    = tx32 << 2
            off0b = qkv_base + t1
            off1b = off0b + t0
            x0b   = load32 qkv_buf[off0b]
            x1b   = load32 qkv_buf[off1b]
        else
            off0b = qkv_base
            off1b = qkv_base
            x0b   = 0.0
            x1b   = 0.0
        end

        sum_sq = fmul(x0a, x0a)
        sum_sq = fma(x1a, x1a, sum_sq)
        sum_sq = fma(x0b, x0b, sum_sq)
        sum_sq = fma(x1b, x1b, sum_sq)

        // 32-thread unrolled LDS reduction for sum_sq (single-wave barriers!)
        t0 = tx << 2
        store_shared32 [t0], sum_sq
        barrier

        lim = 16
        if u32 tx < lim then
            t1 = tx + lim
            t1 = t1 << 2
            r0a = load_shared32 [t1]
            sum_sq = fadd(sum_sq, r0a)
            store_shared32 [t0], sum_sq
        end
        barrier
        lim = 8
        if u32 tx < lim then
            t1 = tx + lim
            t1 = t1 << 2
            r0a = load_shared32 [t1]
            sum_sq = fadd(sum_sq, r0a)
            store_shared32 [t0], sum_sq
        end
        barrier
        lim = 4
        if u32 tx < lim then
            t1 = tx + lim
            t1 = t1 << 2
            r0a = load_shared32 [t1]
            sum_sq = fadd(sum_sq, r0a)
            store_shared32 [t0], sum_sq
        end
        barrier
        lim = 2
        if u32 tx < lim then
            t1 = tx + lim
            t1 = t1 << 2
            r0a = load_shared32 [t1]
            sum_sq = fadd(sum_sq, r0a)
            store_shared32 [t0], sum_sq
        end
        barrier
        lim = 1
        if u32 tx < lim then
            t1 = tx + lim
            t1 = t1 << 2
            r0a = load_shared32 [t1]
            sum_sq = fadd(sum_sq, r0a)
            store_shared32 [t0], sum_sq
        end
        barrier

        r0a = load_shared32 [zero]
        t0  = u32_to_f32(hd)
        t0  = frcp(t0)
        r0a = fmul(r0a, t0)
        t0  = u_eps_bits
        r0a = fadd(r0a, t0)
        inv_rms = frsq(r0a)

        // Weight base: 0 for Q, hd*4 for K
        if u32 head < nq then
            wbase = zero
        else
            wbase = hd << 2
        end

        // Pair A: j = tx
        if u32 tx < half_d then
            t0 = tx << 2
            t1 = t0 + wbase
            w0 = load32 param_buf[t1]
            t2 = half_d << 2
            t1 = t1 + t2
            w1 = load32 param_buf[t1]
            t1 = pos * half_d
            t1 = t1 + tx
            t1 = t1 << 3
            t2 = u_rope_off
            t1 = t1 + t2
            cosv = load32 param_buf[t1]
            t1 = t1 + 4
            sinv = load32 param_buf[t1]

            x0a = fmul(x0a, inv_rms)
            x0a = fmul(x0a, w0)
            x1a = fmul(x1a, inv_rms)
            x1a = fmul(x1a, w1)
            r0a = fmul(x0a, cosv)
            r0a = fnma(x1a, sinv, r0a)
            r1a = fmul(x1a, cosv)
            r1a = fma(x0a, sinv, r1a)
        end

        // Pair B: j = tx + 32
        if u32 tx32 < half_d then
            t0 = tx32 << 2
            t1 = t0 + wbase
            w0 = load32 param_buf[t1]
            t2 = half_d << 2
            t1 = t1 + t2
            w1 = load32 param_buf[t1]
            t1 = pos * half_d
            t1 = t1 + tx32
            t1 = t1 << 3
            t2 = u_rope_off
            t1 = t1 + t2
            cosv = load32 param_buf[t1]
            t1 = t1 + 4
            sinv = load32 param_buf[t1]

            x0b = fmul(x0b, inv_rms)
            x0b = fmul(x0b, w0)
            x1b = fmul(x1b, inv_rms)
            x1b = fmul(x1b, w1)
            r0b = fmul(x0b, cosv)
            r0b = fnma(x1b, sinv, r0b)
            r1b = fmul(x1b, cosv)
            r1b = fma(x0b, sinv, r1b)
        end

        if u32 head < nq then
            // Store rotated Q in-place into qkv_buf
            if u32 tx < half_d then
                store32 qkv_buf[off0a], r0a
                store32 qkv_buf[off1a], r1a
            end
            if u32 tx32 < half_d then
                store32 qkv_buf[off0b], r0b
                store32 qkv_buf[off1b], r1b
            end
        else
            // K head: scatter into LDS[0..hd-1] then pack adjacent pairs to FP16
            if u32 tx < half_d then
                t0 = tx << 2
                store_shared32 [t0], r0a
                t1 = tx + half_d
                t1 = t1 << 2
                store_shared32 [t1], r1a
            end
            if u32 tx32 < half_d then
                t0 = tx32 << 2
                store_shared32 [t0], r0b
                t1 = tx32 + half_d
                t1 = t1 << 2
                store_shared32 [t1], r1b
            end
            barrier
            if u32 tx < half_d then
                t0  = tx << 3
                x0a = load_shared32 [t0]
                t1  = t0 + 4
                x1a = load_shared32 [t1]
                tmp = pack_f16(x0a, x1a)
                t0  = head - nq
                t1  = pos * nkv
                t1  = t1 + t0
                t1  = t1 * half_d
                t1  = t1 + tx
                t1  = t1 << 2
                store32 kv_buf[t1], tmp
            end
            if u32 tx32 < half_d then
                t0  = tx32 << 3
                x0b = load_shared32 [t0]
                t1  = t0 + 4
                x1b = load_shared32 [t1]
                tmp = pack_f16(x0b, x1b)
                t0  = head - nq
                t1  = pos * nkv
                t1  = t1 + t0
                t1  = t1 * half_d
                t1  = t1 + tx32
                t1  = t1 << 2
                store32 kv_buf[t1], tmp
            end
        end
    else
        // V head (head >= nq + nkv): pack adjacent pairs (2*k, 2*k+1) into V_cache FP16
        if u32 tx < half_d then
            t0   = tx << 3
            t0   = t0 + qkv_base
            x0a  = load32 qkv_buf[t0]
            t1   = t0 + 4
            x1a  = load32 qkv_buf[t1]
            tmp  = pack_f16(x0a, x1a)
            t0   = head - nq_nkv
            t1   = pos * nkv
            t1   = t1 + t0
            t1   = t1 * half_d
            t1   = t1 + tx
            t1   = t1 << 2
            t0   = u_v_off
            t1   = t1 + t0
            store32 kv_buf[t1], tmp
        end
        if u32 tx32 < half_d then
            t0   = tx32 << 3
            t0   = t0 + qkv_base
            x0b  = load32 qkv_buf[t0]
            t1   = t0 + 4
            x1b  = load32 qkv_buf[t1]
            tmp  = pack_f16(x0b, x1b)
            t0   = head - nq_nkv
            t1   = pos * nkv
            t1   = t1 + t0
            t1   = t1 * half_d
            t1   = t1 + tx32
            t1   = t1 << 2
            t0   = u_v_off
            t1   = t1 + t0
            store32 kv_buf[t1], tmp
        end
    end
    end_shader
end

// ============================================================================
// 4. add_vec_f32: dst[i] = a[i] + b[i % u_b_mod] (or b[i] if u_b_mod == 0)
//    local=(256, 1, 1), grid=((u_total + 255)/256, 1, 1)
//    max_vreg = 10 -> FULLREGS = 24 (20 waves/SIMD32)
// ============================================================================
shader compute add_vec_f32, local=(256, 1, 1)
    buffer a_buf   @ 0
    buffer b_buf   @ 1
    buffer dst_buf @ 2
    uniform u_total @ 0
    uniform u_b_mod @ 1

    let gid   @ v0
    let total @ v1
    let bmod  @ v2
    let zero  @ v3
    let off_a @ v4
    let off_b @ v5
    let va    @ v6
    let vb    @ v7
    let q     @ v8
    let inv_m @ v9

    gid   = global_id.x
    total = u_total
    zero  = 0

    if u32 gid < total then
        off_a = gid << 2
        bmod  = u_b_mod
        if u32 bmod == zero then
            off_b = off_a
        else
            va    = u32_to_f32(gid)
            inv_m = u32_to_f32(bmod)
            inv_m = frcp(inv_m)
            va    = fmul(va, inv_m)
            q     = f32_to_u32(va)
            off_b = q * bmod
            if u32 off_b > gid then
                q     = q - 1
                off_b = q * bmod
            end
            off_b = gid - off_b
            if u32 off_b >= bmod then
                off_b = off_b - bmod
            end
            off_b = off_b << 2
        end
        va = load32 a_buf[off_a]
        vb = load32 b_buf[off_b]
        va = fadd(va, vb)
        store32 dst_buf[off_a], va
    end
    end_shader
end

// ============================================================================
// 5. argmax_part_f32: Reduces logits[N] into 256 (val, idx) pairs in out_buf
//    Optionally masks token IDs in [u_mask_lo, u_mask_hi] (set mask_lo > mask_hi to disable).
//    If u_mask_bits != 0, masks idx in [mlo..mhi] iff (u_mask_bits >> (idx - mlo)) & 1 != 0.
//    local=(256, 1, 1), shared=2048 B, grid=(256, 1, 1)
//    Unrolled 256-thread reduction tree; batched (val, idx) LDS loads.
//    max_vreg = 19 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute argmax_part_f32, local=(256, 1, 1), shared=2048
    buffer in_buf  @ 0
    buffer out_buf @ 1
    uniform u_n         @ 0
    uniform u_mask_lo   @ 1
    uniform u_mask_hi   @ 2
    uniform u_mask_bits @ 3

    let tid     @ v0
    let wg      @ v1
    let idx     @ v2
    let n       @ v3
    let step    @ v4
    let best_v  @ v5
    let best_i  @ v6
    let val     @ v7
    let off     @ v8
    let mlo     @ v9
    let mhi     @ v10
    let lim     @ v11
    let zero    @ v12
    let mbits   @ v13
    let o_v     @ v14
    let o_i     @ v15
    let t0      @ v16
    let t1      @ v17
    let m_en    @ v18
    let span    @ v19

    tid    = local_id.x
    wg     = wg_id.x
    n      = u_n
    mlo    = u_mask_lo
    mhi    = u_mask_hi
    mbits  = u_mask_bits
    step   = 65536                      // 256 WGs * 256 threads
    zero   = 0

    // Mask active only when mlo <= mhi; span = mhi - mlo for single unsigned range test
    if u32 mlo <= mhi then
        m_en = 1
        span = mhi - mlo
    else
        m_en = 0
        span = 0
    end

    best_v = -1.0e30
    best_i = 0

    idx = global_id.x
    while u32 idx < n do
        off = idx << 2
        val = load32 in_buf[off]
        if u32 m_en ~= zero then
            o_v = idx - mlo
            if u32 o_v <= span then
                if u32 mbits == zero then
                    val = -1.0e30
                else
                    o_i = mbits
                    while u32 o_v > zero do
                        o_i = o_i >> 1
                        o_v = o_v - 1
                    end
                    o_i = o_i & 1
                    if u32 o_i ~= zero then
                        val = -1.0e30
                    end
                end
            end
        end
        if f32 val > best_v then
            best_v = val
            best_i = idx
        end
        idx = idx + step
    end

    off = tid << 2
    store_shared32 [off], best_v
    t0  = off + 1024
    store_shared32 [t0], best_i
    barrier

    lim = 128
    if u32 tid < lim then
        t0  = off + 512
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 64
    if u32 tid < lim then
        t0  = off + 256
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 32
    if u32 tid < lim then
        t0  = off + 128
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 16
    if u32 tid < lim then
        t0  = off + 64
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 8
    if u32 tid < lim then
        t0  = off + 32
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 4
    if u32 tid < lim then
        t0  = off + 16
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 2
    if u32 tid < lim then
        t0  = off + 8
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end
    barrier
    lim = 1
    if u32 tid < lim then
        t0  = off + 4
        t1  = t0 + 1024
        o_v = load_shared32 [t0]
        o_i = load_shared32 [t1]
        if f32 o_v > best_v then
            best_v = o_v
            best_i = o_i
        end
        store_shared32 [off], best_v
        t0 = off + 1024
        store_shared32 [t0], best_i
    end

    if u32 tid == zero then
        t0 = wg << 3                    // 8 bytes per (val, idx) pair
        store32 out_buf[t0], best_v
        t0 = t0 + 4
        store32 out_buf[t0], best_i
    end
    end_shader
end

// ============================================================================
// 6. vit_concat_2layers: Concatenate a[N, D] and b[N, D] -> out[N, 2*D]
//    local=(256, 1, 1), grid=((D + 255)/256, N, 1)
//    max_vreg = 9 -> FULLREGS = 24 (20 waves/SIMD32)
// ============================================================================
shader compute vit_concat_2layers, local=(256, 1, 1)
    buffer a_buf   @ 0
    buffer b_buf   @ 1
    buffer out_buf @ 2
    uniform u_d @ 0

    let col  @ v0
    let row  @ v1
    let d    @ v2
    let off  @ v3
    let dst0 @ v4
    let dst1 @ v5
    let va   @ v6
    let vb   @ v7
    let t0   @ v8

    col = global_id.x
    row = wg_id.y
    d   = u_d
    if u32 col < d then
        off  = row * d
        off  = off + col
        off  = off << 2
        va   = load32 a_buf[off]
        vb   = load32 b_buf[off]

        dst0 = row * d
        dst0 = dst0 << 1
        dst0 = dst0 + col
        dst1 = dst0 + d
        dst0 = dst0 << 2
        dst1 = dst1 << 2
        store32 out_buf[dst0], va
        store32 out_buf[dst1], vb
    end
    end_shader
end

// ============================================================================
// 7. conn_gather_query: Molmo3 Connector Gather + PosBias-Before-Mean-Query
//    buf0 = feats [N_tot, d_vit]
//    buf1 = pos_bias [9, d_vit]
//    buf2 = out_buf: to_pool [N_tok, 4, d_vit] @ 0, query [N_tok, d_vit] @ u_q_off
//    buf3 = pool_buf [N_tok, 4] of i32 (-1 = padded slot)
//    local=(256, 1, 1), grid=((d_vit + 255)/256, N_tok, 1)
//    max_vreg = 16 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute conn_gather_query, local=(256, 1, 1)
    buffer feats_buf @ 0
    buffer pb_buf    @ 1
    buffer out_buf   @ 2
    buffer pool_buf  @ 3
    uniform u_dvit  @ 0
    uniform u_q_off @ 1

    let col    @ v0
    let tok    @ v1
    let dvit   @ v2
    let s      @ v3
    let four   @ v4
    let zero   @ v5
    let pi     @ v6
    let val    @ v7
    let pb     @ v8
    let qsum   @ v9
    let vcnt   @ v10
    let off    @ v11
    let p_off  @ v12
    let tp_off @ v13
    let one    @ v14
    let t0     @ v15

    col  = global_id.x
    tok  = wg_id.y
    dvit = u_dvit
    if u32 col < dvit then
        four  = 4
        zero  = 0
        one   = 1
        qsum  = 0.0
        vcnt  = 0

        p_off  = tok << 4               // tok * 4 * 4 bytes
        tp_off = tok << 2               // tok * 4
        tp_off = tp_off * dvit
        tp_off = tp_off + col
        tp_off = tp_off << 2

        s = 0
        while u32 s < four do
            pi = load32 pool_buf[p_off]
            if s32 pi >= zero then
                off  = pi * dvit
                off  = off + col
                off  = off << 2
                val  = load32 feats_buf[off]
                vcnt = vcnt + 1
            else
                val  = 0.0
            end
            // Exact Molmo3 quirk: add positional_embeddings.bias[s] BEFORE mean query (including padded slots!)
            off = s * dvit
            off = off + col
            off = off << 2
            pb  = load32 pb_buf[off]
            val = fadd(val, pb)
            store32 out_buf[tp_off], val
            qsum = fadd(qsum, val)

            t0     = dvit << 2
            tp_off = tp_off + t0
            p_off  = p_off + 4
            s      = s + 1
        end

        if u32 vcnt < one then
            vcnt = 1
        end
        pb   = u32_to_f32(vcnt)
        pb   = frcp(pb)
        qsum = fmul(qsum, pb)

        off  = tok * dvit
        off  = off + col
        off  = off << 2
        t0   = u_q_off
        off  = off + t0
        store32 out_buf[off], qsum
    end
    end_shader
end

// ============================================================================
// 8. grd_im2col_3x3: Phase 2 Subpatch 3x3 Conv im2col (pad=1, stride=1) per crop
//    buf0 = in_buf  [grid, grid, C]
//    buf1 = out_buf [grid*grid, 9*C] (layout: [patch, ky*3+kx, col])
//    local=(256, 1, 1), grid=((C + 255)/256, grid, grid)
//    max_vreg = 15 -> FULLREGS = 24 (20 waves/SIMD32)
// ============================================================================
shader compute grd_im2col_3x3, local=(256, 1, 1)
    buffer in_buf  @ 0
    buffer out_buf @ 1
    uniform u_grid @ 0
    uniform u_c    @ 1

    let col    @ v0
    let py     @ v1
    let px     @ v2
    let grid   @ v3
    let cdim   @ v4
    let ky     @ v5
    let kx     @ v6
    let three  @ v7
    let one    @ v8
    let sy     @ v9
    let sx     @ v10
    let dst_o  @ v11
    let src_o  @ v12
    let cbytes @ v13
    let val    @ v14

    col  = global_id.x
    py   = wg_id.y
    px   = wg_id.z
    grid = u_grid
    cdim = u_c

    if u32 col < cdim then
        three  = 3
        one    = 1
        cbytes = cdim << 2

        // dst_o = (((py * grid + px) * 9) * cdim + col) * 4
        dst_o = py * grid
        dst_o = dst_o + px
        src_o = dst_o << 3
        dst_o = dst_o + src_o           // * 9
        dst_o = dst_o * cdim
        dst_o = dst_o + col
        dst_o = dst_o << 2

        ky = 0
        while u32 ky < three do
            kx = 0
            while u32 kx < three do
                val = 0.0
                sy  = py + ky
                if u32 sy >= one then
                    if u32 sy <= grid then
                        sx = px + kx
                        if u32 sx >= one then
                            if u32 sx <= grid then
                                sy    = sy - 1
                                sx    = sx - 1
                                src_o = sy * grid
                                src_o = src_o + sx
                                src_o = src_o * cdim
                                src_o = src_o + col
                                src_o = src_o << 2
                                val   = load32 in_buf[src_o]
                            end
                        end
                    end
                end
                store32 out_buf[dst_o], val
                dst_o = dst_o + cbytes
                kx    = kx + 1
            end
            ky = ky + 1
        end
    end
    end_shader
end

// ============================================================================
// 9. grd_gather_sub: Phase 2 Gather vit_sub[P*4, sub] & vplusc[P*4, sub]
//    buf0 = src_buf:  sub_raw[n_tot, sub] @ 0, conv_raw[n_tot, sub] @ u_conv_off
//    buf1 = bias_buf: subpatch_hidden.bias[sub] @ 0
//    buf2 = dst_buf:  vit_sub[P*4, sub] @ 0, vplusc[P*4, sub] @ u_vc_off
//    buf3 = pool_buf: pooling_i32[P*4]
//    local=(256, 1, 1), grid=((sub + 255)/256, P*4, 1)
//    max_vreg = 11 -> FULLREGS = 24 (20 waves/SIMD32)
// ============================================================================
shader compute grd_gather_sub, local=(256, 1, 1)
    buffer src_buf  @ 0
    buffer bias_buf @ 1
    buffer dst_buf  @ 2
    buffer pool_buf @ 3
    uniform u_sub      @ 0
    uniform u_conv_off @ 1
    uniform u_vc_off   @ 2

    let col   @ v0
    let slot  @ v1
    let sdim  @ v2
    let zero  @ v3
    let pi    @ v4
    let off   @ v5
    let coff  @ v6
    let vs    @ v7
    let vc    @ v8
    let cv    @ v9
    let t0    @ v10

    col  = global_id.x
    slot = wg_id.y
    sdim = u_sub
    zero = 0

    if u32 col < sdim then
        off = slot << 2
        pi  = load32 pool_buf[off]
        if s32 pi >= zero then
            off  = pi * sdim
            off  = off + col
            off  = off << 2
            vs   = load32 src_buf[off]
            t0   = u_conv_off
            coff = off + t0
            cv   = load32 src_buf[coff]
            vc   = fadd(vs, cv)
        else
            off = col << 2
            vs  = load32 bias_buf[off]
            vc  = vs
        end
        off = slot * sdim
        off = off + col
        off = off << 2
        store32 dst_buf[off], vs
        t0  = u_vc_off
        off = off + t0
        store32 dst_buf[off], vc
    end
    end_shader
end
