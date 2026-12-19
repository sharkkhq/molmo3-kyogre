// src/shaders/attn.asm — Bare-Metal AMD RDNA 2 Attention Shaders (LLM GQA, ViT, Connector)
// Zero bytes emitted on import; explicitly emit each shader via `emit <name> as amd_rdna2`.
// All shaders use numerically stable FP32 online softmax and 100% uniform barriers.
// Wave32 single-wave workgroups (local=(32,1,1)): zero cross-wave barrier stalls, 2
// element-pairs per lane (pair A at tx, pair B at tx+32) for any even head_dim <= 128.

// ============================================================================
// 1. attn_gqa_f16kv: Unified GQA Attention for LLM Prefill (hybrid mask) & Decode (M=1)
//    buf0 = qkv_buf [M, (n_q + 2*n_kv) * hd] (reads Q heads 0..n_q-1)
//    buf1 = kv_buf  (K_f16 [max_ctx, n_kv, hd/2] @ 0, V_f16 @ u_v_off)
//    buf2 = out_buf [M, n_q * hd]
//    buf3 = max_kv_pos_buf [M] of u32 (inclusive max KV pos for query row; handles both
//           causal max_kv_pos=pos AND Molmo3 bidirectional vision spans max_kv_pos=span_end!)
//    local=(32, 1, 1), shared=512 B, grid=(n_q, M, 1)
//    Supports any even head_dim <= 128 (128 for Molmo3-8B, 32 for Tiny-Molmo3).
//    max_vreg = 45 -> FULLREGS = 56 (18 waves/SIMD32)
// ============================================================================
shader compute attn_gqa_f16kv, local=(32, 1, 1), shared=512
    buffer qkv_buf    @ 0
    buffer kv_buf     @ 1
    buffer out_buf    @ 2
    buffer max_kv_buf @ 3
    uniform u_nq         @ 0
    uniform u_nkv        @ 1
    uniform u_hd         @ 2
    uniform u_gqa_shift  @ 3        // log2(n_q / n_kv): 2 for 32Q/8KV, 1 for 4Q/2KV
    uniform u_v_off      @ 4
    uniform u_scale_bits @ 5        // f32 bits of (1 / sqrt(head_dim))

    let tx      @ v0
    let head    @ v1
    let row     @ v2
    let half_d  @ v3
    let kv_head @ v4
    let kv_lim  @ v5
    let q0a     @ v6
    let q1a     @ v7
    let q0b     @ v8
    let q1b     @ v9
    let o0a     @ v10
    let o1a     @ v11
    let o0b     @ v12
    let o1b     @ v13
    let m_max   @ v14
    let l_sum   @ v15
    let t       @ v16
    let t_end   @ v17
    let ka      @ v18
    let kb      @ v19
    let kstr    @ v20
    let scale_v @ v21
    let zero    @ v22
    let voff    @ v23
    let tx4     @ v24
    let tx32    @ v25
    let lim     @ v26
    let d0      @ v27
    let d1      @ v28
    let d2      @ v29
    let d3      @ v30
    let la0     @ v31
    let la1     @ v32
    let la2     @ v33
    let la3     @ v34
    let lb0     @ v35
    let lb1     @ v36
    let lb2     @ v37
    let lb3     @ v38
    let t0      @ v39
    let t1      @ v40
    let t2      @ v41
    let t3      @ v42
    let new_m   @ v43
    let alpha   @ v44
    let tmp     @ v45

    tx      = local_id.x
    head    = wg_id.x
    row     = wg_id.y
    tx32    = tx + 32
    tx4     = tx << 2
    zero    = 0
    tmp     = u_hd
    half_d  = tmp >> 1
    scale_v = u_scale_bits
    voff    = u_v_off

    // kv_head = head >> u_gqa_shift (handle 0, 1, 2, 3 via shift)
    tmp     = u_gqa_shift
    kv_head = head
    if u32 tmp > zero then
        kv_head = kv_head >> 1
        tmp = tmp - 1
    end
    if u32 tmp > zero then
        kv_head = kv_head >> 1
        tmp = tmp - 1
    end
    if u32 tmp > zero then
        kv_head = kv_head >> 1
    end

    // Q base byte offset = ((row * (nq + 2*nkv) + head) * hd) * 4
    t0 = u_nkv
    t0 = t0 << 1
    t1 = u_nq
    t0 = t0 + t1
    t0 = t0 * row
    t0 = t0 + head
    t1 = u_hd
    t0 = t0 * t1
    t0 = t0 << 2
    // Clamped pair indices (inactive pairs have q = 0 so clamped KV loads contribute 0)
    t1 = half_d - 1
    t2 = min_u32(tx, t1)
    t2 = t2 << 3
    t2 = t2 + t0
    t3 = min_u32(tx32, t1)
    t3 = t3 << 3
    t3 = t3 + t0

    // Load Q pair A (2*tx, 2*tx+1)
    if u32 tx < half_d then
        q0a = load32 qkv_buf[t2]
        tmp = t2 + 4
        q1a = load32 qkv_buf[tmp]
    else
        q0a = 0.0
        q1a = 0.0
    end
    // Load Q pair B (2*(tx+32), 2*(tx+32)+1)
    if u32 tx32 < half_d then
        q0b = load32 qkv_buf[t3]
        tmp = t3 + 4
        q1b = load32 qkv_buf[tmp]
    else
        q0b = 0.0
        q1b = 0.0
    end

    // Inclusive max KV pos -> kv_lim = max_kv_pos[row] + 1 (workgroup-uniform!)
    t0 = row << 2
    kv_lim = load32 max_kv_buf[t0]
    kv_lim = kv_lim + 1

    // KV pair byte offsets at token 0: ((kv_head * half_d + pair) * 4)
    t0 = half_d - 1
    t1 = min_u32(tx, t0)
    t2 = min_u32(tx32, t0)
    t0 = kv_head * half_d
    t1 = t0 + t1
    ka = t1 << 2
    t2 = t0 + t2
    kb = t2 << 2
    // Token stride in bytes = nkv * half_d * 4
    kstr = u_nkv
    kstr = kstr * half_d
    kstr = kstr << 2

    o0a = 0.0
    o1a = 0.0
    o0b = 0.0
    o1b = 0.0
    m_max = -1.0e30
    l_sum = 0.0
    t     = 0
    t_end = 4

    // ---- 4-token FlashAttention-2 tiled KV loop ----
    while u32 t_end <= kv_lim do
        // Issue all 4 tokens' K loads (pair A + pair B) in flight simultaneously
        t0 = ka
        la0 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la1 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la2 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la3 = load32 kv_buf[t0]

        t0 = kb
        lb0 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb1 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb2 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb3 = load32 kv_buf[t0]

        // Dot products d0..d3 (first f16_lo waits vmcnt(0) once for all 8 loads)
        tmp = f16_lo(la0)
        d0  = fmul(q0a, tmp)
        tmp = f16_hi(la0)
        d0  = fma(q1a, tmp, d0)
        tmp = f16_lo(lb0)
        d0  = fma(q0b, tmp, d0)
        tmp = f16_hi(lb0)
        d0  = fma(q1b, tmp, d0)

        tmp = f16_lo(la1)
        d1  = fmul(q0a, tmp)
        tmp = f16_hi(la1)
        d1  = fma(q1a, tmp, d1)
        tmp = f16_lo(lb1)
        d1  = fma(q0b, tmp, d1)
        tmp = f16_hi(lb1)
        d1  = fma(q1b, tmp, d1)

        tmp = f16_lo(la2)
        d2  = fmul(q0a, tmp)
        tmp = f16_hi(la2)
        d2  = fma(q1a, tmp, d2)
        tmp = f16_lo(lb2)
        d2  = fma(q0b, tmp, d2)
        tmp = f16_hi(lb2)
        d2  = fma(q1b, tmp, d2)

        tmp = f16_lo(la3)
        d3  = fmul(q0a, tmp)
        tmp = f16_hi(la3)
        d3  = fma(q1a, tmp, d3)
        tmp = f16_lo(lb3)
        d3  = fma(q0b, tmp, d3)
        tmp = f16_hi(lb3)
        d3  = fma(q1b, tmp, d3)

        // Store 4 dots into 4 LDS banks (512 B total) and reduce all 4 in one tree
        t0 = tx4 + 128
        t1 = tx4 + 256
        t2 = tx4 + 384
        store_shared32 [tx4], d0
        store_shared32 [t0], d1
        store_shared32 [t1], d2
        store_shared32 [t2], d3
        barrier

        // stride = 16
        lim = 16
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = t0 + 128
            la1 = t0 + 256
            la2 = t0 + 384
            lb0 = load_shared32 [t0]
            lb1 = load_shared32 [la0]
            lb2 = load_shared32 [la1]
            lb3 = load_shared32 [la2]
            d0 = fadd(d0, lb0)
            d1 = fadd(d1, lb1)
            d2 = fadd(d2, lb2)
            d3 = fadd(d3, lb3)
            la0 = tx4 + 128
            la1 = tx4 + 256
            la2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [la0], d1
            store_shared32 [la1], d2
            store_shared32 [la2], d3
        end
        barrier

        // stride = 8
        lim = 8
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = t0 + 128
            la1 = t0 + 256
            la2 = t0 + 384
            lb0 = load_shared32 [t0]
            lb1 = load_shared32 [la0]
            lb2 = load_shared32 [la1]
            lb3 = load_shared32 [la2]
            d0 = fadd(d0, lb0)
            d1 = fadd(d1, lb1)
            d2 = fadd(d2, lb2)
            d3 = fadd(d3, lb3)
            la0 = tx4 + 128
            la1 = tx4 + 256
            la2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [la0], d1
            store_shared32 [la1], d2
            store_shared32 [la2], d3
        end
        barrier

        // stride = 4
        lim = 4
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = t0 + 128
            la1 = t0 + 256
            la2 = t0 + 384
            lb0 = load_shared32 [t0]
            lb1 = load_shared32 [la0]
            lb2 = load_shared32 [la1]
            lb3 = load_shared32 [la2]
            d0 = fadd(d0, lb0)
            d1 = fadd(d1, lb1)
            d2 = fadd(d2, lb2)
            d3 = fadd(d3, lb3)
            la0 = tx4 + 128
            la1 = tx4 + 256
            la2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [la0], d1
            store_shared32 [la1], d2
            store_shared32 [la2], d3
        end
        barrier

        // stride = 2
        lim = 2
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = t0 + 128
            la1 = t0 + 256
            la2 = t0 + 384
            lb0 = load_shared32 [t0]
            lb1 = load_shared32 [la0]
            lb2 = load_shared32 [la1]
            lb3 = load_shared32 [la2]
            d0 = fadd(d0, lb0)
            d1 = fadd(d1, lb1)
            d2 = fadd(d2, lb2)
            d3 = fadd(d3, lb3)
            la0 = tx4 + 128
            la1 = tx4 + 256
            la2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [la0], d1
            store_shared32 [la1], d2
            store_shared32 [la2], d3
        end
        barrier

        // stride = 1
        lim = 1
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = t0 + 128
            la1 = t0 + 256
            la2 = t0 + 384
            lb0 = load_shared32 [t0]
            lb1 = load_shared32 [la0]
            lb2 = load_shared32 [la1]
            lb3 = load_shared32 [la2]
            d0 = fadd(d0, lb0)
            d1 = fadd(d1, lb1)
            d2 = fadd(d2, lb2)
            d3 = fadd(d3, lb3)
            la0 = tx4 + 128
            la1 = tx4 + 256
            la2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [la0], d1
            store_shared32 [la1], d2
            store_shared32 [la2], d3
        end
        barrier

        // Broadcast all 4 reduced dots (4 batched LDS loads)
        t0 = zero + 128
        t1 = zero + 256
        t2 = zero + 384
        d0 = load_shared32 [zero]
        d1 = load_shared32 [t0]
        d2 = load_shared32 [t1]
        d3 = load_shared32 [t2]
        d0 = fmul(d0, scale_v)
        d1 = fmul(d1, scale_v)
        d2 = fmul(d2, scale_v)
        d3 = fmul(d3, scale_v)

        // FlashAttention-2 block online softmax
        new_m = fmax(d0, d1)
        new_m = fmax(new_m, d2)
        new_m = fmax(new_m, d3)
        new_m = fmax(m_max, new_m)

        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        d0 = fsub(d0, new_m)
        d0 = fmul(d0, 1.44269504)
        d0 = fmax(d0, -80.0)
        d0 = fexp2(d0)

        d1 = fsub(d1, new_m)
        d1 = fmul(d1, 1.44269504)
        d1 = fmax(d1, -80.0)
        d1 = fexp2(d1)

        d2 = fsub(d2, new_m)
        d2 = fmul(d2, 1.44269504)
        d2 = fmax(d2, -80.0)
        d2 = fexp2(d2)

        d3 = fsub(d3, new_m)
        d3 = fmul(d3, 1.44269504)
        d3 = fmax(d3, -80.0)
        d3 = fexp2(d3)

        t3 = fadd(d0, d1)
        t2 = fadd(d2, d3)
        t3 = fadd(t3, t2)
        l_sum = fma(l_sum, alpha, t3)
        m_max = new_m

        // Rescale O once per 4 tokens
        o0a = fmul(o0a, alpha)
        o1a = fmul(o1a, alpha)
        o0b = fmul(o0b, alpha)
        o1b = fmul(o1b, alpha)

        // Issue all 4 tokens' V loads (pair A + pair B) in flight simultaneously
        t0 = ka
        t0 = t0 + voff
        la0 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la1 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la2 = load32 kv_buf[t0]
        t0 = t0 + kstr
        la3 = load32 kv_buf[t0]

        t0 = kb
        t0 = t0 + voff
        lb0 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb1 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb2 = load32 kv_buf[t0]
        t0 = t0 + kstr
        lb3 = load32 kv_buf[t0]

        tmp = f16_lo(la0)
        o0a = fma(d0, tmp, o0a)
        tmp = f16_hi(la0)
        o1a = fma(d0, tmp, o1a)
        tmp = f16_lo(lb0)
        o0b = fma(d0, tmp, o0b)
        tmp = f16_hi(lb0)
        o1b = fma(d0, tmp, o1b)

        tmp = f16_lo(la1)
        o0a = fma(d1, tmp, o0a)
        tmp = f16_hi(la1)
        o1a = fma(d1, tmp, o1a)
        tmp = f16_lo(lb1)
        o0b = fma(d1, tmp, o0b)
        tmp = f16_hi(lb1)
        o1b = fma(d1, tmp, o1b)

        tmp = f16_lo(la2)
        o0a = fma(d2, tmp, o0a)
        tmp = f16_hi(la2)
        o1a = fma(d2, tmp, o1a)
        tmp = f16_lo(lb2)
        o0b = fma(d2, tmp, o0b)
        tmp = f16_hi(lb2)
        o1b = fma(d2, tmp, o1b)

        tmp = f16_lo(la3)
        o0a = fma(d3, tmp, o0a)
        tmp = f16_hi(la3)
        o1a = fma(d3, tmp, o1a)
        tmp = f16_lo(lb3)
        o0b = fma(d3, tmp, o0b)
        tmp = f16_hi(lb3)
        o1b = fma(d3, tmp, o1b)

        // Advance by 4 tokens
        t0 = kstr << 2
        ka = ka + t0
        kb = kb + t0
        t = t + 4
        t_end = t + 4
    end

    // ---- Scalar tail loop for remaining 0..3 tokens ----
    while u32 t < kv_lim do
        t0 = ka
        t1 = kb
        la0 = load32 kv_buf[t0]
        lb0 = load32 kv_buf[t1]

        tmp = f16_lo(la0)
        d0  = fmul(q0a, tmp)
        tmp = f16_hi(la0)
        d0  = fma(q1a, tmp, d0)
        tmp = f16_lo(lb0)
        d0  = fma(q0b, tmp, d0)
        tmp = f16_hi(lb0)
        d0  = fma(q1b, tmp, d0)

        store_shared32 [tx4], d0
        barrier

        lim = 16
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            lb0 = load_shared32 [t0]
            d0 = fadd(d0, lb0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 8
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            lb0 = load_shared32 [t0]
            d0 = fadd(d0, lb0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 4
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            lb0 = load_shared32 [t0]
            d0 = fadd(d0, lb0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 2
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            lb0 = load_shared32 [t0]
            d0 = fadd(d0, lb0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 1
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            lb0 = load_shared32 [t0]
            d0 = fadd(d0, lb0)
            store_shared32 [tx4], d0
        end
        barrier

        d0 = load_shared32 [zero]
        d0 = fmul(d0, scale_v)

        new_m = fmax(m_max, d0)
        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        d0 = fsub(d0, new_m)
        d0 = fmul(d0, 1.44269504)
        d0 = fmax(d0, -80.0)
        d0 = fexp2(d0)

        l_sum = fma(l_sum, alpha, d0)
        m_max = new_m

        o0a = fmul(o0a, alpha)
        o1a = fmul(o1a, alpha)
        o0b = fmul(o0b, alpha)
        o1b = fmul(o1b, alpha)

        t0 = ka + voff
        t1 = kb + voff
        la0 = load32 kv_buf[t0]
        lb0 = load32 kv_buf[t1]
        tmp = f16_lo(la0)
        o0a = fma(d0, tmp, o0a)
        tmp = f16_hi(la0)
        o1a = fma(d0, tmp, o1a)
        tmp = f16_lo(lb0)
        o0b = fma(d0, tmp, o0b)
        tmp = f16_hi(lb0)
        o1b = fma(d0, tmp, o1b)

        ka = ka + kstr
        kb = kb + kstr
        t = t + 1
    end

    // Normalize and write out_buf[(row * nq + head) * hd + 2*pair .. +1]
    t2 = u_nq
    t1 = row * t2
    t1 = t1 + head
    t2 = u_hd
    t1 = t1 * t2
    t1 = t1 << 2
    t2 = tx << 3
    t2 = t2 + t1
    t3 = tx32 << 3
    t3 = t3 + t1

    if u32 tx < half_d then
        tmp = frcp(l_sum)
        o0a = fmul(o0a, tmp)
        o1a = fmul(o1a, tmp)
        store32 out_buf[t2], o0a
        t0 = t2 + 4
        store32 out_buf[t0], o1a
    end
    if u32 tx32 < half_d then
        tmp = frcp(l_sum)
        o0b = fmul(o0b, tmp)
        o1b = fmul(o1b, tmp)
        store32 out_buf[t3], o0b
        t0 = t3 + 4
        store32 out_buf[t0], o1b
    end
    end_shader
end

// ============================================================================
// 2. attn_vit_bidir: Bidirectional Self-Attention for SigLIP2 ViT (FP32 Q, K, V, Out)
//    buf0 = q_buf [B, N, H*D], buf1 = k_buf [B, N, H*D], buf2 = v_buf [B, N, H*D], buf3 = out_buf
//    local=(32, 1, 1), shared=512 B, grid=(H, N, B)
//    Supports any even D <= 128 (72 for Molmo3-8B ViT, 16 for Tiny-Molmo3).
//    max_vreg = 54 -> FULLREGS = 64 (16 waves/SIMD32)
// ============================================================================
shader compute attn_vit_bidir, local=(32, 1, 1), shared=512
    buffer q_buf   @ 0
    buffer k_buf   @ 1
    buffer v_buf   @ 2
    buffer out_buf @ 3
    uniform u_n          @ 0
    uniform u_h          @ 1
    uniform u_d          @ 2
    uniform u_scale_bits @ 3

    let tx      @ v0
    let head    @ v1
    let qi      @ v2
    let batch   @ v3
    let n       @ v4
    let h       @ v5
    let d       @ v6
    let half_d  @ v7
    let row_str @ v8
    let q0a     @ v9
    let q1a     @ v10
    let q0b     @ v11
    let q1b     @ v12
    let o0a     @ v13
    let o1a     @ v14
    let o0b     @ v15
    let o1b     @ v16
    let m_max   @ v17
    let l_sum   @ v18
    let t       @ v19
    let t_end   @ v20
    let ka      @ v21
    let kb      @ v22
    let scale_v @ v23
    let zero    @ v24
    let tx4     @ v25
    let tx32    @ v26
    let lim     @ v27
    let d0      @ v28
    let d1      @ v29
    let d2      @ v30
    let d3      @ v31
    let l0      @ v32
    let l1      @ v33
    let l2      @ v34
    let l3      @ v35
    let l4      @ v36
    let l5      @ v37
    let l6      @ v38
    let l7      @ v39
    let l8      @ v40
    let l9      @ v41
    let l10     @ v42
    let l11     @ v43
    let l12     @ v44
    let l13     @ v45
    let l14     @ v46
    let l15     @ v47
    let t0      @ v48
    let t1      @ v49
    let t2      @ v50
    let t3      @ v51
    let new_m   @ v52
    let alpha   @ v53
    let tmp     @ v54

    tx      = local_id.x
    head    = wg_id.x
    qi      = wg_id.y
    batch   = wg_id.z
    n       = u_n
    h       = u_h
    d       = u_d
    tx32    = tx + 32
    tx4     = tx << 2
    half_d  = d >> 1
    row_str = h * d
    row_str = row_str << 2              // bytes per token row
    zero    = 0
    scale_v = u_scale_bits

    // Base byte offset for (batch, 0, head)
    t0 = batch * n
    t0 = t0 * row_str
    t1 = head * d
    t1 = t1 << 2
    t0 = t0 + t1
    // Clamped pair indices
    t1 = half_d - 1
    t2 = min_u32(tx, t1)
    t3 = min_u32(tx32, t1)
    ka = t2 << 3
    ka = ka + t0
    kb = t3 << 3
    kb = kb + t0

    // Load Q at (batch, qi, head, pairs A & B)
    t1 = qi * row_str
    t2 = ka + t1
    t3 = kb + t1
    if u32 tx < half_d then
        q0a = load32 q_buf[t2]
        tmp = t2 + 4
        q1a = load32 q_buf[tmp]
    else
        q0a = 0.0
        q1a = 0.0
    end
    if u32 tx32 < half_d then
        q0b = load32 q_buf[t3]
        tmp = t3 + 4
        q1b = load32 q_buf[tmp]
    else
        q0b = 0.0
        q1b = 0.0
    end

    o0a = 0.0
    o1a = 0.0
    o0b = 0.0
    o1b = 0.0
    m_max = -1.0e30
    l_sum = 0.0
    t     = 0
    t_end = 4

    // ---- 4-token FlashAttention-2 tiled KV loop ----
    while u32 t_end <= n do
        // Issue all 4 tokens' K loads (pair A + pair B = 16 loads) in flight
        t0 = ka
        l0 = load32 k_buf[t0]
        t1 = t0 + 4
        l1 = load32 k_buf[t1]
        t0 = t0 + row_str
        l2 = load32 k_buf[t0]
        t1 = t0 + 4
        l3 = load32 k_buf[t1]
        t0 = t0 + row_str
        l4 = load32 k_buf[t0]
        t1 = t0 + 4
        l5 = load32 k_buf[t1]
        t0 = t0 + row_str
        l6 = load32 k_buf[t0]
        t1 = t0 + 4
        l7 = load32 k_buf[t1]

        t0 = kb
        l8 = load32 k_buf[t0]
        t1 = t0 + 4
        l9 = load32 k_buf[t1]
        t0 = t0 + row_str
        l10 = load32 k_buf[t0]
        t1 = t0 + 4
        l11 = load32 k_buf[t1]
        t0 = t0 + row_str
        l12 = load32 k_buf[t0]
        t1 = t0 + 4
        l13 = load32 k_buf[t1]
        t0 = t0 + row_str
        l14 = load32 k_buf[t0]
        t1 = t0 + 4
        l15 = load32 k_buf[t1]

        // Dots d0..d3 (first fmul waits vmcnt(0) once for all 16 loads)
        d0 = fmul(q0a, l0)
        d0 = fma(q1a, l1, d0)
        d0 = fma(q0b, l8, d0)
        d0 = fma(q1b, l9, d0)

        d1 = fmul(q0a, l2)
        d1 = fma(q1a, l3, d1)
        d1 = fma(q0b, l10, d1)
        d1 = fma(q1b, l11, d1)

        d2 = fmul(q0a, l4)
        d2 = fma(q1a, l5, d2)
        d2 = fma(q0b, l12, d2)
        d2 = fma(q1b, l13, d2)

        d3 = fmul(q0a, l6)
        d3 = fma(q1a, l7, d3)
        d3 = fma(q0b, l14, d3)
        d3 = fma(q1b, l15, d3)

        // Store 4 dots into 4 LDS banks and reduce all 4 in one unrolled tree
        t0 = tx4 + 128
        t1 = tx4 + 256
        t2 = tx4 + 384
        store_shared32 [tx4], d0
        store_shared32 [t0], d1
        store_shared32 [t1], d2
        store_shared32 [t2], d3
        barrier

        lim = 16
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l0 = t0 + 128
            l1 = t0 + 256
            l2 = t0 + 384
            l4 = load_shared32 [t0]
            l5 = load_shared32 [l0]
            l6 = load_shared32 [l1]
            l7 = load_shared32 [l2]
            d0 = fadd(d0, l4)
            d1 = fadd(d1, l5)
            d2 = fadd(d2, l6)
            d3 = fadd(d3, l7)
            l0 = tx4 + 128
            l1 = tx4 + 256
            l2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [l0], d1
            store_shared32 [l1], d2
            store_shared32 [l2], d3
        end
        barrier

        lim = 8
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l0 = t0 + 128
            l1 = t0 + 256
            l2 = t0 + 384
            l4 = load_shared32 [t0]
            l5 = load_shared32 [l0]
            l6 = load_shared32 [l1]
            l7 = load_shared32 [l2]
            d0 = fadd(d0, l4)
            d1 = fadd(d1, l5)
            d2 = fadd(d2, l6)
            d3 = fadd(d3, l7)
            l0 = tx4 + 128
            l1 = tx4 + 256
            l2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [l0], d1
            store_shared32 [l1], d2
            store_shared32 [l2], d3
        end
        barrier

        lim = 4
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l0 = t0 + 128
            l1 = t0 + 256
            l2 = t0 + 384
            l4 = load_shared32 [t0]
            l5 = load_shared32 [l0]
            l6 = load_shared32 [l1]
            l7 = load_shared32 [l2]
            d0 = fadd(d0, l4)
            d1 = fadd(d1, l5)
            d2 = fadd(d2, l6)
            d3 = fadd(d3, l7)
            l0 = tx4 + 128
            l1 = tx4 + 256
            l2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [l0], d1
            store_shared32 [l1], d2
            store_shared32 [l2], d3
        end
        barrier

        lim = 2
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l0 = t0 + 128
            l1 = t0 + 256
            l2 = t0 + 384
            l4 = load_shared32 [t0]
            l5 = load_shared32 [l0]
            l6 = load_shared32 [l1]
            l7 = load_shared32 [l2]
            d0 = fadd(d0, l4)
            d1 = fadd(d1, l5)
            d2 = fadd(d2, l6)
            d3 = fadd(d3, l7)
            l0 = tx4 + 128
            l1 = tx4 + 256
            l2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [l0], d1
            store_shared32 [l1], d2
            store_shared32 [l2], d3
        end
        barrier

        lim = 1
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l0 = t0 + 128
            l1 = t0 + 256
            l2 = t0 + 384
            l4 = load_shared32 [t0]
            l5 = load_shared32 [l0]
            l6 = load_shared32 [l1]
            l7 = load_shared32 [l2]
            d0 = fadd(d0, l4)
            d1 = fadd(d1, l5)
            d2 = fadd(d2, l6)
            d3 = fadd(d3, l7)
            l0 = tx4 + 128
            l1 = tx4 + 256
            l2 = tx4 + 384
            store_shared32 [tx4], d0
            store_shared32 [l0], d1
            store_shared32 [l1], d2
            store_shared32 [l2], d3
        end
        barrier

        // Broadcast all 4 reduced dots (4 batched LDS loads)
        t0 = zero + 128
        t1 = zero + 256
        t2 = zero + 384
        d0 = load_shared32 [zero]
        d1 = load_shared32 [t0]
        d2 = load_shared32 [t1]
        d3 = load_shared32 [t2]
        d0 = fmul(d0, scale_v)
        d1 = fmul(d1, scale_v)
        d2 = fmul(d2, scale_v)
        d3 = fmul(d3, scale_v)

        // FlashAttention-2 block online softmax
        new_m = fmax(d0, d1)
        new_m = fmax(new_m, d2)
        new_m = fmax(new_m, d3)
        new_m = fmax(m_max, new_m)

        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        d0 = fsub(d0, new_m)
        d0 = fmul(d0, 1.44269504)
        d0 = fmax(d0, -80.0)
        d0 = fexp2(d0)

        d1 = fsub(d1, new_m)
        d1 = fmul(d1, 1.44269504)
        d1 = fmax(d1, -80.0)
        d1 = fexp2(d1)

        d2 = fsub(d2, new_m)
        d2 = fmul(d2, 1.44269504)
        d2 = fmax(d2, -80.0)
        d2 = fexp2(d2)

        d3 = fsub(d3, new_m)
        d3 = fmul(d3, 1.44269504)
        d3 = fmax(d3, -80.0)
        d3 = fexp2(d3)

        t3 = fadd(d0, d1)
        t2 = fadd(d2, d3)
        t3 = fadd(t3, t2)
        l_sum = fma(l_sum, alpha, t3)
        m_max = new_m

        // Rescale O once per 4 tokens
        o0a = fmul(o0a, alpha)
        o1a = fmul(o1a, alpha)
        o0b = fmul(o0b, alpha)
        o1b = fmul(o1b, alpha)

        // Issue all 4 tokens' V loads (16 loads) in flight simultaneously
        t0 = ka
        l0 = load32 v_buf[t0]
        t1 = t0 + 4
        l1 = load32 v_buf[t1]
        t0 = t0 + row_str
        l2 = load32 v_buf[t0]
        t1 = t0 + 4
        l3 = load32 v_buf[t1]
        t0 = t0 + row_str
        l4 = load32 v_buf[t0]
        t1 = t0 + 4
        l5 = load32 v_buf[t1]
        t0 = t0 + row_str
        l6 = load32 v_buf[t0]
        t1 = t0 + 4
        l7 = load32 v_buf[t1]

        t0 = kb
        l8 = load32 v_buf[t0]
        t1 = t0 + 4
        l9 = load32 v_buf[t1]
        t0 = t0 + row_str
        l10 = load32 v_buf[t0]
        t1 = t0 + 4
        l11 = load32 v_buf[t1]
        t0 = t0 + row_str
        l12 = load32 v_buf[t0]
        t1 = t0 + 4
        l13 = load32 v_buf[t1]
        t0 = t0 + row_str
        l14 = load32 v_buf[t0]
        t1 = t0 + 4
        l15 = load32 v_buf[t1]

        // First fma waits vmcnt(0) once for all 16 V loads
        o0a = fma(d0, l0, o0a)
        o1a = fma(d0, l1, o1a)
        o0b = fma(d0, l8, o0b)
        o1b = fma(d0, l9, o1b)

        o0a = fma(d1, l2, o0a)
        o1a = fma(d1, l3, o1a)
        o0b = fma(d1, l10, o0b)
        o1b = fma(d1, l11, o1b)

        o0a = fma(d2, l4, o0a)
        o1a = fma(d2, l5, o1a)
        o0b = fma(d2, l12, o0b)
        o1b = fma(d2, l13, o1b)

        o0a = fma(d3, l6, o0a)
        o1a = fma(d3, l7, o1a)
        o0b = fma(d3, l14, o0b)
        o1b = fma(d3, l15, o1b)

        // Advance by 4 tokens
        t0 = row_str << 2
        ka = ka + t0
        kb = kb + t0
        t = t + 4
        t_end = t + 4
    end

    // ---- Scalar tail loop for remaining 0..3 tokens ----
    while u32 t < n do
        t0 = ka
        l0 = load32 k_buf[t0]
        t1 = t0 + 4
        l1 = load32 k_buf[t1]
        t0 = kb
        l2 = load32 k_buf[t0]
        t1 = t0 + 4
        l3 = load32 k_buf[t1]

        d0 = fmul(q0a, l0)
        d0 = fma(q1a, l1, d0)
        d0 = fma(q0b, l2, d0)
        d0 = fma(q1b, l3, d0)

        store_shared32 [tx4], d0
        barrier

        lim = 16
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l1 = load_shared32 [t0]
            d0 = fadd(d0, l1)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 8
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l1 = load_shared32 [t0]
            d0 = fadd(d0, l1)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 4
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l1 = load_shared32 [t0]
            d0 = fadd(d0, l1)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 2
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l1 = load_shared32 [t0]
            d0 = fadd(d0, l1)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 1
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            l1 = load_shared32 [t0]
            d0 = fadd(d0, l1)
            store_shared32 [tx4], d0
        end
        barrier

        d0 = load_shared32 [zero]
        d0 = fmul(d0, scale_v)

        new_m = fmax(m_max, d0)
        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        d0 = fsub(d0, new_m)
        d0 = fmul(d0, 1.44269504)
        d0 = fmax(d0, -80.0)
        d0 = fexp2(d0)

        l_sum = fma(l_sum, alpha, d0)
        m_max = new_m

        o0a = fmul(o0a, alpha)
        o1a = fmul(o1a, alpha)
        o0b = fmul(o0b, alpha)
        o1b = fmul(o1b, alpha)

        t0 = ka
        l0 = load32 v_buf[t0]
        t1 = t0 + 4
        l1 = load32 v_buf[t1]
        t0 = kb
        l2 = load32 v_buf[t0]
        t1 = t0 + 4
        l3 = load32 v_buf[t1]
        o0a = fma(d0, l0, o0a)
        o1a = fma(d0, l1, o1a)
        o0b = fma(d0, l2, o0b)
        o1b = fma(d0, l3, o1b)

        ka = ka + row_str
        kb = kb + row_str
        t = t + 1
    end

    // Normalize and write out_buf[(batch, qi, head, pairs A & B)]
    t0 = batch * n
    t0 = t0 + qi
    t0 = t0 * row_str
    t1 = head * d
    t1 = t1 << 2
    t0 = t0 + t1
    t1 = tx << 3
    t2 = t0 + t1
    t1 = tx32 << 3
    t3 = t0 + t1

    if u32 tx < half_d then
        tmp = frcp(l_sum)
        o0a = fmul(o0a, tmp)
        o1a = fmul(o1a, tmp)
        store32 out_buf[t2], o0a
        t0 = t2 + 4
        store32 out_buf[t0], o1a
    end
    if u32 tx32 < half_d then
        tmp = frcp(l_sum)
        o0b = fmul(o0b, tmp)
        o1b = fmul(o1b, tmp)
        store32 out_buf[t3], o0b
        t0 = t3 + 4
        store32 out_buf[t0], o1b
    end
    end_shader
end

// ============================================================================
// 3. attn_conn_pool: Molmo3 Connector Single-Query Masked Cross-Attention (in-place on q_io_buf)
//    buf0 = q_io_buf [N_tok, H*D] (reads Q, overwrites with pooled output!)
//    buf1 = k_buf    [N_tok, S, H*D]
//    buf2 = v_buf    [N_tok, S, H*D]
//    buf3 = mask_buf [N_tok, S] of u32 (1 = valid, 0 = padded)
//    local=(32, 1, 1), shared=512 B, grid=(H, N_tok, 1)
//    max_vreg = 38 -> FULLREGS = 48 (20 waves/SIMD32)
// ============================================================================
shader compute attn_conn_pool, local=(32, 1, 1), shared=512
    buffer q_io_buf @ 0
    buffer k_buf    @ 1
    buffer v_buf    @ 2
    buffer mask_buf @ 3
    uniform u_s          @ 0
    uniform u_h          @ 1
    uniform u_d          @ 2
    uniform u_scale_bits @ 3

    let tx      @ v0
    let head    @ v1
    let tok     @ v2
    let s_cnt   @ v3
    let row_str @ v4
    let q_offa  @ v5
    let q_offb  @ v6
    let ka      @ v7
    let kb      @ v8
    let m_off   @ v9
    let q0a     @ v10
    let q1a     @ v11
    let q0b     @ v12
    let q1b     @ v13
    let o0a     @ v14
    let o1a     @ v15
    let o0b     @ v16
    let o1b     @ v17
    let m_max   @ v18
    let l_sum   @ v19
    let si      @ v20
    let scale_v @ v21
    let zero    @ v22
    let tx4     @ v23
    let tx32    @ v24
    let lim     @ v25
    let d0      @ v26
    let la0     @ v27
    let la1     @ v28
    let lb0     @ v29
    let lb1     @ v30
    let t0      @ v31
    let t1      @ v32
    let t2      @ v33
    let t3      @ v34
    let tmp     @ v35
    let new_m   @ v36
    let alpha   @ v37
    let half_d  @ v38

    tx      = local_id.x
    head    = wg_id.x
    tok     = wg_id.y
    s_cnt   = u_s
    tx32    = tx + 32
    tx4     = tx << 2
    zero    = 0
    scale_v = u_scale_bits

    t0 = u_h
    t1 = u_d
    half_d = t1 >> 1
    row_str = t0 * t1
    row_str = row_str << 2
    t0 = head * t1
    t0 = t0 << 2

    // Clamped pair indices (inactive pairs have q = 0 so clamped KV loads contribute 0)
    t1 = half_d - 1
    t2 = min_u32(tx, t1)
    t3 = min_u32(tx32, t1)

    // Q offsets for (tok, head, pair A/B)
    t1 = tok * row_str
    t1 = t1 + t0
    q_offa = t2 << 3
    q_offa = q_offa + t1
    q_offb = t3 << 3
    q_offb = q_offb + t1

    // KV offsets for (tok, s=0, head, pair A/B)
    t1 = tok * s_cnt
    t1 = t1 * row_str
    t1 = t1 + t0
    ka = t2 << 3
    ka = ka + t1
    kb = t3 << 3
    kb = kb + t1

    // Mask base offset = (tok * s_cnt) * 4
    t2 = tok * s_cnt
    m_off = t2 << 2

    if u32 tx < half_d then
        q0a = load32 q_io_buf[q_offa]
        tmp = q_offa + 4
        q1a = load32 q_io_buf[tmp]
    else
        q0a = 0.0
        q1a = 0.0
    end
    if u32 tx32 < half_d then
        q0b = load32 q_io_buf[q_offb]
        tmp = q_offb + 4
        q1b = load32 q_io_buf[tmp]
    else
        q0b = 0.0
        q1b = 0.0
    end

    o0a = 0.0
    o1a = 0.0
    o0b = 0.0
    o1b = 0.0
    m_max = -1.0e30
    l_sum = 0.0
    si    = 0

    while u32 si < s_cnt do
        // Batched FP32 K loads: pair A (2*tx, 2*tx+1) + pair B (2*(tx+32), ...)
        t0 = ka
        t1 = t0 + 4
        t2 = kb
        t3 = t2 + 4
        la0 = load32 k_buf[t0]
        la1 = load32 k_buf[t1]
        lb0 = load32 k_buf[t2]
        lb1 = load32 k_buf[t3]
        d0 = fmul(q0a, la0)
        d0 = fma(q1a, la1, d0)
        d0 = fma(q0b, lb0, d0)
        d0 = fma(q1b, lb1, d0)

        store_shared32 [tx4], d0
        barrier

        // Unrolled 5-step LDS reduction
        lim = 16
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = load_shared32 [t0]
            d0 = fadd(d0, la0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 8
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = load_shared32 [t0]
            d0 = fadd(d0, la0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 4
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = load_shared32 [t0]
            d0 = fadd(d0, la0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 2
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = load_shared32 [t0]
            d0 = fadd(d0, la0)
            store_shared32 [tx4], d0
        end
        barrier

        lim = 1
        if u32 tx < lim then
            t0 = tx + lim
            t0 = t0 << 2
            la0 = load_shared32 [t0]
            d0 = fadd(d0, la0)
            store_shared32 [tx4], d0
        end
        barrier

        d0 = load_shared32 [zero]
        d0 = fmul(d0, scale_v)

        // Mask check (uniform across WG since 1 WG = 1 token; no barrier inside!)
        t0 = load32 mask_buf[m_off]
        if u32 t0 ~= zero then
            new_m = fmax(m_max, d0)
            alpha = fsub(m_max, new_m)
            alpha = fmul(alpha, 1.44269504)
            alpha = fmax(alpha, -80.0)
            alpha = fexp2(alpha)

            d0 = fsub(d0, new_m)
            d0 = fmul(d0, 1.44269504)
            d0 = fmax(d0, -80.0)
            d0 = fexp2(d0)

            l_sum = fma(l_sum, alpha, d0)
            m_max = new_m

            o0a = fmul(o0a, alpha)
            o1a = fmul(o1a, alpha)
            o0b = fmul(o0b, alpha)
            o1b = fmul(o1b, alpha)

            // Batched FP32 V pair A + pair B loads
            t0 = ka
            t1 = t0 + 4
            t2 = kb
            t3 = t2 + 4
            la0 = load32 v_buf[t0]
            la1 = load32 v_buf[t1]
            lb0 = load32 v_buf[t2]
            lb1 = load32 v_buf[t3]
            o0a = fma(d0, la0, o0a)
            o1a = fma(d0, la1, o1a)
            o0b = fma(d0, lb0, o0b)
            o1b = fma(d0, lb1, o1b)
        end

        ka    = ka + row_str
        kb    = kb + row_str
        m_off = m_off + 4
        si    = si + 1
    end

    if u32 tx < half_d then
        tmp = frcp(l_sum)
        o0a = fmul(o0a, tmp)
        o1a = fmul(o1a, tmp)
        store32 q_io_buf[q_offa], o0a
        t0 = q_offa + 4
        store32 q_io_buf[t0], o1a
    end
    if u32 tx32 < half_d then
        tmp = frcp(l_sum)
        o0b = fmul(o0b, tmp)
        o1b = fmul(o1b, tmp)
        store32 q_io_buf[q_offb], o0b
        t0 = q_offb + 4
        store32 q_io_buf[t0], o1b
    end
    end_shader
end
