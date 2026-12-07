// src/shaders/attn.asm — Bare-Metal AMD RDNA 2 Attention Shaders (LLM GQA, ViT, Connector)
// Zero bytes emitted on import; explicitly emit each shader via `emit <name> as amd_rdna2`.
// All shaders use numerically stable FP32 online softmax and 100% uniform barriers.

// ============================================================================
// 1. attn_gqa_f16kv: Unified GQA Attention for LLM Prefill (hybrid mask) & Decode (M=1)
//    buf0 = qkv_buf [M, (n_q + 2*n_kv) * hd] (reads Q heads 0..n_q-1)
//    buf1 = kv_buf  (K_f16 [max_ctx, n_kv, hd/2] @ 0, V_f16 @ u_v_off)
//    buf2 = out_buf [M, n_q * hd]
//    buf3 = max_kv_pos_buf [M] of u32 (inclusive max KV pos for query row; handles both
//           causal max_kv_pos=pos AND Molmo3 bidirectional vision spans max_kv_pos=span_end!)
//    local=(64, 1, 1), shared=256 B, grid=(n_q, M, 1)
//    Supports any even head_dim <= 128 (128 for Molmo3-8B, 32 for Tiny-Molmo3).
//    max_vreg = 28 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute attn_gqa_f16kv, local=(64, 1, 1), shared=256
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
    let nq      @ v3
    let nkv     @ v4
    let hd      @ v5
    let half_d  @ v6
    let kv_head @ v7
    let kv_lim  @ v8
    let q0      @ v9
    let q1      @ v10
    let o0      @ v11
    let o1      @ v12
    let m_max   @ v13
    let l_sum   @ v14
    let t       @ v15
    let pak     @ v16
    let k0      @ v17
    let k1      @ v18
    let dot     @ v19
    let new_m   @ v20
    let alpha   @ v21
    let prob    @ v22
    let stride  @ v23
    let zero    @ v24
    let off0    @ v25
    let off1    @ v26
    let t0      @ v27
    let scale_v @ v28

    tx      = local_id.x
    head    = wg_id.x
    row     = wg_id.y
    nq      = u_nq
    nkv     = u_nkv
    hd      = u_hd
    half_d  = hd >> 1
    zero    = 0
    scale_v = u_scale_bits

    // kv_head = head >> u_gqa_shift (handle 0, 1, 2, 3 via shift)
    t0      = u_gqa_shift
    kv_head = head
    if u32 t0 > zero then
        kv_head = kv_head >> 1
        t0 = t0 - 1
    end
    if u32 t0 > zero then
        kv_head = kv_head >> 1
        t0 = t0 - 1
    end
    if u32 t0 > zero then
        kv_head = kv_head >> 1
    end

    // Load Q pair (2*tx, 2*tx+1) for (row, head)
    if u32 tx < half_d then
        t0   = nkv << 1
        t0   = t0 + nq
        t0   = row * t0
        t0   = t0 + head
        off0 = t0 * hd
        off0 = off0 << 2
        t0   = tx << 3
        off0 = off0 + t0
        q0   = load32 qkv_buf[off0]
        off0 = off0 + 4
        q1   = load32 qkv_buf[off0]
    else
        q0   = 0.0
        q1   = 0.0
    end

    // Inclusive max KV pos -> kv_lim = max_kv_pos[row] + 1 (workgroup-uniform!)
    off0   = row << 2
    kv_lim = load32 max_kv_buf[off0]
    kv_lim = kv_lim + 1

    o0    = 0.0
    o1    = 0.0
    m_max = -1.0e30
    l_sum = 0.0

    // KV stride per token in bytes = nkv * half_d * 4
    // Base offset for t=0: (kv_head * half_d + tx) * 4
    off0 = kv_head * half_d
    off0 = off0 + tx
    off0 = off0 << 2
    t0   = u_v_off
    off1 = off0 + t0

    t = 0
    while u32 t < kv_lim do
        if u32 tx < half_d then
            pak = load32 kv_buf[off0]
            k0  = f16_lo(pak)
            k1  = f16_hi(pak)
            dot = fmul(q0, k0)
            dot = fma(q1, k1, dot)
        else
            dot = 0.0
        end

        // 64-thread dot reduction in LDS
        t0 = tx << 2
        store_shared32 [t0], dot
        barrier

        stride = 32
        while u32 stride > zero do
            if u32 tx < stride then
                pak = tx + stride
                pak = pak << 2
                k0  = load_shared32 [pak]
                dot = fadd(dot, k0)
                store_shared32 [t0], dot
            end
            barrier
            stride = stride >> 1
        end

        dot   = load_shared32 [zero]
        dot   = fmul(dot, scale_v)

        // Online softmax update
        new_m = fmax(m_max, dot)
        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        prob  = fsub(dot, new_m)
        prob  = fmul(prob, 1.44269504)
        prob  = fmax(prob, -80.0)
        prob  = fexp2(prob)

        l_sum = fma(l_sum, alpha, prob)
        m_max = new_m

        if u32 tx < half_d then
            pak = load32 kv_buf[off1]
            k0  = f16_lo(pak)
            k1  = f16_hi(pak)
            o0  = fmul(o0, alpha)
            o0  = fma(prob, k0, o0)
            o1  = fmul(o1, alpha)
            o1  = fma(prob, k1, o1)
        end

        // Advance K and V offsets by 1 token = nkv * half_d * 4 bytes
        t0   = nkv * half_d
        t0   = t0 << 2
        off0 = off0 + t0
        off1 = off1 + t0
        t    = t + 1
    end

    // Normalize and write out_buf[(row * nq + head) * hd + 2*tx .. +1]
    if u32 tx < half_d then
        prob = frcp(l_sum)
        o0   = fmul(o0, prob)
        o1   = fmul(o1, prob)
        t0   = row * nq
        t0   = t0 + head
        off0 = t0 * hd
        off0 = off0 << 2
        t0   = tx << 3
        off0 = off0 + t0
        store32 out_buf[off0], o0
        off0 = off0 + 4
        store32 out_buf[off0], o1
    end
    end_shader
end

// ============================================================================
// 2. attn_vit_bidir: Bidirectional Self-Attention for SigLIP2 ViT (FP32 Q, K, V, Out)
//    buf0 = q_buf [B, N, H*D], buf1 = k_buf [B, N, H*D], buf2 = v_buf [B, N, H*D], buf3 = out_buf
//    local=(64, 1, 1), shared=256 B, grid=(H, N, B)
//    Supports any even D <= 128 (72 for Molmo3-8B ViT, 16 for Tiny-Molmo3).
//    max_vreg = 26 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute attn_vit_bidir, local=(64, 1, 1), shared=256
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
    let hd_tot  @ v8
    let q0      @ v9
    let q1      @ v10
    let o0      @ v11
    let o1      @ v12
    let m_max   @ v13
    let l_sum   @ v14
    let t       @ v15
    let k0      @ v16
    let k1      @ v17
    let dot     @ v18
    let new_m   @ v19
    let alpha   @ v20
    let prob    @ v21
    let stride  @ v22
    let zero    @ v23
    let kv_off  @ v24
    let t0      @ v25
    let row_str @ v26

    tx     = local_id.x
    head   = wg_id.x
    qi     = wg_id.y
    batch  = wg_id.z
    n      = u_n
    h      = u_h
    d      = u_d
    half_d = d >> 1
    hd_tot = h * d
    row_str = hd_tot << 2               // bytes per token row
    zero   = 0

    // Base byte offset for (batch, 0, head, 2*tx)
    t0     = batch * n
    kv_off = t0 * hd_tot
    t0     = head * d
    kv_off = kv_off + t0
    kv_off = kv_off << 2
    t0     = tx << 3
    kv_off = kv_off + t0

    // Load Q at (batch, qi, head, 2*tx..+1)
    if u32 tx < half_d then
        t0 = qi * row_str
        t0 = t0 + kv_off
        q0 = load32 q_buf[t0]
        t0 = t0 + 4
        q1 = load32 q_buf[t0]
    else
        q0 = 0.0
        q1 = 0.0
    end

    o0    = 0.0
    o1    = 0.0
    m_max = -1.0e30
    l_sum = 0.0

    t = 0
    while u32 t < n do
        if u32 tx < half_d then
            k0  = load32 k_buf[kv_off]
            t0  = kv_off + 4
            k1  = load32 k_buf[t0]
            dot = fmul(q0, k0)
            dot = fma(q1, k1, dot)
        else
            dot = 0.0
        end

        t0 = tx << 2
        store_shared32 [t0], dot
        barrier

        stride = 32
        while u32 stride > zero do
            if u32 tx < stride then
                prob = tx + stride
                prob = prob << 2
                k0   = load_shared32 [prob]
                dot  = fadd(dot, k0)
                store_shared32 [t0], dot
            end
            barrier
            stride = stride >> 1
        end

        dot   = load_shared32 [zero]
        prob  = u_scale_bits
        dot   = fmul(dot, prob)

        new_m = fmax(m_max, dot)
        alpha = fsub(m_max, new_m)
        alpha = fmul(alpha, 1.44269504)
        alpha = fmax(alpha, -80.0)
        alpha = fexp2(alpha)

        prob  = fsub(dot, new_m)
        prob  = fmul(prob, 1.44269504)
        prob  = fmax(prob, -80.0)
        prob  = fexp2(prob)

        l_sum = fma(l_sum, alpha, prob)
        m_max = new_m

        if u32 tx < half_d then
            k0 = load32 v_buf[kv_off]
            t0 = kv_off + 4
            k1 = load32 v_buf[t0]
            o0 = fmul(o0, alpha)
            o0 = fma(prob, k0, o0)
            o1 = fmul(o1, alpha)
            o1 = fma(prob, k1, o1)
        end

        kv_off = kv_off + row_str
        t      = t + 1
    end

    if u32 tx < half_d then
        prob = frcp(l_sum)
        o0   = fmul(o0, prob)
        o1   = fmul(o1, prob)
        // Recompute out offset = (batch * n + qi) * row_str + head * d * 4 + tx * 8
        t0   = batch * n
        t0   = t0 + qi
        t0   = t0 * row_str
        kv_off = head * d
        kv_off = kv_off << 2
        t0   = t0 + kv_off
        kv_off = tx << 3
        t0   = t0 + kv_off
        store32 out_buf[t0], o0
        t0   = t0 + 4
        store32 out_buf[t0], o1
    end
    end_shader
end

// ============================================================================
// 3. attn_conn_pool: Molmo3 Connector Single-Query Masked Cross-Attention (in-place on q_io_buf)
//    buf0 = q_io_buf [N_tok, H*D] (reads Q, overwrites with pooled output!)
//    buf1 = k_buf    [N_tok, S, H*D]
//    buf2 = v_buf    [N_tok, S, H*D]
//    buf3 = mask_buf [N_tok, S] of u32 (1 = valid, 0 = padded)
//    local=(64, 1, 1), shared=256 B, grid=(H, N_tok, 1)
//    max_vreg = 26 -> FULLREGS = 40 (20 waves/SIMD32)
// ============================================================================
shader compute attn_conn_pool, local=(64, 1, 1), shared=256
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
    let h       @ v4
    let d       @ v5
    let half_d  @ v6
    let row_str @ v7
    let q_off   @ v8
    let kv_off  @ v9
    let m_off   @ v10
    let q0      @ v11
    let q1      @ v12
    let o0      @ v13
    let o1      @ v14
    let m_max   @ v15
    let l_sum   @ v16
    let si      @ v17
    let k0      @ v18
    let k1      @ v19
    let dot     @ v20
    let new_m   @ v21
    let alpha   @ v22
    let prob    @ v23
    let stride  @ v24
    let zero    @ v25
    let t0      @ v26

    tx      = local_id.x
    head    = wg_id.x
    tok     = wg_id.y
    s_cnt   = u_s
    h       = u_h
    d       = u_d
    half_d  = d >> 1
    row_str = h * d
    row_str = row_str << 2
    zero    = 0

    // Q offset for (tok, head, 2*tx)
    q_off = tok * row_str
    t0    = head * d
    t0    = t0 << 2
    q_off = q_off + t0
    t0    = tx << 3
    q_off = q_off + t0

    if u32 tx < half_d then
        q0 = load32 q_io_buf[q_off]
        t0 = q_off + 4
        q1 = load32 q_io_buf[t0]
    else
        q0 = 0.0
        q1 = 0.0
    end

    // KV base for (tok, s=0, head, 2*tx)
    t0     = tok * s_cnt
    kv_off = t0 * row_str
    t0     = head * d
    t0     = t0 << 2
    kv_off = kv_off + t0
    t0     = tx << 3
    kv_off = kv_off + t0

    m_off = tok * s_cnt
    m_off = m_off << 2

    o0    = 0.0
    o1    = 0.0
    m_max = -1.0e30
    l_sum = 0.0

    si = 0
    while u32 si < s_cnt do
        if u32 tx < half_d then
            k0  = load32 k_buf[kv_off]
            t0  = kv_off + 4
            k1  = load32 k_buf[t0]
            dot = fmul(q0, k0)
            dot = fma(q1, k1, dot)
        else
            dot = 0.0
        end

        t0 = tx << 2
        store_shared32 [t0], dot
        barrier

        stride = 32
        while u32 stride > zero do
            if u32 tx < stride then
                prob = tx + stride
                prob = prob << 2
                k0   = load_shared32 [prob]
                dot  = fadd(dot, k0)
                store_shared32 [t0], dot
            end
            barrier
            stride = stride >> 1
        end

        dot  = load_shared32 [zero]
        prob = u_scale_bits
        dot  = fmul(dot, prob)

        // Mask check (uniform across WG since 1 WG = 1 token; no barrier inside!)
        t0 = load32 mask_buf[m_off]
        if u32 t0 ~= zero then
            new_m = fmax(m_max, dot)
            alpha = fsub(m_max, new_m)
            alpha = fmul(alpha, 1.44269504)
            alpha = fmax(alpha, -80.0)
            alpha = fexp2(alpha)

            prob  = fsub(dot, new_m)
            prob  = fmul(prob, 1.44269504)
            prob  = fmax(prob, -80.0)
            prob  = fexp2(prob)

            l_sum = fma(l_sum, alpha, prob)
            m_max = new_m

            if u32 tx < half_d then
                k0 = load32 v_buf[kv_off]
                t0 = kv_off + 4
                k1 = load32 v_buf[t0]
                o0 = fmul(o0, alpha)
                o0 = fma(prob, k0, o0)
                o1 = fmul(o1, alpha)
                o1 = fma(prob, k1, o1)
            end
        end

        kv_off = kv_off + row_str
        m_off  = m_off + 4
        si     = si + 1
    end

    if u32 tx < half_d then
        prob = frcp(l_sum)
        o0   = fmul(o0, prob)
        o1   = fmul(o1, prob)
        store32 q_io_buf[q_off], o0
        t0 = q_off + 4
        store32 q_io_buf[t0], o1
    end
    end_shader
end
