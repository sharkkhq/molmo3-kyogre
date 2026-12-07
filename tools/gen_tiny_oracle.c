// tools/gen_tiny_oracle.c — Generates miniature test_tiny.m3k + exact FP64 Molmo3 golden oracle!
// Verifies every single Molmo3 invariant before downloading 35 GB:
//   - SigLIP2 ViT (2 layers, feature_layers=[1,0], gelu_pytorch_tanh, LayerNorm+bias)
//   - Molmo3SinusoidalPosEmbed (interleaved [sin, cos] 3D (t, h, w))
//   - Molmo3Connector (pos_bias added BEFORE mean query, masked cross-attn, SwiGLU projector)
//   - Qwen3 decoder (2 layers, RMSNorm, qk_norm before split-half RoPE, GQA, hybrid bidirectional
//     vision mask, [h, gate] SwiGLU, ln_f, lm_head, 5 greedy tokens!)

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "m3k_format.h"

// Tiny dimensions (all multiples of 32/64 matching real Molmo3 invariants)
enum {
    T_VIT_L = 2, T_VIT_H = 64, T_VIT_HEADS = 4, T_VIT_HD = 16, T_VIT_I = 128,
    T_VIT_PS = 14, T_VIT_GRID = 4, T_VIT_NP = 16, T_VIT_PDIM = 588, T_VIT_PPAD = 640,
    T_CONN_HEADS = 4, T_CONN_HD = 16, T_CONN_I = 128, T_CONN_POS = 9,
    T_LLM_L = 2, T_LLM_H = 128, T_LLM_I = 256, T_LLM_NQ = 4, T_LLM_NKV = 2, T_LLM_HD = 32,
    T_VOCAB = 512, T_MAX_POS = 256, T_SPLIT = 1,
    // Special token IDs in tiny vocab [384..511]
    T_EOS = 385, T_PAD = 384,
    T_IM_START = 400, T_IM_END = 401, T_IM_PATCH = 402, T_IM_COL = 403,
    T_LOW_START = 404, T_IM_LOW = 406, T_FRAME_START = 407, T_FRAME_END = 408,
    T_PT_PATCH = 414, T_PT_SUB = 415, T_PT_LOC = 416, T_SEG_MASK = 417, T_CENTER = 418, T_CORR = 419
};

static uint32_t g_rng = 0x5EED1234u;
static float randf(float scale) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return (((float)(g_rng & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
}
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) { if (exp < -10) return (uint16_t)sign; mant = (mant | 0x800000u) >> (1 - exp); return (uint16_t)(sign | ((mant + 0x1000u) >> 13)); }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, x;
    if (e == 0) { if (!m) x = s; else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } x = s | (e << 23) | ((m & 1023u) << 13); } }
    else if (e == 31) x = s | 0x7F800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

typedef struct { uint8_t *buf; uint64_t len, cap; } MemBo;
static uint64_t mbo_add(MemBo *b, const void *src, uint64_t sz) {
    uint64_t off = (b->len + 255ull) & ~255ull;
    if (off + sz > b->cap) {
        b->cap = (off + sz + 65536ull) * 2;
        b->buf = realloc(b->buf, (size_t)b->cap);
    }
    if (off > b->len) memset(b->buf + b->len, 0, (size_t)(off - b->len));
    memcpy(b->buf + off, src, (size_t)sz);
    b->len = off + sz;
    return off;
}

static M3kTensorEntry g_ents[TID_MAX];
static uint32_t g_nents = 0;
static MemBo g_bos[5];

static void rec_ent(uint32_t tid, uint32_t bo, uint64_t off, uint32_t aux, uint32_t fmt, uint32_t r, uint32_t c, uint64_t sz) {
    g_ents[g_nents++] = (M3kTensorEntry){tid, bo, off, aux, fmt, r, c, sz, 0};
}

// Quantizers returning exact dequantized FP32 weights so FP64 reference matches quantized GPU!
static float *emit_f16(uint32_t tid, uint32_t bo, uint32_t r, uint32_t c, uint32_t pr, uint32_t pc, int has_bias, float **out_b) {
    float *w = calloc((size_t)pr * pc, sizeof(float));
    float *b = has_bias ? calloc(pr, sizeof(float)) : NULL;
    for (uint32_t i = 0; i < r; i++) {
        for (uint32_t j = 0; j < c; j++) w[(size_t)i * pc + j] = randf(0.25f);
        if (b) b[i] = randf(0.1f);
    }
    uint64_t w_bytes = (uint64_t)pr * pc * 2;
    uint64_t b_bytes = has_bias ? (uint64_t)pr * 4 : 0;
    uint8_t *pk = calloc(1, w_bytes + b_bytes);
    uint32_t *wu = (uint32_t *)pk;
    for (uint32_t nt = 0; nt < pr / 32; nt++) {
        for (uint32_t kp = 0; kp < pc / 2; kp++) {
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t row = nt * 32 + l;
                uint16_t h0 = f32_to_f16(w[(size_t)row * pc + kp * 2 + 0]);
                uint16_t h1 = f32_to_f16(w[(size_t)row * pc + kp * 2 + 1]);
                wu[(nt * (pc / 2) + kp) * 32 + l] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                w[(size_t)row * pc + kp * 2 + 0] = f16_to_f32(h0);
                w[(size_t)row * pc + kp * 2 + 1] = f16_to_f32(h1);
            }
        }
    }
    if (b) memcpy(pk + w_bytes, b, pr * 4);
    uint64_t off = mbo_add(&g_bos[bo], pk, w_bytes + b_bytes);
    rec_ent(tid, bo, off, (uint32_t)w_bytes, M3K_FMT_F16W32, pr, pc, w_bytes + b_bytes);
    free(pk);
    if (out_b) *out_b = b;
    return w;
}

static float *emit_q4(uint32_t tid, uint32_t bo, uint32_t r, uint32_t c) {
    float *w = malloc((size_t)r * c * sizeof(float));
    for (size_t i = 0; i < (size_t)r * c; i++) w[i] = randf(0.25f);
    uint64_t qb = (uint64_t)r * c / 2, smb = ((uint64_t)r * c / 32) * 4;
    uint8_t *pk = calloc(1, qb + smb);
    uint32_t *qd = (uint32_t *)pk, *smd = (uint32_t *)(pk + qb);
    uint32_t kb = c / 32;
    for (uint32_t nt = 0; nt < r / 32; nt++) {
        for (uint32_t b = 0; b < kb; b++) {
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t row = nt * 32 + l;
                float *src = w + (size_t)row * c + b * 32;
                float mn = src[0], mx = src[0];
                for (int i = 1; i < 32; i++) { if (src[i] < mn) mn = src[i]; if (src[i] > mx) mx = src[i]; }
                uint16_t hs = f32_to_f16((mx > mn) ? (mx - mn) / 15.0f : 0.0f);
                uint16_t hm = f32_to_f16(mn);
                float ds = f16_to_f32(hs), dm = f16_to_f32(hm), inv = ds > 0 ? 1.0f / ds : 0.0f;
                smd[(nt * kb + b) * 32 + l] = (uint32_t)hs | ((uint32_t)hm << 16);
                for (uint32_t sub = 0; sub < 4; sub++) {
                    uint32_t p = 0;
                    for (uint32_t u = 0; u < 8; u++) {
                        int q = (int)lrintf((src[sub * 8 + u] - dm) * inv);
                        if (q < 0) q = 0; else if (q > 15) q = 15;
                        p |= ((uint32_t)q << (u * 4));
                        src[sub * 8 + u] = (float)q * ds + dm;
                    }
                    qd[((nt * kb + b) * 4 + sub) * 32 + l] = p;
                }
            }
        }
    }
    uint64_t off = mbo_add(&g_bos[bo], pk, qb + smb);
    rec_ent(tid, bo, off, (uint32_t)qb, M3K_FMT_Q4W32, r, c, qb + smb);
    free(pk);
    return w;
}

static float *emit_q8(uint32_t tid, uint32_t bo, uint32_t r, uint32_t c) {
    float *w = malloc((size_t)r * c * sizeof(float));
    for (size_t i = 0; i < (size_t)r * c; i++) w[i] = randf(0.25f);
    uint64_t qb = (uint64_t)r * c, sb = ((uint64_t)r * c / 32) * 4;
    uint8_t *pk = calloc(1, qb + sb);
    uint32_t *qd = (uint32_t *)pk; float *sd = (float *)(pk + qb);
    uint32_t kb = c / 32;
    for (uint32_t nt = 0; nt < r / 32; nt++) {
        for (uint32_t b = 0; b < kb; b++) {
            for (uint32_t l = 0; l < 32; l++) {
                uint32_t row = nt * 32 + l;
                float *src = w + (size_t)row * c + b * 32;
                float am = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(src[i]); if (a > am) am = a; }
                float sc = am / 127.0f, inv = sc > 0 ? 1.0f / sc : 0.0f;
                sd[(nt * kb + b) * 32 + l] = sc;
                for (uint32_t sub = 0; sub < 8; sub++) {
                    uint32_t p = 0;
                    for (uint32_t u = 0; u < 4; u++) {
                        int q = (int)lrintf(src[sub * 4 + u] * inv);
                        if (q < -128) q = -128; else if (q > 127) q = 127;
                        p |= ((uint32_t)(q + 128) << (u * 8));
                        src[sub * 4 + u] = (float)q * sc;
                    }
                    qd[((nt * kb + b) * 8 + sub) * 32 + l] = p;
                }
            }
        }
    }
    uint64_t off = mbo_add(&g_bos[bo], pk, qb + sb);
    rec_ent(tid, bo, off, (uint32_t)qb, M3K_FMT_Q8W32, r, c, qb + sb);
    free(pk);
    return w;
}

static float *emit_f32(uint32_t tid, uint32_t bo, uint32_t r, uint32_t c, float center, float spread) {
    float *w = malloc((size_t)r * c * sizeof(float));
    for (size_t i = 0; i < (size_t)r * c; i++) w[i] = center + randf(spread);
    uint64_t off = mbo_add(&g_bos[bo], w, (uint64_t)r * c * 4);
    rec_ent(tid, bo, off, 0, M3K_FMT_F32, r, c, (uint64_t)r * c * 4);
    return w;
}

// ---- Exact FP64 Reference Helpers ----
static void ref_lin(const double *X, const float *W, const float *B, double *Y, int M, int N, int K, int add_res) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = B ? B[n] : 0.0;
            for (int k = 0; k < K; k++) acc += X[m * K + k] * (double)W[(size_t)n * K + k];
            Y[m * N + n] = add_res ? (Y[m * N + n] + acc) : acc;
        }
    }
}
static void ref_ln(const double *X, const float *WB, double *Y, int M, int D) {
    for (int m = 0; m < M; m++) {
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < D; i++) mean += X[m * D + i];
        mean /= D;
        for (int i = 0; i < D; i++) { double v = X[m * D + i] - mean; var += v * v; }
        double inv = 1.0 / sqrt(var / D + 1e-6);
        for (int i = 0; i < D; i++) Y[m * D + i] = (X[m * D + i] - mean) * inv * WB[i] + WB[D + i];
    }
}
static void ref_rms(const double *X, const float *W, double *Y, int M, int D) {
    for (int m = 0; m < M; m++) {
        double sq = 0.0;
        for (int i = 0; i < D; i++) sq += X[m * D + i] * X[m * D + i];
        double inv = 1.0 / sqrt(sq / D + 1e-6);
        for (int i = 0; i < D; i++) Y[m * D + i] = X[m * D + i] * inv * W[i];
    }
}

int main(int argc, char **argv) {
    const char *m3k_path = (argc > 1) ? argv[1] : "build/test_tiny.m3k";
    const char *gold_path = (argc > 2) ? argv[2] : "build/golden_tiny.bin";

    // 1. Emit all tiny weights into g_bos[0..4]
    float *vit_pe_b = NULL, *vit_pe_w = emit_f16(TID_VIT_PATCH_EMB, M3K_BO_VISION, T_VIT_H, T_VIT_PDIM, T_VIT_H, T_VIT_PPAD, 1, &vit_pe_b);
    float *vit_pos = emit_f32(TID_VIT_POS_EMB, M3K_BO_VISION, T_VIT_NP, T_VIT_H, 0.0f, 0.1f);
    float *sp_b = NULL, *sp_w = emit_f16(TID_SUBPATCH_POS, M3K_BO_VISION, 2 * T_VIT_H, 1536, 2 * T_VIT_H, 1536, 1, &sp_b);
    float *c_pb = emit_f32(TID_CONN_POS_BIAS, M3K_BO_VISION, T_CONN_POS, 2 * T_VIT_H, 0.0f, 0.1f);
    float *c_wqb, *c_wkb, *c_wvb;
    float *c_wq = emit_f16(TID_CONN_WQ, M3K_BO_VISION, T_VIT_H, 2 * T_VIT_H, T_VIT_H, 2 * T_VIT_H, 1, &c_wqb);
    float *c_wk = emit_f16(TID_CONN_WK, M3K_BO_VISION, T_VIT_H, 2 * T_VIT_H, T_VIT_H, 2 * T_VIT_H, 1, &c_wkb);
    float *c_wv = emit_f16(TID_CONN_WV, M3K_BO_VISION, T_VIT_H, 2 * T_VIT_H, T_VIT_H, 2 * T_VIT_H, 1, &c_wvb);
    float *c_w1 = emit_f16(TID_CONN_W1, M3K_BO_VISION, T_CONN_I, T_VIT_H, T_CONN_I, T_VIT_H, 0, NULL);
    float *c_w2 = emit_f16(TID_CONN_W2, M3K_BO_VISION, T_LLM_H, T_CONN_I, T_LLM_H, T_CONN_I, 0, NULL);
    float *c_w3 = emit_f16(TID_CONN_W3, M3K_BO_VISION, T_CONN_I, T_VIT_H, T_CONN_I, T_VIT_H, 0, NULL);

    float *v_aln[T_VIT_L], *v_fln[T_VIT_L];
    float *v_wq[T_VIT_L], *v_wqb[T_VIT_L], *v_wk[T_VIT_L], *v_wkb[T_VIT_L], *v_wv[T_VIT_L], *v_wvb[T_VIT_L];
    float *v_wo[T_VIT_L], *v_wob[T_VIT_L], *v_w1[T_VIT_L], *v_w1b[T_VIT_L], *v_w2[T_VIT_L], *v_w2b[T_VIT_L];
    for (int l = 0; l < T_VIT_L; l++) {
        uint32_t b = TID_VIT_BASE + (uint32_t)l * TID_VIT_STRIDE;
        v_aln[l] = emit_f32(b + VIT_SLOT_ATTN_LN, M3K_BO_VISION, 2, T_VIT_H, 0.5f, 0.2f);
        v_wq[l]  = emit_f16(b + VIT_SLOT_WQ, M3K_BO_VISION, T_VIT_H, T_VIT_H, T_VIT_H, T_VIT_H, 1, &v_wqb[l]);
        v_wk[l]  = emit_f16(b + VIT_SLOT_WK, M3K_BO_VISION, T_VIT_H, T_VIT_H, T_VIT_H, T_VIT_H, 1, &v_wkb[l]);
        v_wv[l]  = emit_f16(b + VIT_SLOT_WV, M3K_BO_VISION, T_VIT_H, T_VIT_H, T_VIT_H, T_VIT_H, 1, &v_wvb[l]);
        v_wo[l]  = emit_f16(b + VIT_SLOT_WO, M3K_BO_VISION, T_VIT_H, T_VIT_H, T_VIT_H, T_VIT_H, 1, &v_wob[l]);
        v_fln[l] = emit_f32(b + VIT_SLOT_FFN_LN, M3K_BO_VISION, 2, T_VIT_H, 0.5f, 0.2f);
        v_w1[l]  = emit_f16(b + VIT_SLOT_W1, M3K_BO_VISION, T_VIT_I, T_VIT_H, T_VIT_I, T_VIT_H, 1, &v_w1b[l]);
        v_w2[l]  = emit_f16(b + VIT_SLOT_W2, M3K_BO_VISION, T_VIT_H, T_VIT_I, T_VIT_H, T_VIT_I, 1, &v_w2b[l]);
    }

    float *l_an[T_LLM_L], *l_ap[T_LLM_L], *l_qkn[T_LLM_L], *l_ao[T_LLM_L], *l_fn[T_LLM_L], *l_fp[T_LLM_L], *l_fo[T_LLM_L];
    uint32_t qkv_d = (T_LLM_NQ + 2 * T_LLM_NKV) * T_LLM_HD;
    for (int l = 0; l < T_LLM_L; l++) {
        uint32_t bo = (l < T_SPLIT) ? M3K_BO_LLM_A : M3K_BO_LLM_B;
        uint32_t b = TID_LLM_BASE + (uint32_t)l * TID_LLM_STRIDE;
        l_an[l]  = emit_f32(b + LLM_SLOT_ATTN_NORM, bo, 1, T_LLM_H, 1.0f, 0.1f);
        l_ap[l]  = emit_q4(b + LLM_SLOT_ATT_PROJ, bo, qkv_d, T_LLM_H);
        l_qkn[l] = emit_f32(b + LLM_SLOT_QK_NORM, bo, 2, T_LLM_HD, 1.0f, 0.1f);
        l_ao[l]  = emit_q4(b + LLM_SLOT_ATTN_OUT, bo, T_LLM_H, T_LLM_NQ * T_LLM_HD);
        l_fn[l]  = emit_f32(b + LLM_SLOT_FF_NORM, bo, 1, T_LLM_H, 1.0f, 0.1f);
        l_fp[l]  = emit_q4(b + LLM_SLOT_FF_PROJ, bo, 2 * T_LLM_I, T_LLM_H);
        l_fo[l]  = emit_q4(b + LLM_SLOT_FF_OUT, bo, T_LLM_H, T_LLM_I);
    }

    float *ln_f = emit_f32(TID_LLM_LNF, M3K_BO_LMHEAD, 1, T_LLM_H, 1.0f, 0.1f);
    float *lm_h = emit_q8(TID_LM_HEAD, M3K_BO_LMHEAD, T_VOCAB, T_LLM_H);

    // Host-RAM WTE Q8_ROW
    float *wte_deq = malloc((size_t)T_VOCAB * T_LLM_H * sizeof(float));
    {
        int8_t *qr = malloc((size_t)T_VOCAB * T_LLM_H);
        float  *sr = malloc((size_t)T_VOCAB * 4);
        for (int v = 0; v < T_VOCAB; v++) {
            float raw[T_LLM_H], am = 0.0f;
            for (int c = 0; c < T_LLM_H; c++) { raw[c] = randf(0.5f); float a = fabsf(raw[c]); if (a > am) am = a; }
            float sc = am / 127.0f, inv = sc > 0 ? 1.0f / sc : 0.0f;
            sr[v] = sc;
            for (int c = 0; c < T_LLM_H; c++) {
                int q = (int)lrintf(raw[c] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qr[v * T_LLM_H + c] = (int8_t)q;
                wte_deq[v * T_LLM_H + c] = (float)q * sc;
            }
        }
        uint64_t qb = (uint64_t)T_VOCAB * T_LLM_H;
        uint8_t *tmp = malloc(qb + T_VOCAB * 4);
        memcpy(tmp, qr, qb); memcpy(tmp + qb, sr, T_VOCAB * 4);
        uint64_t off = mbo_add(&g_bos[M3K_BO_WTE], tmp, qb + T_VOCAB * 4);
        rec_ent(TID_WTE, M3K_BO_WTE, off, (uint32_t)qb, M3K_FMT_Q8ROW, T_VOCAB, T_LLM_H, qb + T_VOCAB * 4);
        free(tmp); free(qr); free(sr);
    }

    // Write test_tiny.m3k
    M3kHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = M3K_MAGIC; hdr.version = M3K_VERSION;
    hdr.vit_layers = T_VIT_L; hdr.vit_hidden = T_VIT_H; hdr.vit_heads = T_VIT_HEADS; hdr.vit_head_dim = T_VIT_HD;
    hdr.vit_inter = T_VIT_I; hdr.vit_inter_pad = T_VIT_I; hdr.vit_patch_size = T_VIT_PS; hdr.vit_grid = T_VIT_GRID;
    hdr.vit_patch_dim_pad = T_VIT_PPAD; hdr.vit_feat_layer0 = 1; hdr.vit_feat_layer1 = 0;
    hdr.conn_heads = T_CONN_HEADS; hdr.conn_head_dim = T_CONN_HD; hdr.conn_inter = T_CONN_I; hdr.conn_num_pool_pos = T_CONN_POS;
    hdr.llm_layers = T_LLM_L; hdr.llm_hidden = T_LLM_H; hdr.llm_inter = T_LLM_I;
    hdr.llm_nq = T_LLM_NQ; hdr.llm_nkv = T_LLM_NKV; hdr.llm_head_dim = T_LLM_HD;
    hdr.vocab_size = T_VOCAB; hdr.max_pos = T_MAX_POS;
    hdr.rope_theta_bits = f32_bits(1000000.0f); hdr.rms_eps_bits = f32_bits(1e-6f);
    hdr.ln_eps_bits = f32_bits(1e-6f); hdr.ptr_rope_bits = f32_bits(50000.0f);
    hdr.eos_id = T_EOS; hdr.pad_id = T_PAD;
    hdr.img_patch_id = T_IM_PATCH; hdr.img_low_id = T_IM_LOW; hdr.img_col_id = T_IM_COL;
    hdr.img_start_id = T_IM_START; hdr.low_start_id = T_LOW_START; hdr.img_end_id = T_IM_END;
    hdr.frame_start_id = T_FRAME_START; hdr.frame_end_id = T_FRAME_END;
    hdr.pt_patch_id = T_PT_PATCH; hdr.pt_sub_id = T_PT_SUB; hdr.pt_loc_id = T_PT_LOC;
    hdr.seg_mask_id = T_SEG_MASK; hdr.center_patch_id = T_CENTER; hdr.corr_patch_id = T_CORR;
    hdr.llm_split_layer = T_SPLIT; hdr.num_tensors = g_nents; hdr.tensor_table_off = 4096;

    uint64_t fcur = (4096 + (uint64_t)g_nents * sizeof(M3kTensorEntry) + 4095ull) & ~4095ull;
    for (int i = 0; i < 5; i++) {
        hdr.bo_file_off[i] = fcur;
        hdr.bo_byte_len[i] = (g_bos[i].len + 4095ull) & ~4095ull;
        fcur += hdr.bo_byte_len[i];
    }
    FILE *fm = fopen(m3k_path, "wb");
    assert(fm);
    fwrite(&hdr, 1, sizeof(hdr), fm);
    fwrite(g_ents, sizeof(M3kTensorEntry), g_nents, fm);
    for (int i = 0; i < 5; i++) {
        fseeko(fm, (off_t)hdr.bo_file_off[i], SEEK_SET);
        fwrite(g_bos[i].buf, 1, (size_t)g_bos[i].len, fm);
        uint64_t pad = hdr.bo_byte_len[i] - g_bos[i].len;
        if (pad) { uint8_t *z = calloc(1, pad); fwrite(z, 1, pad, fm); free(z); }
    }
    fclose(fm);

    // 2. Run Exact FP64 Reference Forward Pass on 1 synthetic crop (16 patches -> 4 pooled image tokens!)
    // Prompt: [10, 20, LOW_START, IM_LOW, IM_LOW, IM_LOW, IM_LOW, IM_END, 30, 40] (10 tokens, vision span [2..7])
    const int N_CROPS = 1, N_IMG_TOK = 4, PROMPT_LEN = 10;
    uint32_t prompt[10] = {10, 20, T_LOW_START, T_IM_LOW, T_IM_LOW, T_IM_LOW, T_IM_LOW, T_IM_END, 30, 40};
    int32_t token_pooling[4][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}, {10, 11, 14, -1}}; // test 1 padded slot!
    int32_t patch_pos[16][3];
    for (int i = 0; i < 16; i++) { patch_pos[i][0] = 0; patch_pos[i][1] = i / 4; patch_pos[i][2] = i % 4; }
    float pixels[16 * T_VIT_PPAD];
    memset(pixels, 0, sizeof(pixels));
    for (int p = 0; p < 16; p++)
        for (int j = 0; j < T_VIT_PDIM; j++) pixels[p * T_VIT_PPAD + j] = randf(1.0f);

    // 2a. ViT Forward
    double *vx = calloc(T_VIT_NP * T_VIT_H, sizeof(double));
    double *vh0 = calloc(T_VIT_NP * T_VIT_H, sizeof(double));
    double *vh1 = calloc(T_VIT_NP * T_VIT_H, sizeof(double));
    double *pxd = calloc(T_VIT_NP * T_VIT_PPAD, sizeof(double));
    for (int i = 0; i < T_VIT_NP * T_VIT_PPAD; i++) pxd[i] = pixels[i];
    ref_lin(pxd, vit_pe_w, vit_pe_b, vx, T_VIT_NP, T_VIT_H, T_VIT_PPAD, 0);
    for (int i = 0; i < T_VIT_NP * T_VIT_H; i++) vx[i] += vit_pos[i];

    for (int l = 0; l < T_VIT_L; l++) {
        double xn[T_VIT_NP * T_VIT_H], q[T_VIT_NP * T_VIT_H], k[T_VIT_NP * T_VIT_H], v[T_VIT_NP * T_VIT_H], ao[T_VIT_NP * T_VIT_H];
        ref_ln(vx, v_aln[l], xn, T_VIT_NP, T_VIT_H);
        ref_lin(xn, v_wq[l], v_wqb[l], q, T_VIT_NP, T_VIT_H, T_VIT_H, 0);
        ref_lin(xn, v_wk[l], v_wkb[l], k, T_VIT_NP, T_VIT_H, T_VIT_H, 0);
        ref_lin(xn, v_wv[l], v_wvb[l], v, T_VIT_NP, T_VIT_H, T_VIT_H, 0);
        for (int qi = 0; qi < T_VIT_NP; qi++) {
            for (int h = 0; h < T_VIT_HEADS; h++) {
                double sc[T_VIT_NP], sm = -1e30, ss = 0.0;
                for (int t = 0; t < T_VIT_NP; t++) {
                    double dot = 0.0;
                    for (int j = 0; j < T_VIT_HD; j++) dot += q[(qi * T_VIT_HEADS + h) * T_VIT_HD + j] * k[(t * T_VIT_HEADS + h) * T_VIT_HD + j];
                    sc[t] = dot / sqrt((double)T_VIT_HD);
                    if (sc[t] > sm) sm = sc[t];
                }
                for (int t = 0; t < T_VIT_NP; t++) { sc[t] = exp(sc[t] - sm); ss += sc[t]; }
                for (int j = 0; j < T_VIT_HD; j++) {
                    double a = 0.0;
                    for (int t = 0; t < T_VIT_NP; t++) a += (sc[t] / ss) * v[(t * T_VIT_HEADS + h) * T_VIT_HD + j];
                    ao[(qi * T_VIT_HEADS + h) * T_VIT_HD + j] = a;
                }
            }
        }
        ref_lin(ao, v_wo[l], v_wob[l], vx, T_VIT_NP, T_VIT_H, T_VIT_H, 1);
        double fn[T_VIT_NP * T_VIT_H], h1[T_VIT_NP * T_VIT_I];
        ref_ln(vx, v_fln[l], fn, T_VIT_NP, T_VIT_H);
        ref_lin(fn, v_w1[l], v_w1b[l], h1, T_VIT_NP, T_VIT_I, T_VIT_H, 0);
        for (int i = 0; i < T_VIT_NP * T_VIT_I; i++) {
            double x = h1[i];
            h1[i] = 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
        }
        ref_lin(h1, v_w2[l], v_w2b[l], vx, T_VIT_NP, T_VIT_H, T_VIT_I, 1);
        memcpy(l == 0 ? vh0 : vh1, vx, T_VIT_NP * T_VIT_H * sizeof(double));
    }

    // 2b. Concat layers [1, 0] + subpatch_pos_embed (interleaved [sin, cos])
    const int DVIT = 2 * T_VIT_H;
    double *feats = calloc(T_VIT_NP * DVIT, sizeof(double));
    double *sinin = calloc(T_VIT_NP * 1536, sizeof(double));
    for (int p = 0; p < T_VIT_NP; p++) {
        for (int j = 0; j < T_VIT_H; j++) {
            feats[p * DVIT + j] = vh1[p * T_VIT_H + j];
            feats[p * DVIT + T_VIT_H + j] = vh0[p * T_VIT_H + j];
        }
        for (int ax = 0; ax < 3; ax++) {
            for (int k = 0; k < 256; k++) {
                double div = exp((double)(2 * k) * (-log(10000.0) / 512.0));
                double ang = (double)patch_pos[p][ax] * div;
                sinin[p * 1536 + ax * 512 + 2 * k + 0] = sin(ang);
                sinin[p * 1536 + ax * 512 + 2 * k + 1] = cos(ang);
            }
        }
    }
    ref_lin(sinin, sp_w, sp_b, feats, T_VIT_NP, DVIT, 1536, 1);

    // 2c. Connector: gather + add pos_bias BEFORE mean query!
    double *to_pool = calloc(N_IMG_TOK * 4 * DVIT, sizeof(double));
    double *query   = calloc(N_IMG_TOK * DVIT, sizeof(double));
    for (int t = 0; t < N_IMG_TOK; t++) {
        int vc = 0;
        for (int s = 0; s < 4; s++) {
            int pi = token_pooling[t][s];
            if (pi >= 0) vc++;
            for (int j = 0; j < DVIT; j++) {
                double val = (pi >= 0 ? feats[pi * DVIT + j] : 0.0) + (double)c_pb[s * DVIT + j];
                to_pool[(t * 4 + s) * DVIT + j] = val;
                query[t * DVIT + j] += val;
            }
        }
        double denom = vc > 0 ? (double)vc : 1.0;
        for (int j = 0; j < DVIT; j++) query[t * DVIT + j] /= denom;
    }
    double *cq = calloc(N_IMG_TOK * T_VIT_H, sizeof(double));
    double *ck = calloc(N_IMG_TOK * 4 * T_VIT_H, sizeof(double));
    double *cv = calloc(N_IMG_TOK * 4 * T_VIT_H, sizeof(double));
    ref_lin(query, c_wq, c_wqb, cq, N_IMG_TOK, T_VIT_H, DVIT, 0);
    ref_lin(to_pool, c_wk, c_wkb, ck, N_IMG_TOK * 4, T_VIT_H, DVIT, 0);
    ref_lin(to_pool, c_wv, c_wvb, cv, N_IMG_TOK * 4, T_VIT_H, DVIT, 0);
    double *pooled = calloc(N_IMG_TOK * T_VIT_H, sizeof(double));
    for (int t = 0; t < N_IMG_TOK; t++) {
        for (int h = 0; h < T_CONN_HEADS; h++) {
            double sc[4], sm = -1e30, ss = 0.0;
            for (int s = 0; s < 4; s++) {
                if (token_pooling[t][s] < 0) continue;
                double dot = 0.0;
                for (int j = 0; j < T_CONN_HD; j++)
                    dot += cq[(t * T_CONN_HEADS + h) * T_CONN_HD + j] * ck[((t * 4 + s) * T_CONN_HEADS + h) * T_CONN_HD + j];
                sc[s] = dot / sqrt((double)T_CONN_HD);
                if (sc[s] > sm) sm = sc[s];
            }
            for (int s = 0; s < 4; s++) if (token_pooling[t][s] >= 0) { sc[s] = exp(sc[s] - sm); ss += sc[s]; }
            for (int j = 0; j < T_CONN_HD; j++) {
                double a = 0.0;
                for (int s = 0; s < 4; s++) if (token_pooling[t][s] >= 0) a += (sc[s] / ss) * cv[((t * 4 + s) * T_CONN_HEADS + h) * T_CONN_HD + j];
                pooled[(t * T_CONN_HEADS + h) * T_CONN_HD + j] = a;
            }
        }
    }
    double *p1 = calloc(N_IMG_TOK * T_CONN_I, sizeof(double));
    double *p3 = calloc(N_IMG_TOK * T_CONN_I, sizeof(double));
    double *img_feats = calloc(N_IMG_TOK * T_LLM_H, sizeof(double));
    ref_lin(pooled, c_w1, NULL, p1, N_IMG_TOK, T_CONN_I, T_VIT_H, 0);
    ref_lin(pooled, c_w3, NULL, p3, N_IMG_TOK, T_CONN_I, T_VIT_H, 0);
    for (int i = 0; i < N_IMG_TOK * T_CONN_I; i++) p1[i] = (p1[i] / (1.0 + exp(-p1[i]))) * p3[i];
    ref_lin(p1, c_w2, NULL, img_feats, N_IMG_TOK, T_LLM_H, T_CONN_I, 0);

    // 2d. Qwen3 Prefill + 5 Greedy Decode Steps (with exact KV cache & hybrid vision mask!)
    double *K_cache = calloc(T_LLM_L * T_MAX_POS * T_LLM_NKV * T_LLM_HD, sizeof(double));
    double *V_cache = calloc(T_LLM_L * T_MAX_POS * T_LLM_NKV * T_LLM_HD, sizeof(double));
    uint32_t max_kv[10] = {0, 1, 7, 7, 7, 7, 7, 7, 8, 9}; // vision span [2..7] bidirectional!
    double *x = calloc(PROMPT_LEN * T_LLM_H, sizeof(double));
    int img_cursor = 0;
    for (int t = 0; t < PROMPT_LEN; t++) {
        uint32_t id = prompt[t];
        if (id == T_IM_PATCH || id == T_IM_LOW) {
            memcpy(x + t * T_LLM_H, img_feats + img_cursor * T_LLM_H, T_LLM_H * sizeof(double));
            img_cursor++;
        } else {
            for (int c = 0; c < T_LLM_H; c++) x[t * T_LLM_H + c] = wte_deq[id * T_LLM_H + c];
        }
    }
    assert(img_cursor == N_IMG_TOK);

    double *first_logits = calloc(T_VOCAB, sizeof(double));
    uint32_t gen_tokens[5] = {0};

    for (int step = 0; step < 5; step++) {
        int M = (step == 0) ? PROMPT_LEN : 1;
        int pos0 = (step == 0) ? 0 : (PROMPT_LEN + step - 1);
        if (step > 0) {
            uint32_t tid = gen_tokens[step - 1];
            for (int c = 0; c < T_LLM_H; c++) x[c] = wte_deq[tid * T_LLM_H + c];
        }
        for (int l = 0; l < T_LLM_L; l++) {
            double xn[PROMPT_LEN * T_LLM_H], qkv[PROMPT_LEN * 256], ao[PROMPT_LEN * T_LLM_H];
            ref_rms(x, l_an[l], xn, M, T_LLM_H);
            ref_lin(xn, l_ap[l], NULL, qkv, M, (int)qkv_d, T_LLM_H, 0);
            // QK-norm + split-half RoPE + KV cache
            for (int m = 0; m < M; m++) {
                int pos = pos0 + m;
                for (int h = 0; h < T_LLM_NQ + 2 * T_LLM_NKV; h++) {
                    double *ptr = qkv + (m * (T_LLM_NQ + 2 * T_LLM_NKV) + h) * T_LLM_HD;
                    if (h < T_LLM_NQ + T_LLM_NKV) {
                        const float *nw = (h < T_LLM_NQ) ? l_qkn[l] : (l_qkn[l] + T_LLM_HD);
                        double sq = 0.0;
                        for (int j = 0; j < T_LLM_HD; j++) sq += ptr[j] * ptr[j];
                        double inv = 1.0 / sqrt(sq / T_LLM_HD + 1e-6);
                        for (int j = 0; j < T_LLM_HD / 2; j++) {
                            double a = ptr[j] * inv * nw[j];
                            double b = ptr[j + T_LLM_HD / 2] * inv * nw[j + T_LLM_HD / 2];
                            double ang = (double)pos / pow(1000000.0, (double)(2 * j) / (double)T_LLM_HD);
                            double cs = cos(ang), sn = sin(ang);
                            ptr[j] = a * cs - b * sn;
                            ptr[j + T_LLM_HD / 2] = b * cs + a * sn;
                        }
                        if (h >= T_LLM_NQ) {
                            int kh = h - T_LLM_NQ;
                            memcpy(K_cache + ((l * T_MAX_POS + pos) * T_LLM_NKV + kh) * T_LLM_HD, ptr, T_LLM_HD * sizeof(double));
                        }
                    } else {
                        int vh = h - T_LLM_NQ - T_LLM_NKV;
                        memcpy(V_cache + ((l * T_MAX_POS + pos) * T_LLM_NKV + vh) * T_LLM_HD, ptr, T_LLM_HD * sizeof(double));
                    }
                }
            }
            // GQA Attention
            for (int m = 0; m < M; m++) {
                int lim = (step == 0) ? ((int)max_kv[m] + 1) : (pos0 + 1);
                for (int h = 0; h < T_LLM_NQ; h++) {
                    int kh = h / (T_LLM_NQ / T_LLM_NKV);
                    double *qp = qkv + (m * (T_LLM_NQ + 2 * T_LLM_NKV) + h) * T_LLM_HD;
                    double sc[T_MAX_POS], sm = -1e30, ss = 0.0;
                    for (int t = 0; t < lim; t++) {
                        double *kp = K_cache + ((l * T_MAX_POS + t) * T_LLM_NKV + kh) * T_LLM_HD;
                        double dot = 0.0;
                        for (int j = 0; j < T_LLM_HD; j++) dot += qp[j] * kp[j];
                        sc[t] = dot / sqrt((double)T_LLM_HD);
                        if (sc[t] > sm) sm = sc[t];
                    }
                    for (int t = 0; t < lim; t++) { sc[t] = exp(sc[t] - sm); ss += sc[t]; }
                    for (int j = 0; j < T_LLM_HD; j++) {
                        double a = 0.0;
                        for (int t = 0; t < lim; t++)
                            a += (sc[t] / ss) * V_cache[((l * T_MAX_POS + t) * T_LLM_NKV + kh) * T_LLM_HD + j];
                        ao[(m * T_LLM_NQ + h) * T_LLM_HD + j] = a;
                    }
                }
            }
            ref_lin(ao, l_ao[l], NULL, x, M, T_LLM_H, T_LLM_NQ * T_LLM_HD, 1);
            // FFN: [h, gate] -> silu(gate) * h
            double fn[PROMPT_LEN * T_LLM_H], ff[PROMPT_LEN * 2 * T_LLM_I], act[PROMPT_LEN * T_LLM_I];
            ref_rms(x, l_fn[l], fn, M, T_LLM_H);
            ref_lin(fn, l_fp[l], NULL, ff, M, 2 * T_LLM_I, T_LLM_H, 0);
            for (int m = 0; m < M; m++) {
                for (int c = 0; c < T_LLM_I; c++) {
                    double h = ff[m * 2 * T_LLM_I + c];
                    double g = ff[m * 2 * T_LLM_I + T_LLM_I + c];
                    act[m * T_LLM_I + c] = (g / (1.0 + exp(-g))) * h;
                }
            }
            ref_lin(act, l_fo[l], NULL, x, M, T_LLM_H, T_LLM_I, 1);
        }
        double last_n[T_LLM_H], logits[T_VOCAB];
        ref_rms(x + (M - 1) * T_LLM_H, ln_f, last_n, 1, T_LLM_H);
        ref_lin(last_n, lm_h, NULL, logits, 1, T_VOCAB, T_LLM_H, 0);
        if (step == 0) memcpy(first_logits, logits, T_VOCAB * sizeof(double));
        double bv = -1e30; uint32_t bi = 0;
        for (uint32_t v = 0; v < T_VOCAB; v++) {
            if (v >= T_PT_PATCH && v <= T_CORR) continue; // Phase 1 grounding mask!
            if (logits[v] > bv) { bv = logits[v]; bi = v; }
        }
        gen_tokens[step] = bi;
    }

    // Write golden_tiny.bin
    FILE *fg = fopen(gold_path, "wb");
    assert(fg);
    uint32_t meta[4] = {N_CROPS, N_IMG_TOK, PROMPT_LEN, 5};
    fwrite(meta, 4, 4, fg);
    fwrite(prompt, 4, PROMPT_LEN, fg);
    fwrite(max_kv, 4, PROMPT_LEN, fg);
    fwrite(token_pooling, 4, 16, fg);
    fwrite(patch_pos, 4, 48, fg);
    fwrite(pixels, 4, 16 * T_VIT_PPAD, fg);
    float img_f32[N_IMG_TOK * T_LLM_H];
    for (int i = 0; i < N_IMG_TOK * T_LLM_H; i++) img_f32[i] = (float)img_feats[i];
    fwrite(img_f32, 4, N_IMG_TOK * T_LLM_H, fg);
    float log_f32[T_VOCAB];
    for (int i = 0; i < T_VOCAB; i++) log_f32[i] = (float)first_logits[i];
    fwrite(log_f32, 4, T_VOCAB, fg);
    fwrite(gen_tokens, 4, 5, fg);
    fclose(fg);

    printf("GENERATED %s (%u tensors) + %s | golden tokens = [%u, %u, %u, %u, %u]\n",
           m3k_path, g_nents, gold_path,
           gen_tokens[0], gen_tokens[1], gen_tokens[2], gen_tokens[3], gen_tokens[4]);
    return 0;
}
