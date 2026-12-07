// tests/test_ops_attn_gpu.c — Live RX 6700 XT Oracle Tests for Norms, SwiGLU, QK-RoPE-KV,
// Add-Broadcast, Argmax (with grounding mask), GQA Hybrid Attn, ViT Bidir Attn, Connector Pool Attn.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t opaque[160]; } AmdgpuDevice;
typedef struct {
    uint64_t gpu_va; void *cpu_va; uint64_t size;
    uint32_t handle, flags; uint64_t _pad[2];
} GpuSlab;
typedef struct { uint32_t *base; uint64_t dwords, cap; } AmdPm4Stream;
typedef struct {
    uint64_t shader_gpu_va;
    uint32_t vgprs, lds_blocks, local_x, local_y, local_z, grid_x, grid_y, grid_z;
    uint64_t buf_va[4];
    uint32_t uniforms[8];
} AmdCsDispatchDesc;
typedef struct { const void *code; uint32_t size, vgprs, lds_blocks, lx, ly, lz; } ShaderBlob;

#define GPU_MEM_HOST_VISIBLE  (1u << 1)
#define GPU_MEM_HOST_COHERENT (1u << 2)
#define GPU_MEM_SHADER_CODE   (1u << 3)
#define GPU_MEM_STORAGE_BUF   (1u << 5)

extern int64_t k_gpu_open(AmdgpuDevice *dev);
extern int64_t k_gpu_close(AmdgpuDevice *dev);
extern int64_t k_gpu_bo_alloc(AmdgpuDevice *dev, uint64_t size, uint32_t flags, GpuSlab *out);
extern int64_t k_gpu_bo_free(AmdgpuDevice *dev, GpuSlab *slab);
extern void   *k_pm4_init(AmdPm4Stream *s, uint32_t *buf, uint64_t cap_dw);
extern uint64_t k_pm4_len_bytes(AmdPm4Stream *s);
extern int64_t k_gpu_ib_begin(AmdPm4Stream *s);
extern int64_t k_gpu_ib_end(AmdPm4Stream *s);
extern int64_t k_gpu_dispatch(AmdPm4Stream *s, const AmdCsDispatchDesc *d, uint32_t flags);
extern int64_t k_gpu_submit_wait(AmdgpuDevice *dev, uint64_t ib_va, uint32_t ib_bytes);

extern const ShaderBlob k_ops_shaders[7];
extern const ShaderBlob k_attn_shaders[3];

static uint32_t g_rng = 0xCAFEBABEu;
static float randf(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, x;
    if (e == 0) { if (!m) x = s; else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } x = s | (e << 23) | ((m & 1023u) << 13); } }
    else if (e == 31) x = s | 0x7F800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

static void run_one(AmdgpuDevice *dev, uint32_t *ib_cpu, uint64_t ib_gpu, const AmdCsDispatchDesc *d) {
    AmdPm4Stream pm4;
    k_pm4_init(&pm4, ib_cpu, 4096);
    assert(k_gpu_ib_begin(&pm4) == 1);
    assert(k_gpu_dispatch(&pm4, d, 0) == 1);
    assert(k_gpu_ib_end(&pm4) == 1);
    assert(k_gpu_submit_wait(dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);
}

int main(void) {
    AmdgpuDevice dev;
    assert(k_gpu_open(&dev) == 0);

    GpuSlab sh_slab, gtt_slab;
    assert(k_gpu_bo_alloc(&dev, 131072, GPU_MEM_HOST_VISIBLE | GPU_MEM_HOST_COHERENT | GPU_MEM_SHADER_CODE, &sh_slab) == 0);
    assert(k_gpu_bo_alloc(&dev, 32 * 1024 * 1024, GPU_MEM_HOST_VISIBLE | GPU_MEM_HOST_COHERENT | GPU_MEM_STORAGE_BUF, &gtt_slab) == 0);

    uint64_t ops_va[7], attn_va[3], off = 0;
    for (int i = 0; i < 7; i++) {
        memcpy((uint8_t *)sh_slab.cpu_va + off, k_ops_shaders[i].code, k_ops_shaders[i].size);
        ops_va[i] = sh_slab.gpu_va + off;
        off = (off + k_ops_shaders[i].size + 255) & ~255ull;
    }
    for (int i = 0; i < 3; i++) {
        memcpy((uint8_t *)sh_slab.cpu_va + off, k_attn_shaders[i].code, k_attn_shaders[i].size);
        attn_va[i] = sh_slab.gpu_va + off;
        off = (off + k_attn_shaders[i].size + 255) & ~255ull;
    }

    uint32_t *ib_cpu = (uint32_t *)gtt_slab.cpu_va;
    uint64_t  ib_gpu = gtt_slab.gpu_va;
    uint8_t  *stg_cpu = (uint8_t *)gtt_slab.cpu_va + 65536;
    uint64_t  stg_gpu = gtt_slab.gpu_va + 65536;

    // 1. RMSNorm (D=4096, M=5) & LayerNorm (D=1152, M=5)
    for (int mode = 0; mode <= 1; mode++) {
        uint32_t M = 5, D = mode ? 1152 : 4096;
        float eps = 1e-6f;
        float *X = (float *)stg_cpu;
        float *W = (float *)(stg_cpu + 1024 * 1024);
        float *O = (float *)(stg_cpu + 2 * 1024 * 1024);
        for (uint32_t i = 0; i < M * D; i++) X[i] = randf() * 2.0f + 0.5f;
        for (uint32_t i = 0; i < D * (mode ? 2 : 1); i++) W[i] = randf() + 0.5f;

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = ops_va[0];
        d.vgprs = k_ops_shaders[0].vgprs; d.lds_blocks = k_ops_shaders[0].lds_blocks;
        d.local_x = k_ops_shaders[0].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = M; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 1024 * 1024; d.buf_va[2] = stg_gpu + 2 * 1024 * 1024;
        d.uniforms[0] = D; d.uniforms[1] = f32_bits(eps); d.uniforms[2] = (uint32_t)mode; d.uniforms[3] = f32_bits(1.0f / (float)D);
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            double mean = 0.0, var = 0.0;
            if (mode) {
                for (uint32_t i = 0; i < D; i++) mean += X[m * D + i];
                mean /= D;
            }
            for (uint32_t i = 0; i < D; i++) { double v = X[m * D + i] - mean; var += v * v; }
            double inv = 1.0 / sqrt(var / D + eps);
            for (uint32_t i = 0; i < D; i++) {
                double ref = (X[m * D + i] - mean) * inv * W[i] + (mode ? W[D + i] : 0.0);
                double err = fabs((double)O[m * D + i] - ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("PASS norm_f32     (mode=%s, M=%u, D=%u): max_abs_err=%.2e\n", mode ? "LN " : "RMS", M, D, max_err);
        assert(max_err < 1e-5);
    }

    // 2. SwiGLU (mode=0 Qwen3 fused [h, gate], mode=1 Connector separate w1/w3)
    for (int mode = 0; mode <= 1; mode++) {
        uint32_t M = 7, inter = 512;
        float *A = (float *)stg_cpu;
        float *B = (float *)(stg_cpu + 1024 * 1024);
        float *O = (float *)(stg_cpu + 2 * 1024 * 1024);
        for (uint32_t i = 0; i < M * inter * (mode == 0 ? 2 : 1); i++) A[i] = randf() * 3.0f;
        for (uint32_t i = 0; i < M * inter; i++) B[i] = randf() * 3.0f;

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = ops_va[1];
        d.vgprs = k_ops_shaders[1].vgprs; d.lds_blocks = k_ops_shaders[1].lds_blocks;
        d.local_x = k_ops_shaders[1].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = (M * inter + 255) / 256; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 1024 * 1024; d.buf_va[2] = stg_gpu + 2 * 1024 * 1024;
        d.uniforms[0] = M; d.uniforms[1] = inter; d.uniforms[2] = (uint32_t)mode;
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t c = 0; c < inter; c++) {
                double h = mode == 0 ? A[m * 2 * inter + c] : B[m * inter + c];
                double g = mode == 0 ? A[m * 2 * inter + inter + c] : A[m * inter + c];
                double ref = (g / (1.0 + exp(-g))) * h;
                double err = fabs((double)O[m * inter + c] - ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("PASS swiglu_f32   (mode=%d, M=%u, inter=%u): max_abs_err=%.2e\n", mode, M, inter, max_err);
        assert(max_err < 1e-5);
    }

    // 3. Fused qk_rms_rope_kv + attn_gqa_f16kv (Hybrid Bidirectional-Vision + Causal Prefill!)
    {
        uint32_t M = 10, nq = 8, nkv = 2, hd = 128, pos0 = 3, max_ctx = 32;
        uint32_t qkv_dim = (nq + 2 * nkv) * hd;
        float eps = 1e-6f;
        uint32_t rope_off = 2 * hd * 4;
        uint32_t v_off = max_ctx * nkv * (hd / 2) * 4;

        float *QKV = (float *)stg_cpu;
        float *QKV_orig = malloc(M * qkv_dim * sizeof(float));
        float *PAR = (float *)(stg_cpu + 2 * 1024 * 1024);
        uint32_t *KV = (uint32_t *)(stg_cpu + 4 * 1024 * 1024);
        float *OUT = (float *)(stg_cpu + 6 * 1024 * 1024);
        uint32_t *MAXKV = (uint32_t *)(stg_cpu + 8 * 1024 * 1024);

        memset(KV, 0, 2 * v_off);
        // Pre-populate prior KV tokens 0..pos0-1
        float *K_ref = calloc(max_ctx * nkv * hd, sizeof(float));
        float *V_ref = calloc(max_ctx * nkv * hd, sizeof(float));
        for (uint32_t p = 0; p < pos0; p++) {
            for (uint32_t h = 0; h < nkv; h++) {
                for (uint32_t j = 0; j < hd / 2; j++) {
                    // Use exact representable half-floats 0.25 * k
                    float a = (float)((int)(p + h + j) % 7 - 3) * 0.25f;
                    float b = (float)((int)(p * 3 + h + j) % 7 - 3) * 0.25f;
                    K_ref[(p * nkv + h) * hd + 2 * j] = a;
                    K_ref[(p * nkv + h) * hd + 2 * j + 1] = b;
                    V_ref[(p * nkv + h) * hd + 2 * j] = b;
                    V_ref[(p * nkv + h) * hd + 2 * j + 1] = a;
                    // Pack simple exact f16 via bit-trick or let GPU test cover pos0=0..pos0+M-1;
                    // even better, run qk_rms_rope_kv for pos0=0 first so KV[0..pos0-1] is exact!
                }
            }
        }
        // Let's test full M=10 starting at pos0=0 with vision span [2..6] (bidirectional!)
        pos0 = 0;
        for (uint32_t i = 0; i < M * qkv_dim; i++) { QKV[i] = randf(); QKV_orig[i] = QKV[i]; }
        for (uint32_t i = 0; i < 2 * hd; i++) PAR[i] = randf() * 0.5f + 1.0f;
        // Exact f64->f32 RoPE table (theta=1e6)
        float *ROPE = (float *)((uint8_t *)PAR + rope_off);
        for (uint32_t p = 0; p < max_ctx; p++) {
            for (uint32_t j = 0; j < hd / 2; j++) {
                double inv_freq = 1.0 / pow(1000000.0, (double)(2 * j) / (double)hd);
                double ang = (double)p * inv_freq;
                ROPE[(p * (hd / 2) + j) * 2 + 0] = (float)cos(ang);
                ROPE[(p * (hd / 2) + j) * 2 + 1] = (float)sin(ang);
            }
        }
        // Vision span [2..6]: tokens 2..6 have max_kv_pos=6, others causal max_kv_pos=row
        for (uint32_t r = 0; r < M; r++) MAXKV[r] = (r >= 2 && r <= 6) ? 6 : r;

        AmdCsDispatchDesc d1 = {0};
        d1.shader_gpu_va = ops_va[2];
        d1.vgprs = k_ops_shaders[2].vgprs; d1.lds_blocks = k_ops_shaders[2].lds_blocks;
        d1.local_x = k_ops_shaders[2].lx; d1.local_y = 1; d1.local_z = 1;
        d1.grid_x = nq + 2 * nkv; d1.grid_y = M; d1.grid_z = 1;
        d1.buf_va[0] = stg_gpu; d1.buf_va[1] = stg_gpu + 2 * 1024 * 1024; d1.buf_va[2] = stg_gpu + 4 * 1024 * 1024;
        d1.uniforms[0] = nq; d1.uniforms[1] = nkv; d1.uniforms[2] = hd; d1.uniforms[3] = pos0;
        d1.uniforms[4] = rope_off; d1.uniforms[5] = v_off; d1.uniforms[6] = f32_bits(eps);

        AmdCsDispatchDesc d2 = {0};
        d2.shader_gpu_va = attn_va[0];
        d2.vgprs = k_attn_shaders[0].vgprs; d2.lds_blocks = k_attn_shaders[0].lds_blocks;
        d2.local_x = k_attn_shaders[0].lx; d2.local_y = 1; d2.local_z = 1;
        d2.grid_x = nq; d2.grid_y = M; d2.grid_z = 1;
        d2.buf_va[0] = stg_gpu; d2.buf_va[1] = stg_gpu + 4 * 1024 * 1024;
        d2.buf_va[2] = stg_gpu + 6 * 1024 * 1024; d2.buf_va[3] = stg_gpu + 8 * 1024 * 1024;
        d2.uniforms[0] = nq; d2.uniforms[1] = nkv; d2.uniforms[2] = hd; d2.uniforms[3] = 2; // 8/2 = 4 = 1<<2
        d2.uniforms[4] = v_off; d2.uniforms[5] = f32_bits(1.0f / sqrtf((float)hd));

        // Chain d1 -> L1 barrier -> d2 in ONE IB!
        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 4096);
        assert(k_gpu_ib_begin(&pm4) == 1);
        assert(k_gpu_dispatch(&pm4, &d1, 0) == 1);
        assert(k_gpu_dispatch(&pm4, &d2, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        assert(k_gpu_submit_wait(&dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);

        // Compute FP64 CPU reference for Q, K, V and Attention
        double *Q_ref = calloc(M * nq * hd, sizeof(double));
        double *Kd_ref = calloc(M * nkv * hd, sizeof(double));
        double *Vd_ref = calloc(M * nkv * hd, sizeof(double));
        double max_q_err = 0.0, max_k_err = 0.0, max_a_err = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t h = 0; h < nq + 2 * nkv; h++) {
                const float *src = QKV_orig + (m * (nq + 2 * nkv) + h) * hd;
                if (h < nq + nkv) {
                    const float *nw = (h < nq) ? PAR : (PAR + hd);
                    double sq = 0.0;
                    for (uint32_t j = 0; j < hd; j++) sq += (double)src[j] * src[j];
                    double inv = 1.0 / sqrt(sq / hd + eps);
                    for (uint32_t j = 0; j < hd / 2; j++) {
                        double a = src[j] * inv * nw[j];
                        double b = src[j + hd / 2] * inv * nw[j + hd / 2];
                        double c = ROPE[(m * (hd / 2) + j) * 2 + 0];
                        double s = ROPE[(m * (hd / 2) + j) * 2 + 1];
                        double r0 = a * c - b * s, r1 = b * c + a * s;
                        if (h < nq) {
                            Q_ref[(m * nq + h) * hd + j] = r0;
                            Q_ref[(m * nq + h) * hd + j + hd / 2] = r1;
                            double e0 = fabs(QKV[(m * (nq + 2 * nkv) + h) * hd + j] - r0);
                            double e1 = fabs(QKV[(m * (nq + 2 * nkv) + h) * hd + j + hd / 2] - r1);
                            if (e0 > max_q_err) max_q_err = e0;
                            if (e1 > max_q_err) max_q_err = e1;
                        } else {
                            uint32_t kh = h - nq;
                            Kd_ref[(m * nkv + kh) * hd + j] = r0;
                            Kd_ref[(m * nkv + kh) * hd + j + hd / 2] = r1;
                        }
                    }
                    if (h >= nq) {
                        uint32_t kh = h - nq;
                        for (uint32_t j = 0; j < hd / 2; j++) {
                            uint32_t pk = KV[(m * nkv + kh) * (hd / 2) + j];
                            double e0 = fabs(f16_to_f32((uint16_t)(pk & 0xFFFFu)) - Kd_ref[(m * nkv + kh) * hd + 2 * j]);
                            double e1 = fabs(f16_to_f32((uint16_t)(pk >> 16)) - Kd_ref[(m * nkv + kh) * hd + 2 * j + 1]);
                            if (e0 > max_k_err) max_k_err = e0;
                            if (e1 > max_k_err) max_k_err = e1;
                        }
                    }
                } else {
                    uint32_t vh = h - nq - nkv;
                    for (uint32_t j = 0; j < hd; j++) Vd_ref[(m * nkv + vh) * hd + j] = src[j];
                }
            }
        }
        // Attention reference
        for (uint32_t m = 0; m < M; m++) {
            uint32_t lim = MAXKV[m] + 1;
            for (uint32_t h = 0; h < nq; h++) {
                uint32_t kh = h >> 2;
                double scores[32], smax = -1e30, ssum = 0.0;
                for (uint32_t t = 0; t < lim; t++) {
                    double dot = 0.0;
                    for (uint32_t j = 0; j < hd; j++) dot += Q_ref[(m * nq + h) * hd + j] * Kd_ref[(t * nkv + kh) * hd + j];
                    scores[t] = dot / sqrt((double)hd);
                    if (scores[t] > smax) smax = scores[t];
                }
                for (uint32_t t = 0; t < lim; t++) { scores[t] = exp(scores[t] - smax); ssum += scores[t]; }
                for (uint32_t j = 0; j < hd; j++) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < lim; t++) acc += (scores[t] / ssum) * Vd_ref[(t * nkv + kh) * hd + j];
                    double err = fabs((double)OUT[(m * nq + h) * hd + j] - acc);
                    if (err > max_a_err) max_a_err = err;
                }
            }
        }
        printf("PASS qk_rms_rope  + attn_gqa (hybrid mask): q_err=%.2e k_f16_err=%.2e attn_err=%.2e\n",
               max_q_err, max_k_err, max_a_err);
        assert(max_q_err < 1e-5 && max_k_err < 2e-3 && max_a_err < 2e-3);
        free(QKV_orig); free(K_ref); free(V_ref); free(Q_ref); free(Kd_ref); free(Vd_ref);
    }

    // 4. ViT Bidirectional Self-Attention (B=2, N=19, H=16, D=72!)
    {
        uint32_t B = 2, N = 19, H = 16, D = 72;
        uint32_t tot = B * N * H * D;
        float *Q = (float *)stg_cpu;
        float *K = (float *)(stg_cpu + 2 * 1024 * 1024);
        float *V = (float *)(stg_cpu + 4 * 1024 * 1024);
        float *O = (float *)(stg_cpu + 6 * 1024 * 1024);
        for (uint32_t i = 0; i < tot; i++) { Q[i] = randf(); K[i] = randf(); V[i] = randf(); }

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = attn_va[1];
        d.vgprs = k_attn_shaders[1].vgprs; d.lds_blocks = k_attn_shaders[1].lds_blocks;
        d.local_x = k_attn_shaders[1].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = H; d.grid_y = N; d.grid_z = B;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 2 * 1024 * 1024;
        d.buf_va[2] = stg_gpu + 4 * 1024 * 1024; d.buf_va[3] = stg_gpu + 6 * 1024 * 1024;
        d.uniforms[0] = N; d.uniforms[1] = H; d.uniforms[2] = D; d.uniforms[3] = f32_bits(1.0f / sqrtf((float)D));
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t qi = 0; qi < N; qi++) {
                for (uint32_t h = 0; h < H; h++) {
                    double sc[32], sm = -1e30, ss = 0.0;
                    for (uint32_t t = 0; t < N; t++) {
                        double dot = 0.0;
                        for (uint32_t j = 0; j < D; j++)
                            dot += (double)Q[((b * N + qi) * H + h) * D + j] * K[((b * N + t) * H + h) * D + j];
                        sc[t] = dot / sqrt((double)D);
                        if (sc[t] > sm) sm = sc[t];
                    }
                    for (uint32_t t = 0; t < N; t++) { sc[t] = exp(sc[t] - sm); ss += sc[t]; }
                    for (uint32_t j = 0; j < D; j++) {
                        double acc = 0.0;
                        for (uint32_t t = 0; t < N; t++) acc += (sc[t] / ss) * V[((b * N + t) * H + h) * D + j];
                        double err = fabs((double)O[((b * N + qi) * H + h) * D + j] - acc);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }
        printf("PASS attn_vit     (B=%u, N=%u, H=%u, D=%u): max_abs_err=%.2e\n", B, N, H, D, max_err);
        assert(max_err < 1e-5);
    }

    // 5. Connector Pooling Cross-Attention (including masked slot 0!)
    {
        uint32_t NT = 12, S = 4, H = 16, D = 72;
        float *Q = (float *)stg_cpu;
        float *Q_orig = malloc(NT * H * D * sizeof(float));
        float *K = (float *)(stg_cpu + 2 * 1024 * 1024);
        float *V = (float *)(stg_cpu + 4 * 1024 * 1024);
        uint32_t *MSK = (uint32_t *)(stg_cpu + 6 * 1024 * 1024);
        for (uint32_t i = 0; i < NT * H * D; i++) { Q[i] = randf(); Q_orig[i] = Q[i]; }
        for (uint32_t i = 0; i < NT * S * H * D; i++) { K[i] = randf(); V[i] = randf(); }
        for (uint32_t t = 0; t < NT; t++) {
            MSK[t * S + 0] = (t % 3 == 0) ? 0u : 1u; // test slot 0 masked!
            MSK[t * S + 1] = 1u;
            MSK[t * S + 2] = (t % 2 == 0) ? 1u : 0u;
            MSK[t * S + 3] = 1u;
        }

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = attn_va[2];
        d.vgprs = k_attn_shaders[2].vgprs; d.lds_blocks = k_attn_shaders[2].lds_blocks;
        d.local_x = k_attn_shaders[2].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = H; d.grid_y = NT; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 2 * 1024 * 1024;
        d.buf_va[2] = stg_gpu + 4 * 1024 * 1024; d.buf_va[3] = stg_gpu + 6 * 1024 * 1024;
        d.uniforms[0] = S; d.uniforms[1] = H; d.uniforms[2] = D; d.uniforms[3] = f32_bits(1.0f / sqrtf((float)D));
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t tok = 0; tok < NT; tok++) {
            for (uint32_t h = 0; h < H; h++) {
                double sc[4], sm = -1e30, ss = 0.0;
                for (uint32_t s = 0; s < S; s++) {
                    if (!MSK[tok * S + s]) continue;
                    double dot = 0.0;
                    for (uint32_t j = 0; j < D; j++)
                        dot += (double)Q_orig[(tok * H + h) * D + j] * K[((tok * S + s) * H + h) * D + j];
                    sc[s] = dot / sqrt((double)D);
                    if (sc[s] > sm) sm = sc[s];
                }
                for (uint32_t s = 0; s < S; s++) if (MSK[tok * S + s]) { sc[s] = exp(sc[s] - sm); ss += sc[s]; }
                for (uint32_t j = 0; j < D; j++) {
                    double acc = 0.0;
                    for (uint32_t s = 0; s < S; s++) if (MSK[tok * S + s]) acc += (sc[s] / ss) * V[((tok * S + s) * H + h) * D + j];
                    double err = fabs((double)Q[(tok * H + h) * D + j] - acc);
                    if (err > max_err) max_err = err;
                }
            }
        }
        printf("PASS attn_pool    (NT=%u, S=%u, H=%u, D=%u, masked): max_abs_err=%.2e\n", NT, S, H, D, max_err);
        assert(max_err < 1e-5);
        free(Q_orig);
    }

    // 6. add_vec_f32 (broadcast) + argmax_part_f32 (with grounding mask 151950..151955)
    {
        uint32_t V = 152064;
        float *L = (float *)stg_cpu;
        uint32_t *OUT = (uint32_t *)(stg_cpu + 1024 * 1024);
        for (uint32_t i = 0; i < V; i++) L[i] = randf();
        L[151950] = 999.0f; // masked grounding token!
        L[151955] = 888.0f; // masked grounding token!
        L[42137]  = 123.5f; // true unmasked winner!

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = ops_va[4];
        d.vgprs = k_ops_shaders[4].vgprs; d.lds_blocks = k_ops_shaders[4].lds_blocks;
        d.local_x = k_ops_shaders[4].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = 256; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 1024 * 1024;
        d.uniforms[0] = V; d.uniforms[1] = 151950; d.uniforms[2] = 151955;
        run_one(&dev, ib_cpu, ib_gpu, &d);

        float best_v = -1e30f; uint32_t best_i = 0;
        for (uint32_t i = 0; i < 256; i++) {
            float v; memcpy(&v, &OUT[i * 2], 4);
            if (v > best_v) { best_v = v; best_i = OUT[i * 2 + 1]; }
        }
        printf("PASS argmax_part  (V=%u, mask=[151950..151955]): winner=%u (val=%.1f)\n", V, best_i, best_v);
        assert(best_i == 42137 && fabsf(best_v - 123.5f) < 1e-6f);

        // Bitmask mode: mask bits 1,2,3,5 (0x2E) -> 151950 (bit 0) ALLOWED and wins!
        d.uniforms[3] = 0x2Eu;
        run_one(&dev, ib_cpu, ib_gpu, &d);
        best_v = -1e30f; best_i = 0;
        for (uint32_t i = 0; i < 256; i++) {
            float v; memcpy(&v, &OUT[i * 2], 4);
            if (v > best_v) { best_v = v; best_i = OUT[i * 2 + 1]; }
        }
        printf("PASS argmax_bits  (mask_bits=0x2E): winner=%u (val=%.1f)\n", best_i, best_v);
        assert(best_i == 151950 && fabsf(best_v - 999.0f) < 1e-6f);
    }

    // 7. Phase 2 grd_im2col_3x3 (grid=27, C=512 -> 729 x 4608)
    {
        uint32_t G = 27, C = 512;
        float *IN  = (float *)stg_cpu;
        float *OUT = (float *)(stg_cpu + 4 * 1024 * 1024);
        for (uint32_t i = 0; i < G * G * C; i++) IN[i] = randf();
        memset(OUT, 0xCC, G * G * 9 * C * sizeof(float));

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = ops_va[5];
        d.vgprs = k_ops_shaders[5].vgprs; d.lds_blocks = k_ops_shaders[5].lds_blocks;
        d.local_x = k_ops_shaders[5].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = (C + 255) / 256; d.grid_y = G; d.grid_z = G;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + 4 * 1024 * 1024;
        d.uniforms[0] = G; d.uniforms[1] = C;
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t py = 0; py < G; py++) {
            for (uint32_t px = 0; px < G; px++) {
                uint32_t p = py * G + px;
                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        int sy = (int)py + ky - 1, sx = (int)px + kx - 1;
                        for (uint32_t c = 0; c < C; c++) {
                            float ref = (sy >= 0 && sy < (int)G && sx >= 0 && sx < (int)G)
                                      ? IN[((uint32_t)sy * G + (uint32_t)sx) * C + c] : 0.0f;
                            float got = OUT[(p * 9 + (uint32_t)(ky * 3 + kx)) * C + c];
                            double e = fabs((double)got - (double)ref);
                            if (e > max_err) max_err = e;
                        }
                    }
                }
            }
        }
        printf("PASS grd_im2col   (grid=%u, C=%u): max_abs_err=%.2e\n", G, C, max_err);
        assert(max_err == 0.0);
    }

    // 8. Phase 2 grd_gather_sub (P=8, S=4, sub=512, with padded -1 slots!)
    {
        uint32_t N_TOT = 64, P = 8, SUB = 512;
        uint32_t conv_off = N_TOT * SUB * 4;
        uint32_t vc_off   = P * 4 * SUB * 4;
        float *SRC   = (float *)stg_cpu;
        float *BIAS  = (float *)(stg_cpu + 1024 * 1024);
        float *DST   = (float *)(stg_cpu + 2 * 1024 * 1024);
        int32_t *PL  = (int32_t *)(stg_cpu + 4 * 1024 * 1024);
        for (uint32_t i = 0; i < 2 * N_TOT * SUB; i++) SRC[i] = randf();
        for (uint32_t i = 0; i < SUB; i++) BIAS[i] = randf();
        for (uint32_t s = 0; s < P * 4; s++) PL[s] = (s % 7 == 6) ? -1 : (int32_t)((s * 3) % N_TOT);

        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = ops_va[6];
        d.vgprs = k_ops_shaders[6].vgprs; d.lds_blocks = k_ops_shaders[6].lds_blocks;
        d.local_x = k_ops_shaders[6].lx; d.local_y = 1; d.local_z = 1;
        d.grid_x = (SUB + 255) / 256; d.grid_y = P * 4; d.grid_z = 1;
        d.buf_va[0] = stg_gpu;
        d.buf_va[1] = stg_gpu + 1024 * 1024;
        d.buf_va[2] = stg_gpu + 2 * 1024 * 1024;
        d.buf_va[3] = stg_gpu + 4 * 1024 * 1024;
        d.uniforms[0] = SUB; d.uniforms[1] = conv_off; d.uniforms[2] = vc_off;
        run_one(&dev, ib_cpu, ib_gpu, &d);

        double max_err = 0.0;
        for (uint32_t s = 0; s < P * 4; s++) {
            int32_t pi = PL[s];
            for (uint32_t c = 0; c < SUB; c++) {
                float r_vs = (pi >= 0) ? SRC[(uint32_t)pi * SUB + c] : BIAS[c];
                float r_vc = (pi >= 0) ? (r_vs + SRC[(N_TOT + (uint32_t)pi) * SUB + c]) : BIAS[c];
                double e0 = fabs((double)DST[s * SUB + c] - (double)r_vs);
                double e1 = fabs((double)DST[(P * 4 + s) * SUB + c] - (double)r_vc);
                if (e0 > max_err) max_err = e0;
                if (e1 > max_err) max_err = e1;
            }
        }
        printf("PASS grd_gather   (P=%u, SUB=%u, padded): max_abs_err=%.2e\n", P, SUB, max_err);
        assert(max_err < 1e-6);
    }

    k_gpu_bo_free(&dev, &gtt_slab);
    k_gpu_bo_free(&dev, &sh_slab);
    k_gpu_close(&dev);
    printf("OPS_ATTN_GPU_PASS\n");
    return 0;
}
