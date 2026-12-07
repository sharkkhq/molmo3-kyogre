// tests/test_matmul_gpu.c — Live RX 6700 XT Accuracy & Bandwidth Gate for Quantized/FP16 Matmuls
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { uint8_t opaque[160]; } AmdgpuDevice;
typedef struct {
    uint64_t gpu_va;
    void    *cpu_va;
    uint64_t size;
    uint32_t handle;
    uint32_t flags;
    uint64_t _pad[2];
} GpuSlab;
typedef struct {
    uint32_t *base;
    uint64_t  dwords;
    uint64_t  cap;
} AmdPm4Stream;
typedef struct {
    uint64_t shader_gpu_va;
    uint32_t vgprs;
    uint32_t lds_blocks;
    uint32_t local_x, local_y, local_z;
    uint32_t grid_x, grid_y, grid_z;
    uint64_t buf_va[4];
    uint32_t uniforms[8];
} AmdCsDispatchDesc;
typedef struct {
    const void *code;
    uint32_t size, vgprs, lds_blocks, lx, ly, lz;
} ShaderBlob;

#define GPU_MEM_DEVICE_LOCAL  (1u << 0)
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
extern int64_t k_gpu_barrier_l1(AmdPm4Stream *s);
extern int64_t k_gpu_dispatch(AmdPm4Stream *s, const AmdCsDispatchDesc *d, uint32_t flags);
extern int64_t k_gpu_dma_copy(AmdPm4Stream *s, uint64_t dst_va, uint64_t src_va, uint64_t len);
extern int64_t k_gpu_submit_wait(AmdgpuDevice *dev, uint64_t ib_va, uint32_t ib_bytes);

extern const ShaderBlob k_matmul_shaders[4];

static uint32_t g_rng = 0x12345678u;
static float randf(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Pack W[N, K] into Q4_W32 + compute exact dequantized FP32 matrix W_deq[N, K]
static void pack_q4_w32(const float *W, float *W_deq, uint32_t *out, uint32_t N, uint32_t K, uint32_t *sm_off_out) {
    uint32_t k_blks = K / 32;
    uint32_t n_tiles = N / 32;
    uint32_t q_dwords = n_tiles * k_blks * 4 * 32;
    uint32_t *q_data = out;
    uint32_t *sm_data = out + q_dwords;
    *sm_off_out = q_dwords * 4;

    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        for (uint32_t b = 0; b < k_blks; b++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                const float *src = W + (size_t)row * K + b * 32;
                float mn = src[0], mx = src[0];
                for (int i = 1; i < 32; i++) {
                    if (src[i] < mn) mn = src[i];
                    if (src[i] > mx) mx = src[i];
                }
                float scale = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
                uint16_t hs = f32_to_f16(scale);
                uint16_t hm = f32_to_f16(mn);
                float ds = f16_to_f32(hs);
                float dm = f16_to_f32(hm);
                float inv = (ds > 0.0f) ? (1.0f / ds) : 0.0f;
                sm_data[(nt * k_blks + b) * 32 + lane] = (uint32_t)hs | ((uint32_t)hm << 16);

                for (uint32_t sub = 0; sub < 4; sub++) {
                    uint32_t pak = 0;
                    for (uint32_t j = 0; j < 8; j++) {
                        int q = (int)lrintf((src[sub * 8 + j] - dm) * inv);
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        pak |= ((uint32_t)q << (j * 4));
                        if (W_deq) W_deq[(size_t)row * K + b * 32 + sub * 8 + j] = (float)q * ds + dm;
                    }
                    q_data[((nt * k_blks + b) * 4 + sub) * 32 + lane] = pak;
                }
            }
        }
    }
}

static void pack_q8_w32(const float *W, float *W_deq, uint32_t *out, uint32_t N, uint32_t K, uint32_t *s_off_out) {
    uint32_t k_blks = K / 32;
    uint32_t n_tiles = N / 32;
    uint32_t q_dwords = n_tiles * k_blks * 8 * 32;
    uint32_t *q_data = out;
    float    *s_data = (float *)(out + q_dwords);
    *s_off_out = q_dwords * 4;

    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        for (uint32_t b = 0; b < k_blks; b++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                const float *src = W + (size_t)row * K + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(src[i]);
                    if (a > amax) amax = a;
                }
                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                s_data[(nt * k_blks + b) * 32 + lane] = scale;
                for (uint32_t sub = 0; sub < 8; sub++) {
                    uint32_t pak = 0;
                    for (uint32_t j = 0; j < 4; j++) {
                        int q = (int)lrintf(src[sub * 4 + j] * inv);
                        if (q < -128) q = -128;
                        if (q > 127) q = 127;
                        uint32_t uq = (uint32_t)(q + 128);
                        pak |= (uq << (j * 8));
                        if (W_deq) W_deq[(size_t)row * K + b * 32 + sub * 4 + j] = (float)q * scale;
                    }
                    q_data[((nt * k_blks + b) * 8 + sub) * 32 + lane] = pak;
                }
            }
        }
    }
}

static void pack_f16_w32(const float *W, float *W_deq, const float *bias, uint32_t *out, uint32_t N, uint32_t K, uint32_t *bias_off_out) {
    uint32_t n_tiles = N / 32;
    uint32_t k_pairs = K / 2;
    uint32_t w_dwords = n_tiles * k_pairs * 32;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        for (uint32_t kp = 0; kp < k_pairs; kp++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                uint16_t h0 = f32_to_f16(W[(size_t)row * K + kp * 2 + 0]);
                uint16_t h1 = f32_to_f16(W[(size_t)row * K + kp * 2 + 1]);
                out[(nt * k_pairs + kp) * 32 + lane] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                if (W_deq) {
                    W_deq[(size_t)row * K + kp * 2 + 0] = f16_to_f32(h0);
                    W_deq[(size_t)row * K + kp * 2 + 1] = f16_to_f32(h1);
                }
            }
        }
    }
    *bias_off_out = w_dwords * 4;
    if (bias) memcpy(out + w_dwords, bias, N * sizeof(float));
}

static float gelu_tanh_ref(float x) {
    double d = x;
    double z = 0.7978845608028654 * (d + 0.044715 * d * d * d);
    return (float)(0.5 * d * (1.0 + tanh(z)));
}

int main(void) {
    AmdgpuDevice dev;
    assert(k_gpu_open(&dev) == 0);

    // Upload all 4 shaders into a dedicated shader BO
    GpuSlab sh_slab, gtt_slab;
    assert(k_gpu_bo_alloc(&dev, 65536, GPU_MEM_HOST_VISIBLE | GPU_MEM_HOST_COHERENT | GPU_MEM_SHADER_CODE, &sh_slab) == 0);
    uint64_t sh_vas[4];
    uint64_t off = 0;
    for (int i = 0; i < 4; i++) {
        memcpy((uint8_t *)sh_slab.cpu_va + off, k_matmul_shaders[i].code, k_matmul_shaders[i].size);
        sh_vas[i] = sh_slab.gpu_va + off;
        off = (off + k_matmul_shaders[i].size + 255) & ~255ull;
    }

    // GTT staging + IB slab (16 MiB)
    assert(k_gpu_bo_alloc(&dev, 16 * 1024 * 1024, GPU_MEM_HOST_VISIBLE | GPU_MEM_HOST_COHERENT | GPU_MEM_STORAGE_BUF, &gtt_slab) == 0);
    uint8_t *gtt_cpu = (uint8_t *)gtt_slab.cpu_va;
    uint64_t gtt_gpu = gtt_slab.gpu_va;
    uint32_t *ib_cpu = (uint32_t *)gtt_cpu;
    uint64_t  ib_gpu = gtt_gpu;
    uint8_t  *stg_cpu = gtt_cpu + 65536;
    uint64_t  stg_gpu = gtt_gpu + 65536;

    // ------------------------------------------------------------------------
    // Test 1: gemv_q4_w32 accuracy (N=256, K=512, + residual)
    // ------------------------------------------------------------------------
    {
        uint32_t N = 256, K = 512, sm_off = 0;
        float *W = malloc(N * K * sizeof(float));
        float *W_deq = malloc(N * K * sizeof(float));
        float *X = malloc(K * sizeof(float));
        float *Y0 = malloc(N * sizeof(float));
        for (uint32_t i = 0; i < N * K; i++) W[i] = randf() * 0.5f;
        for (uint32_t i = 0; i < K; i++) X[i] = randf();
        for (uint32_t i = 0; i < N; i++) Y0[i] = randf();

        uint32_t *w_cpu = (uint32_t *)stg_cpu;
        pack_q4_w32(W, W_deq, w_cpu, N, K, &sm_off);
        uint32_t w_bytes = sm_off + (N * K / 32) * 4;
        uint32_t x_off = (w_bytes + 255) & ~255u;
        uint32_t y_off = (x_off + K * 4 + 255) & ~255u;
        memcpy(stg_cpu + x_off, X, K * 4);
        memcpy(stg_cpu + y_off, Y0, N * 4);

        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 4096);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = sh_vas[0];
        d.vgprs = k_matmul_shaders[0].vgprs;
        d.lds_blocks = k_matmul_shaders[0].lds_blocks;
        d.local_x = k_matmul_shaders[0].lx; d.local_y = k_matmul_shaders[0].ly; d.local_z = 1;
        d.grid_x = N / 32; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + x_off; d.buf_va[2] = stg_gpu + y_off;
        d.uniforms[0] = K / 32; d.uniforms[1] = sm_off; d.uniforms[2] = 1; // +residual
        assert(k_gpu_dispatch(&pm4, &d, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        assert(k_gpu_submit_wait(&dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);

        float *Y = (float *)(stg_cpu + y_off);
        double max_err = 0.0;
        for (uint32_t r = 0; r < N; r++) {
            double ref = Y0[r];
            for (uint32_t c = 0; c < K; c++) ref += (double)W_deq[r * K + c] * (double)X[c];
            double err = fabs((double)Y[r] - ref);
            if (err > max_err) max_err = err;
        }
        printf("PASS gemv_q4_w32  (N=%u, K=%u, +res): max_abs_err=%.2e (vgprs=%u)\n", N, K, max_err, k_matmul_shaders[0].vgprs);
        assert(max_err < 1e-4);
        free(W); free(W_deq); free(X); free(Y0);
    }

    // ------------------------------------------------------------------------
    // Test 2: gemv_q8_w32 accuracy (N=256, K=512)
    // ------------------------------------------------------------------------
    {
        uint32_t N = 256, K = 512, s_off = 0;
        float *W = malloc(N * K * sizeof(float));
        float *W_deq = malloc(N * K * sizeof(float));
        float *X = malloc(K * sizeof(float));
        for (uint32_t i = 0; i < N * K; i++) W[i] = randf() * 0.5f;
        for (uint32_t i = 0; i < K; i++) X[i] = randf();

        pack_q8_w32(W, W_deq, (uint32_t *)stg_cpu, N, K, &s_off);
        uint32_t w_bytes = s_off + (N * K / 32) * 4;
        uint32_t x_off = (w_bytes + 255) & ~255u;
        uint32_t y_off = (x_off + K * 4 + 255) & ~255u;
        memcpy(stg_cpu + x_off, X, K * 4);

        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 4096);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = sh_vas[1];
        d.vgprs = k_matmul_shaders[1].vgprs;
        d.lds_blocks = k_matmul_shaders[1].lds_blocks;
        d.local_x = k_matmul_shaders[1].lx; d.local_y = k_matmul_shaders[1].ly; d.local_z = 1;
        d.grid_x = N / 32; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + x_off; d.buf_va[2] = stg_gpu + y_off;
        d.uniforms[0] = K / 32; d.uniforms[1] = s_off; d.uniforms[2] = 0;
        assert(k_gpu_dispatch(&pm4, &d, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        assert(k_gpu_submit_wait(&dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);

        float *Y = (float *)(stg_cpu + y_off);
        double max_err = 0.0;
        for (uint32_t r = 0; r < N; r++) {
            double ref = 0.0;
            for (uint32_t c = 0; c < K; c++) ref += (double)W_deq[r * K + c] * (double)X[c];
            double err = fabs((double)Y[r] - ref);
            if (err > max_err) max_err = err;
        }
        printf("PASS gemv_q8_w32  (N=%u, K=%u):       max_abs_err=%.2e (vgprs=%u)\n", N, K, max_err, k_matmul_shaders[1].vgprs);
        assert(max_err < 1e-4);
        free(W); free(W_deq); free(X);
    }

    // ------------------------------------------------------------------------
    // Test 3: gemm_q4_w32_tiled accuracy (odd M=37, N=192, K=256, +residual)
    // ------------------------------------------------------------------------
    {
        uint32_t M = 37, N = 192, K = 256, sm_off = 0;
        float *W = malloc(N * K * sizeof(float));
        float *W_deq = malloc(N * K * sizeof(float));
        float *X = malloc(M * K * sizeof(float));
        float *Y0 = malloc(M * N * sizeof(float));
        for (uint32_t i = 0; i < N * K; i++) W[i] = randf() * 0.5f;
        for (uint32_t i = 0; i < M * K; i++) X[i] = randf();
        for (uint32_t i = 0; i < M * N; i++) Y0[i] = randf();

        pack_q4_w32(W, W_deq, (uint32_t *)stg_cpu, N, K, &sm_off);
        uint32_t w_bytes = sm_off + (N * K / 32) * 4;
        uint32_t x_off = (w_bytes + 255) & ~255u;
        uint32_t y_off = (x_off + M * K * 4 + 255) & ~255u;
        memcpy(stg_cpu + x_off, X, M * K * 4);
        memcpy(stg_cpu + y_off, Y0, M * N * 4);

        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 4096);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = sh_vas[2];
        d.vgprs = k_matmul_shaders[2].vgprs;
        d.lds_blocks = k_matmul_shaders[2].lds_blocks;
        d.local_x = k_matmul_shaders[2].lx; d.local_y = k_matmul_shaders[2].ly; d.local_z = 1;
        d.grid_x = (N + 63) / 64; d.grid_y = (M + 31) / 32; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + x_off; d.buf_va[2] = stg_gpu + y_off;
        d.uniforms[0] = M; d.uniforms[1] = N; d.uniforms[2] = K / 32; d.uniforms[3] = sm_off; d.uniforms[4] = 1;
        assert(k_gpu_dispatch(&pm4, &d, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        assert(k_gpu_submit_wait(&dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);

        float *Y = (float *)(stg_cpu + y_off);
        double max_err = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < N; n++) {
                double ref = Y0[m * N + n];
                for (uint32_t c = 0; c < K; c++) ref += (double)X[m * K + c] * (double)W_deq[n * K + c];
                double err = fabs((double)Y[m * N + n] - ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("PASS gemm_q4_w32  (M=%u, N=%u, K=%u): max_abs_err=%.2e (vgprs=%u)\n", M, N, K, max_err, k_matmul_shaders[2].vgprs);
        assert(max_err < 1e-4);
        free(W); free(W_deq); free(X); free(Y0);
    }

    // ------------------------------------------------------------------------
    // Test 4: gemm_f16_tiled accuracy (odd M=37, N=160 (odd mult of 32!), K=128, +bias +gelu_tanh +residual)
    // ------------------------------------------------------------------------
    {
        uint32_t M = 37, N = 160, K = 128, bias_off = 0;
        float *W = malloc(N * K * sizeof(float));
        float *W_deq = malloc(N * K * sizeof(float));
        float *B = malloc(N * sizeof(float));
        float *X = malloc(M * K * sizeof(float));
        float *Y0 = malloc(M * N * sizeof(float));
        for (uint32_t i = 0; i < N * K; i++) W[i] = randf() * 0.25f;
        for (uint32_t i = 0; i < N; i++) B[i] = randf() * 0.2f;
        for (uint32_t i = 0; i < M * K; i++) X[i] = randf();
        for (uint32_t i = 0; i < M * N; i++) Y0[i] = randf();

        pack_f16_w32(W, W_deq, B, (uint32_t *)stg_cpu, N, K, &bias_off);
        uint32_t w_bytes = bias_off + N * 4;
        uint32_t x_off = (w_bytes + 255) & ~255u;
        uint32_t y_off = (x_off + M * K * 4 + 255) & ~255u;
        memcpy(stg_cpu + x_off, X, M * K * 4);
        memcpy(stg_cpu + y_off, Y0, M * N * 4);

        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 4096);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = sh_vas[3];
        d.vgprs = k_matmul_shaders[3].vgprs;
        d.lds_blocks = k_matmul_shaders[3].lds_blocks;
        d.local_x = k_matmul_shaders[3].lx; d.local_y = k_matmul_shaders[3].ly; d.local_z = 1;
        d.grid_x = (N + 63) / 64; d.grid_y = (M + 31) / 32; d.grid_z = 1;
        d.buf_va[0] = stg_gpu; d.buf_va[1] = stg_gpu + x_off; d.buf_va[2] = stg_gpu + y_off;
        d.uniforms[0] = M; d.uniforms[1] = N; d.uniforms[2] = K / 32; d.uniforms[3] = bias_off; d.uniforms[4] = 7; // bias|res|gelu
        assert(k_gpu_dispatch(&pm4, &d, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        assert(k_gpu_submit_wait(&dev, ib_gpu, (uint32_t)k_pm4_len_bytes(&pm4)) == 0);

        float *Y = (float *)(stg_cpu + y_off);
        double max_err = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < N; n++) {
                double acc = B[n];
                for (uint32_t c = 0; c < K; c++) acc += (double)X[m * K + c] * (double)W_deq[n * K + c];
                double ref = (double)gelu_tanh_ref((float)acc) + (double)Y0[m * N + n];
                double err = fabs((double)Y[m * N + n] - ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("PASS gemm_f16_w32 (M=%u, N=%u, K=%u, +bias+gelu+res): max_abs_err=%.2e (vgprs=%u)\n",
               M, N, K, max_err, k_matmul_shaders[3].vgprs);
        assert(max_err < 1e-4);
        free(W); free(W_deq); free(B); free(X); free(Y0);
    }

    // ------------------------------------------------------------------------
    // Day-1 Live RX 6700 XT Pure-VRAM Benchmark on Molmo3-8B ff_proj (24576 x 4096)
    // ------------------------------------------------------------------------
    {
        uint32_t N = 24576, K = 4096, M = 512;
        uint64_t q_bytes = (uint64_t)N * K / 2;           // 50,331,648 B
        uint64_t sm_bytes = (uint64_t)(N * K / 32) * 4;   // 12,582,912 B
        uint64_t w_bytes = q_bytes + sm_bytes;            // 62,914,560 B (60 MiB)
        uint64_t x_bytes = (uint64_t)M * K * 4;           // 8 MiB
        uint64_t y_bytes = (uint64_t)M * N * 4;           // 48 MiB
        GpuSlab vram_w, vram_xy;
        assert(k_gpu_bo_alloc(&dev, w_bytes, GPU_MEM_DEVICE_LOCAL | GPU_MEM_STORAGE_BUF, &vram_w) == 0);
        assert(k_gpu_bo_alloc(&dev, x_bytes + y_bytes, GPU_MEM_DEVICE_LOCAL | GPU_MEM_STORAGE_BUF, &vram_xy) == 0);

        // Benchmark 1: gemv_q4_w32 (M=1, 64 back-to-back dispatches in 1 IB)
        const int ITERS = 64;
        AmdPm4Stream pm4;
        k_pm4_init(&pm4, ib_cpu, 16384);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc d = {0};
        d.shader_gpu_va = sh_vas[0];
        d.vgprs = k_matmul_shaders[0].vgprs; d.lds_blocks = k_matmul_shaders[0].lds_blocks;
        d.local_x = k_matmul_shaders[0].lx; d.local_y = k_matmul_shaders[0].ly; d.local_z = 1;
        d.grid_x = N / 32; d.grid_y = 1; d.grid_z = 1;
        d.buf_va[0] = vram_w.gpu_va; d.buf_va[1] = vram_xy.gpu_va; d.buf_va[2] = vram_xy.gpu_va + x_bytes;
        d.uniforms[0] = K / 32; d.uniforms[1] = (uint32_t)q_bytes; d.uniforms[2] = 0;
        for (int i = 0; i < ITERS; i++) assert(k_gpu_dispatch(&pm4, &d, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        uint32_t ib_len = (uint32_t)k_pm4_len_bytes(&pm4);

        // Warmup + timed run
        assert(k_gpu_submit_wait(&dev, ib_gpu, ib_len) == 0);
        double t0 = now_sec();
        assert(k_gpu_submit_wait(&dev, ib_gpu, ib_len) == 0);
        double dt = now_sec() - t0;
        double gb_s = ((double)w_bytes * ITERS) / dt / 1e9;
        printf("BENCH gemv_q4_w32 (24576x4096, M=1, pure VRAM): %.3f ms/call -> %.1f GB/s\n",
               (dt * 1e3) / ITERS, gb_s);

        // Benchmark 2: gemm_q4_w32_tiled (M=512, 8 dispatches in 1 IB)
        const int MITERS = 8;
        k_pm4_init(&pm4, ib_cpu, 16384);
        assert(k_gpu_ib_begin(&pm4) == 1);
        AmdCsDispatchDesc dm = {0};
        dm.shader_gpu_va = sh_vas[2];
        dm.vgprs = k_matmul_shaders[2].vgprs; dm.lds_blocks = k_matmul_shaders[2].lds_blocks;
        dm.local_x = k_matmul_shaders[2].lx; dm.local_y = k_matmul_shaders[2].ly; dm.local_z = 1;
        dm.grid_x = (N + 63) / 64; dm.grid_y = (M + 31) / 32; dm.grid_z = 1;
        dm.buf_va[0] = vram_w.gpu_va; dm.buf_va[1] = vram_xy.gpu_va; dm.buf_va[2] = vram_xy.gpu_va + x_bytes;
        dm.uniforms[0] = M; dm.uniforms[1] = N; dm.uniforms[2] = K / 32; dm.uniforms[3] = (uint32_t)q_bytes; dm.uniforms[4] = 0;
        for (int i = 0; i < MITERS; i++) assert(k_gpu_dispatch(&pm4, &dm, 0) == 1);
        assert(k_gpu_ib_end(&pm4) == 1);
        ib_len = (uint32_t)k_pm4_len_bytes(&pm4);

        assert(k_gpu_submit_wait(&dev, ib_gpu, ib_len) == 0);
        t0 = now_sec();
        assert(k_gpu_submit_wait(&dev, ib_gpu, ib_len) == 0);
        dt = now_sec() - t0;
        double tflops = (2.0 * (double)M * (double)N * (double)K * MITERS) / dt / 1e12;
        printf("BENCH gemm_q4_w32 (M=512, 24576x4096, pure VRAM): %.2f ms/call -> %.2f TFLOPs\n",
               (dt * 1e3) / MITERS, tflops);

        k_gpu_bo_free(&dev, &vram_xy);
        k_gpu_bo_free(&dev, &vram_w);
    }

    k_gpu_bo_free(&dev, &gtt_slab);
    k_gpu_bo_free(&dev, &sh_slab);
    k_gpu_close(&dev);
    printf("MATMUL_GPU_GATE_PASS\n");
    return 0;
}
