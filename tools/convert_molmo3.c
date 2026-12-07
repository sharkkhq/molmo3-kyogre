// tools/convert_molmo3.c — Streaming Multi-Threaded Safetensors -> .m3k Converter
// Zero external dependencies (pure C11 + POSIX mmap + pthreads).
// Streams Molmo3-8B's 8 FP32 safetensors shards one-by-one (<500 MiB RAM),
// quantizing LLM layers to Wave32-coalesced affine Q4_W32, lm_head to Q8_W32,
// wte to host-RAM Q8_ROW, and ViT+Connector+Grounding to pure F16_W32 + F32 norms.

#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "m3k_format.h"

static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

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
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, x;
    if (e == 0) {
        if (!m) x = s;
        else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } x = s | (e << 23) | ((m & 1023u) << 13); }
    } else if (e == 31) x = s | 0x7F800000u | (m << 13);
    else x = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f; memcpy(&f, &x, 4); return f;
}

// ---- Minimal Safetensors Shard Reader ----
typedef struct {
    char     name[160];
    int      dtype; // 0=F32, 1=BF16, 2=F16
    uint64_t off_start, off_end;
    uint32_t ndims;
    uint64_t shape[4];
} StTensor;

typedef struct {
    uint8_t  *map;
    size_t    map_size;
    uint64_t  data_base;
    StTensor *tensors;
    int       count;
} StShard;

static int parse_st_header(const char *js, size_t len, StShard *sh) {
    int cap = 1024;
    sh->tensors = calloc((size_t)cap, sizeof(StTensor));
    sh->count = 0;
    size_t p = 0;
    while (p < len && js[p] != '{') p++;
    if (p >= len) return -1;
    p++;
    while (p < len) {
        while (p < len && (js[p] == ' ' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t' || js[p] == ',')) p++;
        if (p >= len || js[p] == '}') break;
        if (js[p] != '"') return -1;
        p++;
        size_t ns = p;
        while (p < len && js[p] != '"') p++;
        size_t nl = p - ns;
        if (p >= len) return -1;
        p++;
        while (p < len && js[p] != ':') p++;
        p++;
        while (p < len && (js[p] == ' ' || js[p] == '\n' || js[p] == '\t')) p++;
        if (js[p] != '{') return -1;
        size_t obj_start = p;
        int depth = 0;
        while (p < len) {
            if (js[p] == '{') depth++;
            else if (js[p] == '}') { depth--; if (depth == 0) { p++; break; } }
            p++;
        }
        if (nl == 12 && memcmp(js + ns, "__metadata__", 12) == 0) continue;
        if (sh->count >= cap) { cap *= 2; sh->tensors = realloc(sh->tensors, (size_t)cap * sizeof(StTensor)); }
        StTensor *t = &sh->tensors[sh->count++];
        memset(t, 0, sizeof(*t));
        size_t cp = nl < sizeof(t->name) - 1 ? nl : sizeof(t->name) - 1;
        memcpy(t->name, js + ns, cp);

        // Extract dtype, shape, data_offsets inside [obj_start, p)
        const char *obj = js + obj_start;
        size_t olen = p - obj_start;
        const char *dt = memmem(obj, olen, "\"dtype\"", 7);
        if (dt) {
            if (memmem(dt, 24, "\"F32\"", 5)) t->dtype = 0;
            else if (memmem(dt, 24, "\"BF16\"", 6)) t->dtype = 1;
            else if (memmem(dt, 24, "\"F16\"", 5)) t->dtype = 2;
        }
        const char *sp = memmem(obj, olen, "\"shape\"", 7);
        if (sp) {
            const char *q = strchr(sp, '[');
            if (q) {
                q++;
                while (*q && *q != ']' && t->ndims < 4) {
                    while (*q == ' ' || *q == ',') q++;
                    if (*q == ']') break;
                    char *endp = NULL;
                    t->shape[t->ndims++] = strtoull(q, &endp, 10);
                    q = endp;
                }
            }
        }
        const char *dp = memmem(obj, olen, "\"data_offsets\"", 14);
        if (dp) {
            const char *q = strchr(dp, '[');
            if (q) {
                char *e1 = NULL, *e2 = NULL;
                t->off_start = strtoull(q + 1, &e1, 10);
                while (*e1 && (*e1 == ' ' || *e1 == ',')) e1++;
                t->off_end = strtoull(e1, &e2, 10);
            }
        }
    }
    return 0;
}

static int st_open(const char *path, StShard *sh) {
    memset(sh, 0, sizeof(*sh));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    sh->map_size = (size_t)st.st_size;
    sh->map = mmap(NULL, sh->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (sh->map == MAP_FAILED) { sh->map = NULL; return -1; }
    madvise(sh->map, sh->map_size, MADV_SEQUENTIAL);
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sh->map, 8);
    sh->data_base = 8 + hdr_len;
    return parse_st_header((const char *)(sh->map + 8), (size_t)hdr_len, sh);
}

static void st_close(StShard *sh) {
    if (sh->map) munmap(sh->map, sh->map_size);
    free(sh->tensors);
    memset(sh, 0, sizeof(*sh));
}

static const StTensor *st_find(const StShard *sh, const char *name) {
    for (int i = 0; i < sh->count; i++)
        if (strcmp(sh->tensors[i].name, name) == 0) return &sh->tensors[i];
    return NULL;
}

static float *st_load_f32(const StShard *sh, const StTensor *t, size_t *out_n) {
    size_t n = 1;
    for (uint32_t i = 0; i < t->ndims; i++) n *= (size_t)t->shape[i];
    *out_n = n;
    float *buf = malloc(n * sizeof(float));
    assert(buf);
    const uint8_t *src = sh->map + sh->data_base + t->off_start;
    if (t->dtype == 0) {
        memcpy(buf, src, n * sizeof(float));
    } else if (t->dtype == 1) {
        const uint16_t *p = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) buf[i] = bf16_to_f32(p[i]);
    } else {
        const uint16_t *p = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) buf[i] = f16_to_f32(p[i]);
    }
    return buf;
}

// ---- Multi-Threaded Quantizers ----
typedef struct {
    const float *W;
    uint32_t *q_data;
    uint32_t *sm_data;
    uint32_t N, K, nt_start, nt_end;
} Q4Job;

static void *q4_worker(void *arg) {
    Q4Job *j = (Q4Job *)arg;
    uint32_t k_blks = j->K / 32;
    for (uint32_t nt = j->nt_start; nt < j->nt_end; nt++) {
        for (uint32_t b = 0; b < k_blks; b++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                const float *src = j->W + (size_t)row * j->K + b * 32;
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
                j->sm_data[(size_t)(nt * k_blks + b) * 32 + lane] = (uint32_t)hs | ((uint32_t)hm << 16);
                for (uint32_t sub = 0; sub < 4; sub++) {
                    uint32_t pak = 0;
                    for (uint32_t u = 0; u < 8; u++) {
                        int q = (int)lrintf((src[sub * 8 + u] - dm) * inv);
                        if (q < 0) q = 0; else if (q > 15) q = 15;
                        pak |= ((uint32_t)q << (u * 4));
                    }
                    j->q_data[((size_t)(nt * k_blks + b) * 4 + sub) * 32 + lane] = pak;
                }
            }
        }
    }
    return NULL;
}

static uint8_t *quantize_q4_w32(const float *W, uint32_t N, uint32_t K, uint64_t *out_bytes, uint32_t *out_sm_off) {
    assert(N % 32 == 0 && K % 32 == 0);
    uint64_t q_bytes = (uint64_t)N * K / 2;
    uint64_t sm_bytes = ((uint64_t)N * K / 32) * 4;
    *out_sm_off = (uint32_t)q_bytes;
    *out_bytes = q_bytes + sm_bytes;
    uint8_t *buf = malloc(*out_bytes);
    assert(buf);
    uint32_t n_tiles = N / 32;
    int nthr = 16;
    if ((uint32_t)nthr > n_tiles) nthr = (int)n_tiles;
    pthread_t th[16];
    Q4Job jobs[16];
    for (int t = 0; t < nthr; t++) {
        jobs[t] = (Q4Job){
            .W = W, .q_data = (uint32_t *)buf, .sm_data = (uint32_t *)(buf + q_bytes),
            .N = N, .K = K,
            .nt_start = (uint32_t)((uint64_t)t * n_tiles / (uint64_t)nthr),
            .nt_end   = (uint32_t)((uint64_t)(t + 1) * n_tiles / (uint64_t)nthr)
        };
        pthread_create(&th[t], NULL, q4_worker, &jobs[t]);
    }
    for (int t = 0; t < nthr; t++) pthread_join(th[t], NULL);
    return buf;
}

typedef struct {
    const float *W;
    uint32_t *q_data;
    float    *s_data;
    uint32_t N, K, nt_start, nt_end;
} Q8Job;

static void *q8_worker(void *arg) {
    Q8Job *j = (Q8Job *)arg;
    uint32_t k_blks = j->K / 32;
    for (uint32_t nt = j->nt_start; nt < j->nt_end; nt++) {
        for (uint32_t b = 0; b < k_blks; b++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                const float *src = j->W + (size_t)row * j->K + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                j->s_data[(size_t)(nt * k_blks + b) * 32 + lane] = scale;
                for (uint32_t sub = 0; sub < 8; sub++) {
                    uint32_t pak = 0;
                    for (uint32_t u = 0; u < 4; u++) {
                        int q = (int)lrintf(src[sub * 4 + u] * inv);
                        if (q < -128) q = -128; else if (q > 127) q = 127;
                        pak |= ((uint32_t)(q + 128) << (u * 8));
                    }
                    j->q_data[((size_t)(nt * k_blks + b) * 8 + sub) * 32 + lane] = pak;
                }
            }
        }
    }
    return NULL;
}

static uint8_t *quantize_q8_w32(const float *W, uint32_t N, uint32_t K, uint64_t *out_bytes, uint32_t *out_s_off) {
    assert(N % 32 == 0 && K % 32 == 0);
    uint64_t q_bytes = (uint64_t)N * K;
    uint64_t s_bytes = ((uint64_t)N * K / 32) * 4;
    *out_s_off = (uint32_t)q_bytes;
    *out_bytes = q_bytes + s_bytes;
    uint8_t *buf = malloc(*out_bytes);
    assert(buf);
    uint32_t n_tiles = N / 32;
    int nthr = 16;
    if ((uint32_t)nthr > n_tiles) nthr = (int)n_tiles;
    pthread_t th[16];
    Q8Job jobs[16];
    for (int t = 0; t < nthr; t++) {
        jobs[t] = (Q8Job){
            .W = W, .q_data = (uint32_t *)buf, .s_data = (float *)(buf + q_bytes),
            .N = N, .K = K,
            .nt_start = (uint32_t)((uint64_t)t * n_tiles / (uint64_t)nthr),
            .nt_end   = (uint32_t)((uint64_t)(t + 1) * n_tiles / (uint64_t)nthr)
        };
        pthread_create(&th[t], NULL, q8_worker, &jobs[t]);
    }
    for (int t = 0; t < nthr; t++) pthread_join(th[t], NULL);
    return buf;
}

static uint8_t *pack_f16_w32_padded(const float *W, const float *bias,
                                    uint32_t raw_N, uint32_t raw_K, uint32_t pad_N, uint32_t pad_K,
                                    uint64_t *out_bytes, uint32_t *out_bias_off) {
    assert(pad_N % 32 == 0 && pad_K % 2 == 0);
    uint64_t w_bytes = (uint64_t)pad_N * pad_K * 2;
    uint64_t b_bytes = bias ? (uint64_t)pad_N * 4 : 0;
    *out_bias_off = (uint32_t)w_bytes;
    *out_bytes = w_bytes + b_bytes;
    uint8_t *buf = calloc(1, *out_bytes);
    assert(buf);
    uint32_t *w_u32 = (uint32_t *)buf;
    uint32_t n_tiles = pad_N / 32;
    uint32_t k_pairs = pad_K / 2;
    for (uint32_t nt = 0; nt < n_tiles; nt++) {
        for (uint32_t kp = 0; kp < k_pairs; kp++) {
            for (uint32_t lane = 0; lane < 32; lane++) {
                uint32_t row = nt * 32 + lane;
                float v0 = (row < raw_N && kp * 2 + 0 < raw_K) ? W[(size_t)row * raw_K + kp * 2 + 0] : 0.0f;
                float v1 = (row < raw_N && kp * 2 + 1 < raw_K) ? W[(size_t)row * raw_K + kp * 2 + 1] : 0.0f;
                w_u32[((size_t)nt * k_pairs + kp) * 32 + lane] = (uint32_t)f32_to_f16(v0) | ((uint32_t)f32_to_f16(v1) << 16);
            }
        }
    }
    if (bias) {
        memcpy(buf + w_bytes, bias, (size_t)raw_N * 4);
    }
    return buf;
}

// ---- BO Temp File Writers ----
typedef struct {
    FILE    *fp;
    uint64_t cursor;
    char     path[256];
} BoWriter;

static void bo_init(BoWriter *b, const char *tmp_prefix, int idx) {
    snprintf(b->path, sizeof(b->path), "%s.bo%d.tmp", tmp_prefix, idx);
    b->fp = fopen(b->path, "wb+");
    assert(b->fp);
    b->cursor = 0;
}

static uint64_t bo_append(BoWriter *b, const void *data, uint64_t len) {
    uint64_t off = (b->cursor + 255ull) & ~255ull;
    if (off > b->cursor) {
        uint8_t z[256] = {0};
        assert(fwrite(z, 1, (size_t)(off - b->cursor), b->fp) == (size_t)(off - b->cursor));
    }
    assert(fwrite(data, 1, (size_t)len, b->fp) == (size_t)len);
    b->cursor = off + len;
    return off;
}

static M3kTensorEntry g_entries[TID_MAX];
static uint32_t g_num_entries = 0;

static void add_entry(uint32_t tid, uint32_t bo_idx, uint64_t off64, uint32_t aux,
                      uint32_t fmt, uint32_t rows, uint32_t cols, uint64_t byte_len) {
    assert(g_num_entries < TID_MAX);
    g_entries[g_num_entries++] = (M3kTensorEntry){
        .tensor_id = tid, .bo_idx = bo_idx, .off64 = off64, .aux_rel_off32 = aux,
        .fmt = fmt, .rows = rows, .cols = cols, .byte_len = byte_len, ._pad = 0
    };
}

// Hold split tensors whose pair (e.g. q_norm + k_norm) could be in the same shard
static float *g_qnorm_tmp[64] = {0};
static float *g_knorm_tmp[64] = {0};
static float *g_wte_base = NULL;
static float *g_wte_new  = NULL;

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <raw_molmo3_dir> <out.m3k>\n", argv[0]);
        return 1;
    }
    const char *raw_dir = argv[1];
    const char *out_path = argv[2];

    BoWriter bos[5];
    for (int i = 0; i < 5; i++) bo_init(&bos[i], out_path, i);

    // Molmo3-8B fixed architecture parameters (matches config.json)
    const uint32_t VIT_L = 25, VIT_H = 1152, VIT_I = 4304, VIT_IPAD = 4352, VIT_PPAD = 640;
    const uint32_t LLM_L = 36, LLM_H = 4096, LLM_I = 12288, LLM_NQ = 32, LLM_NKV = 8, LLM_HD = 128;
    const uint32_t LLM_SPLIT = 18;
    const uint32_t VOCAB = 152064, BASE_VOCAB = 151936;

    for (int shard_idx = 1; shard_idx <= 8; shard_idx++) {
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/model-%05d-of-00008.safetensors", raw_dir, shard_idx);
        printf("==> Streaming shard %d/8: %s\n", shard_idx, spath);
        StShard sh;
        if (st_open(spath, &sh) != 0) {
            fprintf(stderr, "Failed to open %s: %s\n", spath, strerror(errno));
            return 1;
        }

        // Process every tensor in this shard
        for (int ti = 0; ti < sh.count; ti++) {
            const StTensor *t = &sh.tensors[ti];
            const char *nm = t->name;
            size_t n = 0;

            // Skip bias tensors handled alongside their weight
            if (strstr(nm, ".bias") && !strstr(nm, "norm.bias") && !strstr(nm, "positional_embeddings.bias"))
                continue;

            if (strcmp(nm, "lm_head.weight") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t blen = 0; uint32_t soff = 0;
                uint8_t *q = quantize_q8_w32(w, VOCAB, LLM_H, &blen, &soff);
                uint64_t off = bo_append(&bos[M3K_BO_LMHEAD], q, blen);
                add_entry(TID_LM_HEAD, M3K_BO_LMHEAD, off, soff, M3K_FMT_Q8W32, VOCAB, LLM_H, blen);
                free(q); free(w);
                printf("    lm_head -> Q8_W32 (%.1f MiB)\n", blen / 1048576.0);
                continue;
            }
            if (strcmp(nm, "model.transformer.ln_f.weight") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t off = bo_append(&bos[M3K_BO_LMHEAD], w, n * 4);
                add_entry(TID_LLM_LNF, M3K_BO_LMHEAD, off, 0, M3K_FMT_F32, 1, LLM_H, n * 4);
                free(w);
                continue;
            }
            if (strcmp(nm, "model.transformer.wte.embedding") == 0) {
                g_wte_base = st_load_f32(&sh, t, &n);
                continue;
            }
            if (strcmp(nm, "model.transformer.wte.new_embedding") == 0) {
                g_wte_new = st_load_f32(&sh, t, &n);
                continue;
            }

            // LLM decoder blocks: model.transformer.blocks.<L>.<field>
            uint32_t L = 0;
            char field[64] = {0};
            if (sscanf(nm, "model.transformer.blocks.%u.%63s", &L, field) == 2) {
                uint32_t bo = (L < LLM_SPLIT) ? M3K_BO_LLM_A : M3K_BO_LLM_B;
                uint32_t base_tid = TID_LLM_BASE + L * TID_LLM_STRIDE;
                if (strcmp(field, "attn_norm.weight") == 0) {
                    float *w = st_load_f32(&sh, t, &n);
                    uint64_t off = bo_append(&bos[bo], w, n * 4);
                    add_entry(base_tid + LLM_SLOT_ATTN_NORM, bo, off, 0, M3K_FMT_F32, 1, LLM_H, n * 4);
                    free(w);
                } else if (strcmp(field, "ff_norm.weight") == 0) {
                    float *w = st_load_f32(&sh, t, &n);
                    uint64_t off = bo_append(&bos[bo], w, n * 4);
                    add_entry(base_tid + LLM_SLOT_FF_NORM, bo, off, 0, M3K_FMT_F32, 1, LLM_H, n * 4);
                    free(w);
                } else if (strcmp(field, "q_norm.weight") == 0) {
                    g_qnorm_tmp[L] = st_load_f32(&sh, t, &n);
                } else if (strcmp(field, "k_norm.weight") == 0) {
                    g_knorm_tmp[L] = st_load_f32(&sh, t, &n);
                } else if (strcmp(field, "att_proj.weight") == 0 ||
                           strcmp(field, "attn_out.weight") == 0 ||
                           strcmp(field, "ff_proj.weight") == 0 ||
                           strcmp(field, "ff_out.weight") == 0) {
                    uint32_t slot = 0;
                    if (strcmp(field, "att_proj.weight") == 0) slot = LLM_SLOT_ATT_PROJ;
                    else if (strcmp(field, "attn_out.weight") == 0) slot = LLM_SLOT_ATTN_OUT;
                    else if (strcmp(field, "ff_proj.weight") == 0) slot = LLM_SLOT_FF_PROJ;
                    else slot = LLM_SLOT_FF_OUT;
                    float *w = st_load_f32(&sh, t, &n);
                    uint32_t rows = (uint32_t)t->shape[0], cols = (uint32_t)t->shape[1];
                    uint64_t blen = 0; uint32_t smoff = 0;
                    uint8_t *q = quantize_q4_w32(w, rows, cols, &blen, &smoff);
                    uint64_t off = bo_append(&bos[bo], q, blen);
                    add_entry(base_tid + slot, bo, off, smoff, M3K_FMT_Q4W32, rows, cols, blen);
                    free(q); free(w);
                }
                if (g_qnorm_tmp[L] && g_knorm_tmp[L]) {
                    float qk[256];
                    memcpy(qk, g_qnorm_tmp[L], LLM_HD * 4);
                    memcpy(qk + LLM_HD, g_knorm_tmp[L], LLM_HD * 4);
                    uint64_t off = bo_append(&bos[bo], qk, 2 * LLM_HD * 4);
                    add_entry(base_tid + LLM_SLOT_QK_NORM, bo, off, 0, M3K_FMT_F32, 2, LLM_HD, 2 * LLM_HD * 4);
                    free(g_qnorm_tmp[L]); free(g_knorm_tmp[L]);
                    g_qnorm_tmp[L] = g_knorm_tmp[L] = NULL;
                }
                continue;
            }

            // Helper macro for paired weight + bias -> F16_W32 in BO_VISION
            #define PACK_VIS_LIN(tid_, raw_r, raw_c, pad_r, pad_c, bname_) do { \
                const char *bn_ptr_ = (bname_); \
                float *w_ = st_load_f32(&sh, t, &n); \
                float *b_ = NULL; size_t bn_ = 0; \
                if (bn_ptr_) { const StTensor *bt_ = st_find(&sh, bn_ptr_); assert(bt_); b_ = st_load_f32(&sh, bt_, &bn_); } \
                uint64_t blen_ = 0; uint32_t boff_ = 0; \
                uint8_t *pk_ = pack_f16_w32_padded(w_, b_, (raw_r), (raw_c), (pad_r), (pad_c), &blen_, &boff_); \
                uint64_t off_ = bo_append(&bos[M3K_BO_VISION], pk_, blen_); \
                add_entry((tid_), M3K_BO_VISION, off_, boff_, M3K_FMT_F16W32, (pad_r), (pad_c), blen_); \
                free(pk_); free(w_); free(b_); \
            } while (0)

            // Vision top-level & Connector
            if (strcmp(nm, "model.vit.patch_embedding.weight") == 0) {
                PACK_VIS_LIN(TID_VIT_PATCH_EMB, VIT_H, 588, VIT_H, VIT_PPAD, "model.vit.patch_embedding.bias");
            } else if (strcmp(nm, "model.vit.positional_embedding") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t off = bo_append(&bos[M3K_BO_VISION], w, n * 4);
                add_entry(TID_VIT_POS_EMB, M3K_BO_VISION, off, 0, M3K_FMT_F32, 729, VIT_H, n * 4);
                free(w);
            } else if (strcmp(nm, "model.subpatch_pos_embed.proj.weight") == 0) {
                PACK_VIS_LIN(TID_SUBPATCH_POS, 2 * VIT_H, 1536, 2 * VIT_H, 1536, "model.subpatch_pos_embed.proj.bias");
            } else if (strcmp(nm, "model.connector.positional_embeddings.bias") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t off = bo_append(&bos[M3K_BO_VISION], w, n * 4);
                add_entry(TID_CONN_POS_BIAS, M3K_BO_VISION, off, 0, M3K_FMT_F32, 9, 2 * VIT_H, n * 4);
                free(w);
            } else if (strcmp(nm, "model.connector.image_pooling_2d.wq.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_WQ, VIT_H, 2 * VIT_H, VIT_H, 2 * VIT_H, "model.connector.image_pooling_2d.wq.bias");
            } else if (strcmp(nm, "model.connector.image_pooling_2d.wk.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_WK, VIT_H, 2 * VIT_H, VIT_H, 2 * VIT_H, "model.connector.image_pooling_2d.wk.bias");
            } else if (strcmp(nm, "model.connector.image_pooling_2d.wv.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_WV, VIT_H, 2 * VIT_H, VIT_H, 2 * VIT_H, "model.connector.image_pooling_2d.wv.bias");
            } else if (strcmp(nm, "model.connector.image_projector.w1.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_W1, LLM_I, VIT_H, LLM_I, VIT_H, NULL);
            } else if (strcmp(nm, "model.connector.image_projector.w2.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_W2, LLM_H, LLM_I, LLM_H, LLM_I, NULL);
            } else if (strcmp(nm, "model.connector.image_projector.w3.weight") == 0) {
                PACK_VIS_LIN(TID_CONN_W3, LLM_I, VIT_H, LLM_I, VIT_H, NULL);
            // Phase 2 Grounding / Pointing Head weights (all in BO_VISION, ~46 MiB!)
            } else if (strcmp(nm, "model.x_norm.weight") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t off = bo_append(&bos[M3K_BO_VISION], w, n * 4);
                add_entry(TID_GRD_XNORM, M3K_BO_VISION, off, 0, M3K_FMT_F32, 1, LLM_H, n * 4);
                free(w);
            } else if (strcmp(nm, "model.patch_k.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_PATCH_K, 512, LLM_H, 512, LLM_H, "model.patch_k.bias");
            } else if (strcmp(nm, "model.patch_q.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_PATCH_Q, 512, LLM_H, 512, LLM_H, "model.patch_q.bias");
            } else if (strcmp(nm, "model.subpatch_hidden.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_SUB_HID, 512, 2 * VIT_H, 512, 2 * VIT_H, "model.subpatch_hidden.bias");
            } else if (strcmp(nm, "model.subpatch_q.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_SUB_Q, 512, LLM_H, 512, LLM_H, "model.subpatch_q.bias");
            } else if (strcmp(nm, "model.loc_q.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_LOC_Q, 16, LLM_H, 64, LLM_H, "model.loc_q.bias");
            } else if (strcmp(nm, "model.build_subpatch_embeddings.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_BLD_SUB, LLM_H, 512, LLM_H, 512, "model.build_subpatch_embeddings.bias");
            } else if (strcmp(nm, "model.build_location_embeddings.weight") == 0) {
                float *w = st_load_f32(&sh, t, &n);
                uint64_t off = bo_append(&bos[M3K_BO_VISION], w, n * 4);
                add_entry(TID_GRD_BLD_LOC, M3K_BO_VISION, off, 0, M3K_FMT_F32, 16, LLM_H, n * 4);
                free(w);
            } else if (strcmp(nm, "model.subpatch_loc_k.w_in1.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_SLK_IN1, 2048, 512, 2048, 512, NULL);
            } else if (strcmp(nm, "model.subpatch_loc_k.w_in2.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_SLK_IN2, 2048, LLM_H, 2048, LLM_H, NULL);
            } else if (strcmp(nm, "model.subpatch_loc_k.w_out.weight") == 0) {
                PACK_VIS_LIN(TID_GRD_SLK_OUT, 1024, 1024, 1024, 1024, "model.subpatch_loc_k.w_out.bias");
            } else if (strcmp(nm, "model.subpatch_conv.proj.weight") == 0) {
                // Conv2d 1x1 [512, 2304, 1, 1] is identical to Linear [512, 2304]
                PACK_VIS_LIN(TID_GRD_CONV_PROJ, 512, 2 * VIT_H, 512, 2 * VIT_H, "model.subpatch_conv.proj.bias");
            } else if (strcmp(nm, "model.subpatch_conv.conv.weight") == 0) {
                // Conv2d 3x3 [out=512, in=512, kh=3, kw=3] -> permute to [out=512, kh*kw*in=4608] for im2col GEMM!
                float *raw = st_load_f32(&sh, t, &n);
                const StTensor *bt = st_find(&sh, "model.subpatch_conv.conv.bias");
                assert(bt);
                size_t bn = 0; float *b = st_load_f32(&sh, bt, &bn);
                float *perm = malloc(512ull * 4608 * sizeof(float));
                assert(perm);
                for (int oc = 0; oc < 512; oc++) {
                    for (int ic = 0; ic < 512; ic++) {
                        for (int ky = 0; ky < 3; ky++) {
                            for (int kx = 0; kx < 3; kx++) {
                                float v = raw[((size_t)oc * 512 + ic) * 9 + ky * 3 + kx];
                                perm[(size_t)oc * 4608 + (ky * 3 + kx) * 512 + ic] = v;
                            }
                        }
                    }
                }
                uint64_t blen = 0; uint32_t boff = 0;
                uint8_t *pk = pack_f16_w32_padded(perm, b, 512, 4608, 512, 4608, &blen, &boff);
                uint64_t off = bo_append(&bos[M3K_BO_VISION], pk, blen);
                add_entry(TID_GRD_CONV_W, M3K_BO_VISION, off, boff, M3K_FMT_F16W32, 512, 4608, blen);
                free(pk); free(perm); free(raw); free(b);
            } else if (sscanf(nm, "model.vit.transformer.resblocks.%u.%63s", &L, field) == 2 && L < VIT_L) {
                uint32_t base_tid = TID_VIT_BASE + L * TID_VIT_STRIDE;
                char bname[160];
                if (strcmp(field, "attention_norm.weight") == 0 || strcmp(field, "ffn_norm.weight") == 0) {
                    int is_ffn = (field[0] == 'f');
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.%s.bias",
                             L, is_ffn ? "ffn_norm" : "attention_norm");
                    const StTensor *bt = st_find(&sh, bname);
                    assert(bt);
                    float *w = st_load_f32(&sh, t, &n);
                    size_t bn = 0; float *b = st_load_f32(&sh, bt, &bn);
                    float *wb = malloc((n + bn) * 4);
                    memcpy(wb, w, n * 4); memcpy(wb + n, b, bn * 4);
                    uint64_t off = bo_append(&bos[M3K_BO_VISION], wb, (n + bn) * 4);
                    add_entry(base_tid + (is_ffn ? VIT_SLOT_FFN_LN : VIT_SLOT_ATTN_LN),
                              M3K_BO_VISION, off, 0, M3K_FMT_F32, 2, VIT_H, (n + bn) * 4);
                    free(wb); free(w); free(b);
                } else if (strcmp(field, "attention.wq.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.attention.wq.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_WQ, VIT_H, VIT_H, VIT_H, VIT_H, bname);
                } else if (strcmp(field, "attention.wk.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.attention.wk.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_WK, VIT_H, VIT_H, VIT_H, VIT_H, bname);
                } else if (strcmp(field, "attention.wv.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.attention.wv.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_WV, VIT_H, VIT_H, VIT_H, VIT_H, bname);
                } else if (strcmp(field, "attention.wo.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.attention.wo.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_WO, VIT_H, VIT_H, VIT_H, VIT_H, bname);
                } else if (strcmp(field, "feed_forward.w1.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.feed_forward.w1.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_W1, VIT_I, VIT_H, VIT_IPAD, VIT_H, bname);
                } else if (strcmp(field, "feed_forward.w2.weight") == 0) {
                    snprintf(bname, sizeof(bname), "model.vit.transformer.resblocks.%u.feed_forward.w2.bias", L);
                    PACK_VIS_LIN(base_tid + VIT_SLOT_W2, VIT_H, VIT_I, VIT_H, VIT_IPAD, bname);
                }
            }
            #undef PACK_VIS_LIN
        }
        st_close(&sh);
    }

    // Pack concatenated wte [152064, 4096] into BO_WTE as Q8_ROW (row-wise symmetric i8 + f32 scale)
    assert(g_wte_base && g_wte_new);
    {
        uint64_t q_bytes = (uint64_t)VOCAB * LLM_H;
        uint64_t s_bytes = (uint64_t)VOCAB * 4;
        int8_t *qrow = malloc(q_bytes);
        float  *srow = malloc(s_bytes);
        assert(qrow && srow);
        for (uint32_t v = 0; v < VOCAB; v++) {
            const float *src = (v < BASE_VOCAB)
                ? (g_wte_base + (size_t)v * LLM_H)
                : (g_wte_new  + (size_t)(v - BASE_VOCAB) * LLM_H);
            float amax = 0.0f;
            for (uint32_t c = 0; c < LLM_H; c++) { float a = fabsf(src[c]); if (a > amax) amax = a; }
            float scale = amax / 127.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            srow[v] = scale;
            int8_t *dst = qrow + (size_t)v * LLM_H;
            for (uint32_t c = 0; c < LLM_H; c++) {
                int q = (int)lrintf(src[c] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                dst[c] = (int8_t)q;
            }
        }
        uint64_t off = bo_append(&bos[M3K_BO_WTE], qrow, q_bytes);
        assert(fwrite(srow, 1, (size_t)s_bytes, bos[M3K_BO_WTE].fp) == (size_t)s_bytes);
        bos[M3K_BO_WTE].cursor += s_bytes;
        add_entry(TID_WTE, M3K_BO_WTE, off, (uint32_t)q_bytes, M3K_FMT_Q8ROW, VOCAB, LLM_H, q_bytes + s_bytes);
        free(qrow); free(srow); free(g_wte_base); free(g_wte_new);
    }

    // Assemble final .m3k file: 4 KiB header + tensor table + 4 KiB-aligned BO blobs
    M3kHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = M3K_MAGIC; hdr.version = M3K_VERSION;
    hdr.vit_layers = VIT_L; hdr.vit_hidden = VIT_H; hdr.vit_heads = 16; hdr.vit_head_dim = 72;
    hdr.vit_inter = VIT_I; hdr.vit_inter_pad = VIT_IPAD; hdr.vit_patch_size = 14; hdr.vit_grid = 27;
    hdr.vit_patch_dim_pad = VIT_PPAD; hdr.vit_feat_layer0 = 24; hdr.vit_feat_layer1 = 18;
    hdr.conn_heads = 16; hdr.conn_head_dim = 72; hdr.conn_inter = LLM_I; hdr.conn_num_pool_pos = 9;
    hdr.llm_layers = LLM_L; hdr.llm_hidden = LLM_H; hdr.llm_inter = LLM_I;
    hdr.llm_nq = LLM_NQ; hdr.llm_nkv = LLM_NKV; hdr.llm_head_dim = LLM_HD;
    hdr.vocab_size = VOCAB; hdr.max_pos = 16384;
    hdr.rope_theta_bits = f32_bits(1000000.0f);
    hdr.rms_eps_bits = f32_bits(1e-6f);
    hdr.ln_eps_bits = f32_bits(1e-6f);
    hdr.ptr_rope_bits = f32_bits(50000.0f);
    hdr.eos_id = 151645; hdr.pad_id = 151643;
    hdr.img_patch_id = 151938; hdr.img_low_id = 151942; hdr.img_col_id = 151939;
    hdr.img_start_id = 151936; hdr.low_start_id = 151940; hdr.img_end_id = 151937;
    hdr.frame_start_id = 151943; hdr.frame_end_id = 151944;
    hdr.pt_patch_id = 151950; hdr.pt_sub_id = 151951; hdr.pt_loc_id = 151952;
    hdr.seg_mask_id = 151953; hdr.center_patch_id = 151954; hdr.corr_patch_id = 151955;
    hdr.llm_split_layer = LLM_SPLIT;
    hdr.num_tensors = g_num_entries;
    hdr.has_grounding = 1;
    hdr.tensor_table_off = 4096;

    uint64_t file_cur = (4096 + (uint64_t)g_num_entries * sizeof(M3kTensorEntry) + 4095ull) & ~4095ull;
    for (int i = 0; i < 5; i++) {
        hdr.bo_file_off[i] = file_cur;
        hdr.bo_byte_len[i] = (bos[i].cursor + 4095ull) & ~4095ull;
        file_cur += hdr.bo_byte_len[i];
    }

    FILE *out = fopen(out_path, "wb");
    assert(out);
    assert(fwrite(&hdr, 1, sizeof(hdr), out) == sizeof(hdr));
    assert(fwrite(g_entries, sizeof(M3kTensorEntry), g_num_entries, out) == g_num_entries);

    uint8_t *cpbuf = malloc(4 * 1024 * 1024);
    assert(cpbuf);
    for (int i = 0; i < 5; i++) {
        fseeko(out, (off_t)hdr.bo_file_off[i], SEEK_SET);
        fflush(bos[i].fp);
        fseeko(bos[i].fp, 0, SEEK_SET);
        uint64_t rem = bos[i].cursor;
        while (rem > 0) {
            size_t chunk = rem > 4 * 1024 * 1024 ? 4 * 1024 * 1024 : (size_t)rem;
            assert(fread(cpbuf, 1, chunk, bos[i].fp) == chunk);
            assert(fwrite(cpbuf, 1, chunk, out) == chunk);
            rem -= chunk;
        }
        uint64_t pad = hdr.bo_byte_len[i] - bos[i].cursor;
        if (pad > 0) {
            memset(cpbuf, 0, (size_t)pad);
            assert(fwrite(cpbuf, 1, (size_t)pad, out) == (size_t)pad);
        }
        fclose(bos[i].fp);
        unlink(bos[i].path);
        printf("    BO[%d]: %.2f MiB\n", i, hdr.bo_byte_len[i] / 1048576.0);
    }
    free(cpbuf);
    fclose(out);
    printf("DONE %s: %u tensors, total %.2f GiB\n", out_path, g_num_entries, file_cur / 1073741824.0);
    return 0;
}
