// tests/test_tiny_e2e.c — Full End-to-End Live RX 6700 XT Verification of Bare-Metal Molmo3 Engine
// Compares ViT+Connector image_features, Qwen3 prefill logits, and all 5 greedy generated tokens
// against the independent FP64 golden oracle (build/golden_tiny.bin)!
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t opaque[56576]; } M3Engine;

extern int64_t k_eng_init(M3Engine *eng, const char *m3k_path);
extern void    k_eng_destroy(M3Engine *eng);
extern int64_t k_eng_encode_image(M3Engine *eng, const float *pixels, const int32_t *pooling,
                                  const int32_t *pos_ids, uint32_t n_crops, uint32_t n_img_toks);
extern int64_t k_eng_prefill(M3Engine *eng, const uint32_t *prompt_ids, const uint32_t *max_kv_pos,
                             uint32_t prompt_len, uint32_t n_img_toks);
extern int64_t k_eng_decode_step(M3Engine *eng, uint32_t token_id);
extern int64_t k_eng_read_vram(M3Engine *eng, uint64_t gpu_va, void *host_dst, uint64_t byte_len);

static double cosine_sim(const float *a, const float *b, size_t n, double *out_max_err) {
    double dot = 0.0, na = 0.0, nb = 0.0, me = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > me) me = e;
    }
    *out_max_err = me;
    return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

int main(void) {
    FILE *fg = fopen("build/golden_tiny.bin", "rb");
    assert(fg);
    uint32_t meta[4];
    assert(fread(meta, 4, 4, fg) == 4);
    uint32_t n_crops = meta[0], n_img_tok = meta[1], prompt_len = meta[2], n_gen = meta[3];
    uint32_t prompt[64], max_kv[64], gold_toks[16];
    int32_t pooling[64], pos_ids[128];
    float pixels[16 * 640], gold_img[4 * 128], gold_logits[512];
    float gold_patch_k[4 * 64], gold_post_logits[512];
    uint32_t gold_grd[4];

    assert(fread(prompt, 4, prompt_len, fg) == prompt_len);
    assert(fread(max_kv, 4, prompt_len, fg) == prompt_len);
    assert(fread(pooling, 4, n_img_tok * 4, fg) == n_img_tok * 4);
    assert(fread(pos_ids, 4, n_crops * 16 * 3, fg) == n_crops * 16 * 3);
    assert(fread(pixels, 4, n_crops * 16 * 640, fg) == n_crops * 16 * 640);
    assert(fread(gold_img, 4, n_img_tok * 128, fg) == n_img_tok * 128);
    assert(fread(gold_logits, 4, 512, fg) == 512);
    assert(fread(gold_toks, 4, n_gen, fg) == n_gen);
    assert(fread(gold_patch_k, 4, n_img_tok * 64, fg) == n_img_tok * 64);
    assert(fread(gold_grd, 4, 4, fg) == 4);
    assert(fread(gold_post_logits, 4, 512, fg) == 512);
    fclose(fg);

    M3Engine *eng = calloc(1, sizeof(M3Engine));
    assert(eng);
    assert(k_eng_init(eng, "build/test_tiny.m3k") == 1);

    // 1. Run bare-metal ViT + Connector + Phase 2 subpatch precompute on RX 6700 XT
    assert(k_eng_encode_image(eng, pixels, pooling, pos_ids, n_crops, n_img_tok) == 1);

    // Read image_features back from bo_scratch + off_img_feats (offsets from M3Engine layout)
    uint64_t scratch_gpu_va = 0, off_img_feats = 0, off_logits = 0, grd_host = 0;
    memcpy(&scratch_gpu_va, eng->opaque + 4520, 8);
    memcpy(&off_img_feats,  eng->opaque + 5192, 8);
    memcpy(&off_logits,     eng->opaque + 5216, 8);
    memcpy(&grd_host,       eng->opaque + 5264, 8);

    float got_img[4 * 128];
    assert(k_eng_read_vram(eng, scratch_gpu_va + off_img_feats, got_img, sizeof(got_img)) == 1);
    double img_me = 0.0;
    double img_cos = cosine_sim(got_img, gold_img, n_img_tok * 128, &img_me);
    printf("ViT+Connector image_features: cosine=%.8f max_abs_err=%.2e\n", img_cos, img_me);
    printf("  got[0..3]  = [%.5f, %.5f, %.5f, %.5f]\n", got_img[0], got_img[1], got_img[2], got_img[3]);
    printf("  gold[0..3] = [%.5f, %.5f, %.5f, %.5f]\n", gold_img[0], gold_img[1], gold_img[2], gold_img[3]);
    fflush(stdout);
    assert(img_cos > 0.9999 && img_me < 1e-3);

    // 2. Run bare-metal Qwen3 prefill (hybrid bidirectional vision mask + Phase 2 patch_k!)
    int64_t tok0 = k_eng_prefill(eng, prompt, max_kv, prompt_len, n_img_tok);
    assert(tok0 >= 0);

    float got_logits[512];
    assert(k_eng_read_vram(eng, scratch_gpu_va + off_logits, got_logits, sizeof(got_logits)) == 1);
    double log_me = 0.0;
    double log_cos = cosine_sim(got_logits, gold_logits, 512, &log_me);
    printf("Qwen3 Prefill first_logits:   cosine=%.8f max_abs_err=%.2e\n", log_cos, log_me);
    assert(log_cos > 0.9995 && log_me < 5e-3);

    // Verify Phase 2 patch_k (with pointer RoPE theta=50000!) matches FP64 oracle!
    const float *got_pk = (const float *)((const uint8_t *)grd_host + 4194304);
    double pk_me = 0.0;
    double pk_cos = cosine_sim(got_pk, gold_patch_k, n_img_tok * 64, &pk_me);
    printf("Phase2 patch_k (ptr RoPE):    cosine=%.8f max_abs_err=%.2e\n", pk_cos, pk_me);
    assert(pk_cos > 0.9995 && pk_me < 5e-3);

    // 3. Run 4 decode steps (1 PM4 IB per token!) and verify exact 5-token greedy match!
    uint32_t got_toks[16] = {0};
    got_toks[0] = (uint32_t)tok0;
    for (uint32_t s = 1; s < n_gen; s++) {
        int64_t nxt = k_eng_decode_step(eng, got_toks[s - 1]);
        assert(nxt >= 0);
        got_toks[s] = (uint32_t)nxt;
    }
    printf("Greedy tokens GOT : [%u, %u, %u, %u, %u]\n", got_toks[0], got_toks[1], got_toks[2], got_toks[3], got_toks[4]);
    printf("Greedy tokens GOLD: [%u, %u, %u, %u, %u]\n", gold_toks[0], gold_toks[1], gold_toks[2], gold_toks[3], gold_toks[4]);
    for (uint32_t s = 0; s < n_gen; s++) assert(got_toks[s] == gold_toks[s]);

    // 4. Phase 2 Grounding forced pointing trace: re-prefill, then feed T_CENTER(418) -> T_PT_SUB(415) -> T_PT_LOC(416) -> 55!
    assert(k_eng_prefill(eng, prompt, max_kv, prompt_len, n_img_tok) == (int64_t)gold_toks[0]);
    int64_t g0 = k_eng_decode_step(eng, 418); // T_CENTER
    assert(g0 >= 414 && g0 <= 418 && g0 != 417); // constrained to grounding tokens!
    int64_t g1 = k_eng_decode_step(eng, 415); // T_PT_SUB
    assert(g1 == 416);                        // forced T_PT_LOC!
    int64_t g2 = k_eng_decode_step(eng, 416); // T_PT_LOC
    assert(g2 >= 0);
    uint32_t got_patch = 0, got_sub = 0, got_loc = 0, got_valid = 0;
    memcpy(&got_patch, eng->opaque + 5336, 4);
    memcpy(&got_sub,   eng->opaque + 5340, 4);
    memcpy(&got_loc,   eng->opaque + 5344, 4);
    memcpy(&got_valid, eng->opaque + 5372, 4);
    assert(got_valid == 1);

    int64_t g3 = k_eng_decode_step(eng, 55);  // normal token with location feedback!
    assert(g3 >= 0);
    float got_post_logits[512];
    assert(k_eng_read_vram(eng, scratch_gpu_va + off_logits, got_post_logits, sizeof(got_post_logits)) == 1);
    double pl_me = 0.0;
    double pl_cos = cosine_sim(got_post_logits, gold_post_logits, 512, &pl_me);
    printf("Phase2 Grounding GOT : (%u,%u,%u)->%ld | post_logits cos=%.8f max_err=%.2e\n",
           got_patch, got_sub, got_loc, (long)g3, pl_cos, pl_me);
    printf("Phase2 Grounding GOLD: (%u,%u,%u)->%u\n",
           gold_grd[0], gold_grd[1], gold_grd[2], gold_grd[3]);
    assert(got_patch == gold_grd[0] && got_sub == gold_grd[1] && got_loc == gold_grd[2]);
    assert((uint32_t)g3 == gold_grd[3]);
    assert(pl_cos > 0.9995 && pl_me < 5e-3);

    k_eng_destroy(eng);
    free(eng);
    printf("TINY_MOLMO3_E2E_GPU_PASS\n");
    return 0;
}
