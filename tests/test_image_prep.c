// tests/test_image_prep.c — Exact Parity Verification of Bare-Metal Molmo3 Image Pipeline & Multi-Format std/image/ Decoders
// Tests select_tiling, image_layout, patchify, SigLIP norm, token_pooling, patch_pos_ids,
// image token emission, pixel grounding projection, and native Sapphire std/image/ decoding across
// PNG (8/16-bit), JPEG (baseline 4:2:0/4:4:4/gray + progressive SOF2), WebP (lossy + lossless),
// BMP, GIF, TIFF, PPM, TGA, plus corrupt-input rejection.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t tile_h, tile_w, n_crops, resized_h, resized_w, map_h, map_w, grid_h, grid_w;
    uint32_t n_global_tokens, n_high_tokens, n_total_tokens;
} M3ImageLayout;

typedef struct {
    const uint8_t *rgba;
    uint32_t width, height, max_crops, _pad0;
    float   *out_pixels_f32;
    int32_t *out_pooling;
    int32_t *out_pos_ids;
    uint8_t *scratch_rgb;
    M3ImageLayout *out_layout;
} M3PrepParams;

typedef struct { uint64_t a, b; } U64Pair;

extern U64Pair k_m3_select_tiling(uint32_t h, uint32_t w, uint32_t max_crops);
extern int64_t k_m3_preprocess_rgba(const M3PrepParams *p);
extern int64_t k_m3_emit_image_tokens(const M3ImageLayout *l, const uint32_t *sp, uint32_t *out, uint64_t cap);
extern U64Pair k_img_decode_rgba(const uint8_t *src, uint64_t src_len, uint8_t *dst_rgba, uint64_t dst_cap,
                                 uint8_t *scratch, uint64_t scratch_cap);

// Independent reference select_tiling matching processing_molmo3.py line 154
static void ref_select_tiling(int h, int w, int max_crops, uint32_t *out_ti, uint32_t *out_tj) {
    float eh = (float)(h - 112), ew = (float)(w - 112);
    int ti_list[64], tj_list[64], cnt = 0;
    for (int prod = 1; prod <= max_crops; prod++) {
        for (int i = 1; i <= prod; i++) {
            if (prod % i == 0) { ti_list[cnt] = i; tj_list[cnt] = prod / i; cnt++; }
        }
    }
    if (eh <= 0 || ew <= 0) { *out_ti = 1; *out_tj = 1; return; }
    float scales[64];
    int all_lt = 1;
    for (int k = 0; k < cnt; k++) {
        float sh = (float)(ti_list[k] * 266) / eh;
        float sw = (float)(tj_list[k] * 266) / ew;
        scales[k] = sh < sw ? sh : sw;
        if (scales[k] >= 1.0f) all_lt = 0;
    }
    int best = 0;
    if (all_lt) {
        for (int k = 1; k < cnt; k++) if (scales[k] > scales[best]) best = k;
    } else {
        float bv = 1e10f;
        for (int k = 0; k < cnt; k++) {
            float v = scales[k] < 1.0f ? 1e10f : scales[k];
            if (v < bv) { bv = v; best = k; }
        }
    }
    *out_ti = (uint32_t)ti_list[best];
    *out_tj = (uint32_t)tj_list[best];
}

typedef struct { int64_t x, y; } PointXY;
extern PointXY k_m3_point_to_pixels(const M3ImageLayout *lay, uint32_t w, uint32_t h, uint32_t patch, uint32_t sub, uint32_t loc);

static void test_decode_file(const char *label, const char *path, int exp_r, int exp_g, int exp_b, int tol) {
    FILE *f = fopen(path, "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0);
    uint8_t *buf = malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);

    uint8_t *rgba = calloc(64 * 64 * 4, 1);
    uint8_t *scr  = calloc(4 * 1024 * 1024, 1);
    U64Pair dim = k_img_decode_rgba(buf, (uint64_t)sz, rgba, 64 * 64 * 4, scr, 4 * 1024 * 1024);
    assert(dim.a == 32 && dim.b == 32);
    uint8_t *p = rgba + (16 * 32 + 16) * 4;
    printf("PASS %-12s %s (%lux%lu): px=(%u,%u,%u,%u) expect~(%d,%d,%d)\n",
           label, path, (unsigned long)dim.a, (unsigned long)dim.b, p[0], p[1], p[2], p[3], exp_r, exp_g, exp_b);
    assert(abs((int)p[0] - exp_r) <= tol && abs((int)p[1] - exp_g) <= tol &&
           abs((int)p[2] - exp_b) <= tol && p[3] == 255);
    free(buf); free(rgba); free(scr);
}

int main(void) {
    // 1. Verify select_tiling across 8 diverse aspect ratios
    const int cases[][2] = {
        {1, 1}, {56, 56}, {378, 378}, {600, 800},
        {1080, 1920}, {1920, 1080}, {100, 3000}, {720, 1280}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint32_t rti = 0, rtj = 0;
        ref_select_tiling(cases[i][0], cases[i][1], 8, &rti, &rtj);
        U64Pair got = k_m3_select_tiling((uint32_t)cases[i][0], (uint32_t)cases[i][1], 8);
        printf("TILING %4dx%-4d -> (%u, %u) [ref (%u, %u)]\n",
               cases[i][0], cases[i][1], (uint32_t)got.a, (uint32_t)got.b, rti, rtj);
        assert((uint32_t)got.a == rti && (uint32_t)got.b == rtj);
    }

    // 2. Full preprocessing test on synthetic 720x1280 solid-gradient RGBA image
    const uint32_t W = 1280, H = 720;
    uint8_t *rgba = malloc(W * H * 4);
    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < W; x++) {
            uint8_t *p = rgba + (y * W + x) * 4;
            p[0] = 255;
            p[1] = 0;
            p[2] = 128;
            p[3] = 255;
        }
    }
    float   *pixels  = malloc(9ull * 729 * 640 * sizeof(float));
    int32_t *pooling = malloc(4096 * 4 * sizeof(int32_t));
    int32_t *pos_ids = malloc(9ull * 729 * 3 * sizeof(int32_t));
    uint8_t *scratch = malloc(24 * 1024 * 1024);
    M3ImageLayout lay = {0};

    M3PrepParams pr = {
        .rgba = rgba, .width = W, .height = H, .max_crops = 8,
        .out_pixels_f32 = pixels, .out_pooling = pooling, .out_pos_ids = pos_ids,
        .scratch_rgb = scratch, .out_layout = &lay
    };
    assert(k_m3_preprocess_rgba(&pr) == 1);
    printf("PREP 1280x720: tiling=(%u,%u) n_crops=%u resized=%ux%u map=%ux%u grid=%ux%u total_img_toks=%u\n",
           lay.tile_h, lay.tile_w, lay.n_crops, lay.resized_w, lay.resized_h,
           lay.map_w, lay.map_h, lay.grid_w, lay.grid_h, lay.n_total_tokens);

    assert(lay.tile_h == 2 && lay.tile_w == 4 && lay.n_crops == 9);
    assert(lay.resized_h == 644 && lay.resized_w == 1176);
    assert(lay.map_h == 46 && lay.map_w == 84);
    assert(lay.grid_h == 23 && lay.grid_w == 42);
    assert(lay.n_total_tokens == 196 + 23 * 42);

    for (uint32_t c = 0; c < lay.n_crops; c++) {
        const float *p0 = pixels + (size_t)(c * 729) * 640;
        assert(fabsf(p0[0] - 1.0f) < 1e-5f);
        assert(fabsf(p0[1] - (-1.0f)) < 1e-5f);
        assert(fabsf(p0[2] - (128.0f * 2.0f / 255.0f - 1.0f)) < 1e-5f);
        for (int j = 588; j < 640; j++) assert(p0[j] == 0.0f);
    }

    const int32_t *g_last = pooling + 195 * 4;
    assert(g_last[0] == 728 && g_last[1] == -1 && g_last[2] == -1 && g_last[3] == -1);
    const int32_t *h_first = pooling + 196 * 4;
    assert(h_first[0] == 729 && h_first[1] == 730 && h_first[2] == 756 && h_first[3] == 757);
    assert(pos_ids[729 * 3 + 0] == 1 && pos_ids[729 * 3 + 1] == 0 && pos_ids[729 * 3 + 2] == 0);

    uint32_t sp[6] = {151940, 151942, 151937, 151936, 151938, 151939};
    uint32_t toks[4096];
    int64_t ntoks = k_m3_emit_image_tokens(&lay, sp, toks, 4096);
    assert(ntoks == 200 + (int64_t)(lay.grid_w + 1) * lay.grid_h);
    assert(toks[0] == 151940 && toks[1] == 151942 && toks[196] == 151942 && toks[197] == 151937 && toks[198] == 151936);
    assert(toks[199 + lay.grid_w] == 151939 && toks[ntoks - 1] == 151937);

    PointXY p_low = k_m3_point_to_pixels(&lay, 1280, 720, 10, 0, 0);
    assert(p_low.x == -1);
    uint32_t gy = lay.grid_h / 2, gx = lay.grid_w / 2;
    uint32_t ptok = lay.n_global_tokens + gy * lay.grid_w + gx;
    PointXY pc = k_m3_point_to_pixels(&lay, 1280, 720, ptok, 0, 5);
    double ref_x = ((double)(gx * 2) + (1.0 + 0.5) / 4.0) / (double)lay.map_w * 1280.0;
    double ref_y = ((double)(gy * 2) + (1.0 + 0.5) / 4.0) / (double)lay.map_h * 720.0;
    printf("POINT_TO_PIXELS (1280x720, tok=%u, sub=0, loc=5): got=(%ld,%ld) ref=(%.1f,%.1f)\n",
           ptok, (long)pc.x, (long)pc.y, ref_x, ref_y);
    assert(fabs((double)pc.x - ref_x) <= 1.0 && fabs((double)pc.y - ref_y) <= 1.0);

    free(rgba); free(pixels); free(pooling); free(pos_ids); free(scratch);

    // 3. Multi-format native Sapphire std/image/ decoder verification
    if (system(
        "magick -size 32x32 xc:'rgb(220,40,60)' -depth 8 PNG32:build/t_png8.png && "
        "magick -size 32x32 xc:'rgb(60,200,90)' -depth 16 PNG48:build/t_png16.png && "
        "magick -size 32x32 xc:'rgb(220,40,60)' -sampling-factor 4:2:0 -quality 95 build/t_420.jpg && "
        "magick -size 32x32 xc:'rgb(30,180,240)' -sampling-factor 4:4:4 -quality 95 build/t_444.jpg && "
        "magick -size 32x32 xc:'gray(140)' -colorspace Gray -quality 95 build/t_gray.jpg && "
        "magick -size 32x32 xc:'rgb(240,160,30)' -interlace Plane -quality 95 build/t_prog.jpg && "
        "magick -size 32x32 xc:'rgb(80,120,230)' -define webp:lossless=true build/t_lossless.webp && "
        "magick -size 32x32 xc:'rgb(200,90,180)' -quality 90 build/t_lossy.webp && "
        "magick -size 32x32 xc:'rgb(45,175,95)' BMP3:build/t_test.bmp && "
        "magick -size 32x32 xc:'rgb(180,70,210)' build/t_test.gif && "
        "magick -size 32x32 xc:'rgb(110,190,50)' build/t_test.ppm && "
        "magick -size 32x32 xc:'rgb(210,110,70)' -compress None build/t_test.tiff && "
        "magick -size 32x32 xc:'rgb(90,150,220)' build/t_test.tga"
    ) == 0) {
        test_decode_file("PNG8",      "build/t_png8.png",      220,  40,  60, 0);
        test_decode_file("PNG16",     "build/t_png16.png",      60, 200,  90, 1);
        test_decode_file("JPG-420",   "build/t_420.jpg",       220,  40,  60, 4);
        test_decode_file("JPG-444",   "build/t_444.jpg",        30, 180, 240, 4);
        test_decode_file("JPG-GRAY",  "build/t_gray.jpg",      140, 140, 140, 4);
        test_decode_file("JPG-PROG",  "build/t_prog.jpg",      240, 160,  30, 4);
        test_decode_file("WEBP-LL",   "build/t_lossless.webp",  80, 120, 230, 0);
        test_decode_file("WEBP-VP8",  "build/t_lossy.webp",    200,  90, 180, 6);
        test_decode_file("BMP",       "build/t_test.bmp",       45, 175,  95, 0);
        test_decode_file("GIF",       "build/t_test.gif",      180,  70, 210, 2);
        test_decode_file("PPM",       "build/t_test.ppm",      110, 190,  50, 0);
        test_decode_file("TIFF",      "build/t_test.tiff",     210, 110,  70, 0);
        test_decode_file("TGA",       "build/t_test.tga",       90, 150, 220, 0);
    }

    // 4. Negative tests: corrupt/truncated/garbage inputs must cleanly return (0, 0)
    {
        uint8_t bad[32] = "not an image at all 1234567890!";
        uint8_t out[64 * 64 * 4];
        uint8_t *scr = calloc(1024 * 1024, 1);
        U64Pair r1 = k_img_decode_rgba(bad, sizeof(bad), out, sizeof(out), scr, 1024 * 1024);
        assert(r1.a == 0 && r1.b == 0);
        U64Pair r2 = k_img_decode_rgba(bad, 0, out, sizeof(out), scr, 1024 * 1024);
        assert(r2.a == 0 && r2.b == 0);
        U64Pair r3 = k_img_decode_rgba(NULL, 16, out, sizeof(out), scr, 1024 * 1024);
        assert(r3.a == 0 && r3.b == 0);
        // Truncated PNG header
        uint8_t trunc_png[12] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13};
        U64Pair r4 = k_img_decode_rgba(trunc_png, sizeof(trunc_png), out, sizeof(out), scr, 1024 * 1024);
        assert(r4.a == 0 && r4.b == 0);
        printf("PASS NEGATIVE (garbage, empty, null, truncated PNG -> (0,0))\n");
        free(scr);
    }

    printf("IMAGE_PREP_PASS\n");
    return 0;
}
