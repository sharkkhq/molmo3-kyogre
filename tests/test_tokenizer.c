// tests/test_tokenizer.c — Verifies Bare-Metal Kyogre Qwen2 BPE Tokenizer against real models/molmo3-8b.m3t
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { uint8_t opaque[72]; } Tokenizer;
typedef struct { const uint8_t *ptr; uint64_t len; } TokSlice;

extern int64_t  k_tok_init(Tokenizer *t, const void *buf, uint64_t len);
extern TokSlice k_tok_decode(const Tokenizer *t, uint32_t id);
extern int64_t  k_tok_encode(const Tokenizer *t, const char *text, uint64_t len,
                             uint32_t *out, uint64_t cap, uint32_t *scratch);

int main(int argc, char **argv) {
    const char *m3t_path = (argc > 1) ? argv[1] : "models/molmo3-8b.m3t";
    int fd = open(m3t_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Cannot open %s\n", m3t_path);
        return 1;
    }
    struct stat st;
    assert(fstat(fd, &st) == 0);
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    assert(map != MAP_FAILED);

    Tokenizer tok;
    assert(k_tok_init(&tok, map, (uint64_t)st.st_size) == 1);

    const char *cases[] = {
        "Hello, world!",
        "<|im_start|>user\n<low_res_im_start><im_low><im_low><im_end><im_start><im_patch><im_col><im_end>Describe this UI screenshot.<|im_end|>\n<|im_start|>assistant\n",
        "Don't panic: it's 2026, we'll verify 12345px alignment & JSON {\"ok\": true, \"x\": -42}!",
        "  leading   spaces\n\n\tindented_fn(a, b) -> u64\n",
        "Check button text: \"Submit\" vs \"Cancel\" — UTF-8 café 🚀",
        "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>",
    };
    uint32_t ids[4096], scratch[4096];
    char decoded[8192];

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const char *s = cases[ci];
        size_t slen = strlen(s);
        int64_t n = k_tok_encode(&tok, s, slen, ids, 4096, scratch);
        assert(n > 0);

        // Exact lossless round-trip verification!
        size_t pos = 0;
        for (int64_t i = 0; i < n; i++) {
            TokSlice sl = k_tok_decode(&tok, ids[i]);
            assert(sl.ptr != NULL && pos + sl.len < sizeof(decoded));
            memcpy(decoded + pos, sl.ptr, sl.len);
            pos += sl.len;
        }
        decoded[pos] = '\0';
        assert(pos == slen && memcmp(decoded, s, slen) == 0);

        printf("CASE %zu (%lld toks): [", ci, (long long)n);
        for (int64_t i = 0; i < n && i < 16; i++) printf("%u%s", ids[i], (i + 1 < n && i < 15) ? "," : "");
        if (n > 16) printf(",...");
        printf("] roundtrip=EXACT\n");

        // Verify Molmo3 special token IDs in case 1 match config.json!
        if (ci == 1) {
            assert(ids[0] == 151644); // <|im_start|>
            assert(ids[3] == 151940); // <low_res_im_start>
            assert(ids[4] == 151942); // <im_low>
            assert(ids[5] == 151942); // <im_low>
            assert(ids[6] == 151937); // <im_end>
            assert(ids[7] == 151936); // <im_start>
            assert(ids[8] == 151938); // <im_patch>
            assert(ids[9] == 151939); // <im_col>
            assert(ids[10] == 151937); // <im_end>
            assert(ids[n - 3] == 151644); // <|im_start|>
        }
        if (ci == 5) {
            assert(ids[0] == 151950); // <|POINT_PATCH|>
            assert(ids[1] == 151951); // <|POINT_SUBPATCH|>
            assert(ids[2] == 151952); // <|POINT_LOC|>
            assert(ids[4] == 151950); // <|POINT_PATCH|>
        }
    }

    munmap(map, (size_t)st.st_size);
    printf("TOKENIZER_PASS\n");
    return 0;
}
