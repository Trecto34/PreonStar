/* Fuzz harness for p36_json_mode.h incremental JSON prefix validator. */
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/p36_json_mode.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    p36_json_state j;
    p36_json_init(&j);

    bool ok = true;
    for (size_t i = 0; i < size; i++) {
        bool step = p36_json_feed(&j, data[i]);
        if (!step) {
            ok = false;
            assert(j.st == P36_JS_BAD);
            assert(!p36_json_complete(&j));
        } else if (!ok) {
            /* Once BAD, p36_json_feed must never return true again. */
            abort();
        }
    }
    bool done = p36_json_complete(&j);
    if (!ok) assert(!done);

    if (size > 0) {
        p36_json_state j2, out;
        p36_json_init(&j2);
        bool try_ok = p36_json_try(&j2, (const char *)data, size, &out);
        assert(try_ok == ok);
        if (try_ok) {
            assert(p36_json_complete(&out) == done);
            assert(out.st == j.st && out.depth == j.depth);
        }
        /* Split into two chunks at midpoint to exercise incremental try. */
        size_t mid = size / 2;
        if (mid > 0 && mid < size) {
            p36_json_state j3, o1, o2;
            p36_json_init(&j3);
            bool k1 = p36_json_try(&j3, (const char *)data, mid, &o1);
            bool k2 = k1 && p36_json_try(&o1, (const char *)data + mid, size - mid, &o2);
            assert(k2 == ok);
            if (k2) assert(p36_json_complete(&o2) == done);
        }
    }
    return 0;
}

#ifdef FUZZ_STANDALONE
static int run_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 1;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return 1;
    }
    rewind(fp);
    uint8_t *buf = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf) {
        fclose(fp);
        return 1;
    }
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf, (size_t)len);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) return 1;
        }
        return 0;
    }

    static const char *const seeds[] = {
        "",
        "{}",
        "  \t\r\n{\"a\":1,\"b\":[true,false,null,-0.25e+10,\"\\u00e9\\n\\\\\\/\"]}  ",
        "{\"a\":\"\\u12g4\"}",
        "{\"a\":\"\x01\x1f\"}",
        "{\"a\":01}",
        "{\"a\":1e}",
        "{\"a\":1e-}",
        "{\"a\":1.}",
        "{\"a\":[1}",
        "{\"a\":1}}",
        "{\"a\":1} x",
        "[]",
        "123",
    };
    for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
        LLVMFuzzerTestOneInput((const uint8_t *)seeds[i], strlen(seeds[i]));
    }

    /* Deep nesting at and above P36_JSON_MAX_DEPTH, plus embedded NUL. */
    char deep[256];
    memset(deep, '[', sizeof(deep));
    memcpy(deep, "{\"k\":", 5);
    LLVMFuzzerTestOneInput((const uint8_t *)deep, sizeof(deep));

    const uint8_t nul_case[] = {'{', '"', 'a', '"', ':', '"', 'x', 0, 'y', '"', '}'};
    LLVMFuzzerTestOneInput(nul_case, sizeof(nul_case));

    puts("fuzz_json_mode: smoke ok");
    return 0;
}
#endif
