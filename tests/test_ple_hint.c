/* CPU-only test of the PLE prefetch range helper (src/core/p36_ple_hint.h, PS-17).
 * Checks page rounding, merging of touching or overlapping page runs, sorting, and skipping of empty ranges. */
#include <stdio.h>
#include <stdint.h>
#include "p36_ple_hint.h"

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", m, __LINE__); g_fail++; } } while (0)

#define PAGE ((uintptr_t)4096)

/* Runs the helper on n ranges and compares the merged output with the expected [lo, hi) pairs. */
static void expect(const char *name, const uintptr_t *addr, const uint64_t *len, size_t n,
                   const uintptr_t *want_lo, const uintptr_t *want_hi, size_t want_n) {
    uintptr_t lo[64], hi[64];
    size_t m = p36_ple_hint_merge(addr, len, n, PAGE, lo, hi);
    char msg[128];
    snprintf(msg, sizeof(msg), "%s: merged count", name);
    CHECK(m == want_n, msg);
    for (size_t i = 0; m == want_n && i < want_n; i++) {
        snprintf(msg, sizeof(msg), "%s: range %zu", name, i);
        CHECK(lo[i] == want_lo[i] && hi[i] == want_hi[i], msg);
    }
}

int main(void) {
    {   /* two rows in one page: one page-aligned range */
        const uintptr_t a[] = { 4096 + 10, 4096 + 500 };
        const uint64_t l[] = { 68, 68 };
        const uintptr_t wl[] = { 4096 }, wh[] = { 8192 };
        expect("same page", a, l, 2, wl, wh, 1);
    }
    {   /* a row that crosses a page boundary rounds out to both pages */
        const uintptr_t a[] = { 4090 };
        const uint64_t l[] = { 68 };
        const uintptr_t wl[] = { 0 }, wh[] = { 8192 };
        expect("page cross", a, l, 1, wl, wh, 1);
    }
    {   /* adjacent pages (one ends where the next starts) merge into one run */
        const uintptr_t a[] = { 100, 4096 + 8 };
        const uint64_t l[] = { 4000, 16 };
        const uintptr_t wl[] = { 0 }, wh[] = { 8192 };
        expect("adjacent pages", a, l, 2, wl, wh, 1);
    }
    {   /* far pages stay separate, output sorted even when the input is not */
        const uintptr_t a[] = { 10 * PAGE + 4, 2 * PAGE + 4, 2 * PAGE + 100 };
        const uint64_t l[] = { 8, 8, 8 };
        const uintptr_t wl[] = { 2 * PAGE, 10 * PAGE }, wh[] = { 3 * PAGE, 11 * PAGE };
        expect("sorted, far", a, l, 3, wl, wh, 2);
    }
    {   /* a zero-length range is skipped */
        const uintptr_t a[] = { 3 * PAGE, 5 * PAGE };
        const uint64_t l[] = { 0, 1 };
        const uintptr_t wl[] = { 5 * PAGE }, wh[] = { 6 * PAGE };
        expect("zero len", a, l, 2, wl, wh, 1);
    }
    {   /* empty batch */
        expect("empty", NULL, NULL, 0, NULL, NULL, 0);
    }
    if (g_fail) {
        fprintf(stderr, "test_ple_hint: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("test_ple_hint: ok\n");
    return 0;
}
