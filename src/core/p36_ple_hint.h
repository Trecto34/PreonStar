/* Page-aligned, merged madvise(MADV_WILLNEED) ranges for PLE n-gram rows (ple_ngram.bin mmap).
 *
 * Pure helper: no GPU, no session, so tests/test_ple_hint.c can check it without a model.
 * Each input range [addr[i], addr[i] + len[i]) is rounded out to whole pages; ranges whose pages
 * touch or overlap become one range, so a batch of rows costs one madvise per run of pages.
 * Output is sorted by start.  out_lo/out_hi need room for n entries.  Returns the merged count. */
#ifndef P36_PLE_HINT_H
#define P36_PLE_HINT_H

#include <stddef.h>
#include <stdint.h>

static inline size_t p36_ple_hint_merge(const uintptr_t *addr, const uint64_t *len, size_t n,
                                        uintptr_t page, uintptr_t *out_lo, uintptr_t *out_hi) {
    const uintptr_t mask = ~(page - 1u);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (len[i] == 0) continue;
        const uintptr_t lo = addr[i] & mask;
        const uintptr_t hi = (addr[i] + (uintptr_t)len[i] + page - 1u) & mask;
        /* insertion sort by lo: n is one verify batch (at most 16 tokens x 16 heads) */
        size_t j = m;
        while (j > 0 && out_lo[j - 1] > lo) {
            out_lo[j] = out_lo[j - 1];
            out_hi[j] = out_hi[j - 1];
            j--;
        }
        out_lo[j] = lo;
        out_hi[j] = hi;
        m++;
    }
    size_t w = 0;
    for (size_t r = 0; r < m; r++) {
        if (w > 0 && out_lo[r] <= out_hi[w - 1]) {
            if (out_hi[r] > out_hi[w - 1]) out_hi[w - 1] = out_hi[r];
        } else {
            out_lo[w] = out_lo[r];
            out_hi[w] = out_hi[r];
            w++;
        }
    }
    return w;
}

#endif
