/* p36_load_prof.h - opt-in per-phase startup/load profiler (P36_LOAD_PROF=1).
 *
 * Pure C99, header-only, zero overhead when disabled (single cached flag).
 * Reports monotonic wall-clock milliseconds (and MiB, MiB/s when bytes > 0)
 * to stderr with the "p36: load_prof <phase>:" prefix. */
#ifndef P36_LOAD_PROF_H
#define P36_LOAD_PROF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline bool p36_load_prof_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("P36_LOAD_PROF");
        cached = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

static inline uint64_t p36_load_prof_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline double p36_load_prof_ns_to_ms(uint64_t dt_ns) {
    return (double)dt_ns * 1.0e-6;
}

static inline double p36_load_prof_elapsed_ms(uint64_t t0_ns) {
    uint64_t now = p36_load_prof_now_ns();
    return now >= t0_ns ? p36_load_prof_ns_to_ms(now - t0_ns) : 0.0;
}

static inline void p36_load_prof_log(const char *phase, double ms, uint64_t bytes) {
    if (!p36_load_prof_enabled()) return;
    if (bytes > 0u) {
        double mib = (double)bytes / 1048576.0;
        double mibs = ms > 0.0 ? mib / (ms * 1.0e-3) : 0.0;
        fprintf(stderr, "p36: load_prof %s: %.2f ms (%.2f MiB, %.1f MiB/s)\n",
                phase, ms, mib, mibs);
    } else {
        fprintf(stderr, "p36: load_prof %s: %.2f ms\n", phase, ms);
    }
}

typedef struct {
    const char *label;
    double ms;
    uint64_t bytes;
} p36_load_prof_phase;

static inline void p36_load_prof_summary(const char *total_phase,
                                         const char *unaccounted_phase,
                                         double total_ms,
                                         uint64_t total_bytes,
                                         const p36_load_prof_phase *phases,
                                         size_t n_phases) {
    if (!p36_load_prof_enabled()) return;
    double accounted_ms = 0.0;
    for (size_t i = 0; i < n_phases; i++) {
        accounted_ms += phases[i].ms;
    }
    double delta_ms = total_ms - accounted_ms;
    if (unaccounted_phase && unaccounted_phase[0]) {
        p36_load_prof_log(unaccounted_phase, delta_ms, 0u);
    }
    if (total_bytes > 0u) {
        double mib = (double)total_bytes / 1048576.0;
        double mibs = total_ms > 0.0 ? mib / (total_ms * 1.0e-3) : 0.0;
        fprintf(stderr, "p36: load_prof %s: %.2f ms (%.2f MiB, %.1f MiB/s) [",
                total_phase, total_ms, mib, mibs);
    } else {
        fprintf(stderr, "p36: load_prof %s: %.2f ms [", total_phase, total_ms);
    }
    double denom = total_ms > 0.0 ? total_ms : 1.0;
    for (size_t i = 0; i < n_phases; i++) {
        double pct = 100.0 * phases[i].ms / denom;
        fprintf(stderr, "%s%s=%.1f%%", i ? " " : "", phases[i].label, pct);
    }
    if (unaccounted_phase && unaccounted_phase[0]) {
        double pct = 100.0 * delta_ms / denom;
        fprintf(stderr, "%sother=%.1f%%", n_phases ? " " : "", pct);
    }
    fprintf(stderr, "]\n");
}

#endif
