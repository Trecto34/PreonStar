/* p36_expertprof.h - opt-in per-layer routed-expert histogram counters.
 *
 * Runtime side of feature-gap #23: when (and only when) the user opts in via
 * the P36_EXPERT_PROFILE environment variable or the --expert-profile FILE
 * flag, every routed-MoE forward folds the router's selected expert ids and
 * normalized top-k weights into a process-global per-layer histogram.  The
 * histogram is dumped as documented JSON (see docs/expert-profiling.md) on
 * process exit and on demand through the p36-server GET /expert-profile
 * endpoint, so offline bcq-quant recipe scripts can derive bit-allocation /
 * pruning recipes from a real workload.
 *
 * Off by default: the hot path costs one predictable load+branch per routed
 * MoE forward (p36_expertprof_enabled()) and takes no lock and no atomic
 * when disabled.  When enabled, updates are mutex-protected aggregates and
 * the Vulkan path additionally pays one tensor readback (submit+wait) per
 * routed layer per forward - acceptable for an opt-in profiling build.
 *
 * Pure C99 + pthread, zero GPU/engine link dependencies, so the standalone
 * model-free unit test (tests/test_expertprof.c) links this file directly,
 * exactly like src/p36_power_hint.c / tests/test_power_hint.c.
 */
#ifndef P36_EXPERT_PROF_H
#define P36_EXPERT_PROF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Bump when the JSON schema in docs/expert-profiling.md changes. */
#define P36_EXPERT_PROF_FORMAT_VERSION 1u

/* Sanity caps for counter allocation (shapes today: <= 64 layers, 256 experts). */
#define P36_EXPERT_PROF_MAX_LAYERS  256u
#define P36_EXPERT_PROF_MAX_EXPERTS 1024u

/* Hot-path gate.  One predictable branch per routed-MoE forward when off;
 * no lock, no atomic.  Safe to call from any thread. */
bool p36_expertprof_enabled(void);

/* Opt-in trigger from CLI flags (--expert-profile FILE).  May be called
 * before or after p36_expertprof_model_open(); the path is remembered either
 * way.  NULL or "" disarms the dump file (the env var still applies at the
 * next model open). */
void p36_expertprof_set_dump_path(const char *path);

/* Called once per model open from p36_engine_open() with the model identity
 * and routed-MoE shape.  Picks the effective dump path (explicit flag path
 * first, then P36_EXPERT_PROFILE), allocates the per-layer counters and arms
 * the exit-time dump when opted in.  Re-called on model swap: counters reset
 * and the identity is replaced (one model per process, like g_p36_shape).
 * Dense models (n_expert == 0) never enable. */
void p36_expertprof_model_open(const char *model_name,
                               uint32_t n_layer,
                               uint32_t n_expert,
                               uint32_t n_expert_used);

/* Fold one routed batch into the histogram.  ids and wts both hold
 * n_tok * n_used entries (row-major: token t, slot k at t * n_used + k);
 * wts may be NULL to count hits only.  `layer` may equal n_layer, which
 * denotes the MTP draft head row.  No-op unless enabled; mutex-protected.
 * Callers gate on p36_expertprof_enabled() first so the disabled cost is a
 * single predictable branch. */
void p36_expertprof_record(uint32_t layer,
                           const uint32_t *ids,
                           const float *wts,
                           uint32_t n_tok,
                           uint32_t n_used);

/* Render the JSON dump (format "p36-expert-profile", version
 * P36_EXPERT_PROF_FORMAT_VERSION) into out[0..cap).  Returns the number of
 * bytes the full document needs, excluding the NUL (snprintf semantics), so
 * p36_expertprof_render_json(NULL, 0) sizes a buffer.  Takes the state lock,
 * so the snapshot is consistent even while generation is running. */
size_t p36_expertprof_render_json(char *out, size_t cap);

/* Write the JSON dump to the configured dump path.  Returns 0 on success,
 * non-zero when profiling is disabled, no path is configured, or the write
 * failed.  This is the atexit handler body; it is also safe to call by hand. */
int p36_expertprof_dump_to_path(void);

/* Counter accessors for unit tests and diagnostics.  Return 0 when disabled,
 * out of range, or never recorded. */
uint64_t p36_expertprof_total_routed_tokens(void);
uint64_t p36_expertprof_layer_hits(uint32_t layer, uint32_t expert);
double   p36_expertprof_layer_mass(uint32_t layer, uint32_t expert);

/* Test hook: disarm, free counters and forget the model identity and paths. */
void p36_expertprof_reset(void);

#endif /* P36_EXPERT_PROF_H */
