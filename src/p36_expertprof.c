/* p36_expertprof.c - opt-in per-layer routed-expert histogram counters.
 *
 * See p36_expertprof.h for the contract and docs/expert-profiling.md for the
 * dump format.  Process-global state (one model per process, like
 * g_p36_shape); updates are mutex-protected and happen only when the user
 * opted in, so the disabled hot path is a single predictable branch.
 */
#include "p36_expertprof.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define P36_EXPERT_PROF_PATH_CAP 4096u
#define P36_EXPERT_PROF_NAME_CAP 128u

typedef struct {
    pthread_mutex_t mu;
    volatile int on;         /* hot-path gate; written under mu, read lock-free */
    int have_identity;       /* under mu: model_open() has run */
    int atexit_registered;   /* under mu */
    char pending_path[P36_EXPERT_PROF_PATH_CAP]; /* last --expert-profile value */
    char path[P36_EXPERT_PROF_PATH_CAP];         /* active dump path ("" = none) */
    char model_name[P36_EXPERT_PROF_NAME_CAP];
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_rows;         /* n_layer + 1: row n_layer is the MTP draft head */
    uint64_t *hits;          /* n_rows * n_expert */
    double *mass;            /* n_rows * n_expert */
    uint64_t *row_tokens;    /* n_rows */
    uint64_t total_tokens;
    uint64_t total_slots;
} p36_expertprof_state;

static p36_expertprof_state g_prof = { PTHREAD_MUTEX_INITIALIZER, 0, 0, 0,
    {0}, {0}, {0}, 0u, 0u, 0u, 0u, NULL, NULL, NULL, 0u, 0u };

static void p36_expertprof_free_counters_locked(void) {
    free(g_prof.hits);
    free(g_prof.mass);
    free(g_prof.row_tokens);
    g_prof.hits = NULL;
    g_prof.mass = NULL;
    g_prof.row_tokens = NULL;
    g_prof.total_tokens = 0;
    g_prof.total_slots = 0;
}

static bool p36_expertprof_env_disabled(const char *v) {
    return !v || !v[0] || !strcmp(v, "0") || !strcasecmp(v, "off") ||
           !strcasecmp(v, "false") || !strcasecmp(v, "no");
}

static void p36_expertprof_atexit(void) {
    (void)p36_expertprof_dump_to_path();
}

/* Re-derive the enabled state from the stored identity, the explicit flag
 * path and P36_EXPERT_PROFILE.  Caller holds g_prof.mu and have_identity. */
static void p36_expertprof_reconfigure_locked(void) {
    const char *p;
    size_t rows, experts;

    p36_expertprof_free_counters_locked();
    g_prof.on = 0;
    g_prof.path[0] = '\0';

    p = g_prof.pending_path[0] ? g_prof.pending_path : getenv("P36_EXPERT_PROFILE");
    if (p36_expertprof_env_disabled(p)) return;
    if (g_prof.n_layer == 0u || g_prof.n_layer > P36_EXPERT_PROF_MAX_LAYERS ||
        g_prof.n_expert == 0u || g_prof.n_expert > P36_EXPERT_PROF_MAX_EXPERTS ||
        g_prof.n_expert_used == 0u) {
        return;
    }
    rows = (size_t)g_prof.n_layer + 1u; /* +1: MTP draft head row */
    experts = (size_t)g_prof.n_expert;
    g_prof.hits = (uint64_t *)calloc(rows * experts, sizeof(uint64_t));
    g_prof.mass = (double *)calloc(rows * experts, sizeof(double));
    g_prof.row_tokens = (uint64_t *)calloc(rows, sizeof(uint64_t));
    if (!g_prof.hits || !g_prof.mass || !g_prof.row_tokens) {
        p36_expertprof_free_counters_locked();
        return;
    }
    g_prof.n_rows = (uint32_t)rows;
    snprintf(g_prof.path, sizeof(g_prof.path), "%s", p);
    g_prof.on = 1;
    if (!g_prof.atexit_registered) {
        if (atexit(p36_expertprof_atexit) == 0) g_prof.atexit_registered = 1;
    }
}

bool p36_expertprof_enabled(void) {
    return g_prof.on != 0;
}

void p36_expertprof_set_dump_path(const char *path) {
    pthread_mutex_lock(&g_prof.mu);
    if (path && path[0]) {
        snprintf(g_prof.pending_path, sizeof(g_prof.pending_path), "%s", path);
    } else {
        g_prof.pending_path[0] = '\0';
    }
    if (g_prof.have_identity) p36_expertprof_reconfigure_locked();
    pthread_mutex_unlock(&g_prof.mu);
}

void p36_expertprof_model_open(const char *model_name,
                               uint32_t n_layer,
                               uint32_t n_expert,
                               uint32_t n_expert_used) {
    char name[P36_EXPERT_PROF_NAME_CAP];
    char path[P36_EXPERT_PROF_PATH_CAP];
    int on;
    pthread_mutex_lock(&g_prof.mu);
    g_prof.have_identity = 1;
    if (model_name && model_name[0]) {
        snprintf(g_prof.model_name, sizeof(g_prof.model_name), "%s", model_name);
    } else {
        g_prof.model_name[0] = '\0';
    }
    g_prof.n_layer = n_layer;
    g_prof.n_expert = n_expert;
    g_prof.n_expert_used = n_expert_used;
    g_prof.n_rows = 0u;
    p36_expertprof_reconfigure_locked();
    snprintf(name, sizeof(name), "%s", g_prof.model_name);
    snprintf(path, sizeof(path), "%s", g_prof.path);
    on = g_prof.on;
    pthread_mutex_unlock(&g_prof.mu);
    if (on) {
        fprintf(stderr,
                "p36: expert profiling on: model=%s layers=%u experts=%u top-%u dump=%s\n",
                name, n_layer, n_expert, n_expert_used, path);
    }
}

void p36_expertprof_record(uint32_t layer,
                           const uint32_t *ids,
                           const float *wts,
                           uint32_t n_tok,
                           uint32_t n_used) {
    uint64_t *h;
    double *m;
    if (!g_prof.on) return; /* matches the callers' gate; still no lock when off */
    if (!ids || n_tok == 0u || n_used == 0u) return;
    pthread_mutex_lock(&g_prof.mu);
    if (!g_prof.on || !g_prof.hits || layer >= g_prof.n_rows || n_used > g_prof.n_expert) {
        pthread_mutex_unlock(&g_prof.mu);
        return;
    }
    h = g_prof.hits + (size_t)layer * g_prof.n_expert;
    m = g_prof.mass + (size_t)layer * g_prof.n_expert;
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint32_t *row_ids = ids + (size_t)t * n_used;
        const float *row_wts = wts ? wts + (size_t)t * n_used : NULL;
        for (uint32_t k = 0; k < n_used; k++) {
            uint32_t id = row_ids[k];
            if (id >= g_prof.n_expert) continue; /* defensive: router ids are in range */
            h[id] += 1u;
            if (row_wts) m[id] += (double)row_wts[k];
        }
        g_prof.row_tokens[layer] += 1u;
        g_prof.total_tokens += 1u;
        g_prof.total_slots += n_used;
    }
    pthread_mutex_unlock(&g_prof.mu);
}

uint64_t p36_expertprof_total_routed_tokens(void) {
    uint64_t v;
    pthread_mutex_lock(&g_prof.mu);
    v = g_prof.total_tokens;
    pthread_mutex_unlock(&g_prof.mu);
    return v;
}

uint64_t p36_expertprof_layer_hits(uint32_t layer, uint32_t expert) {
    uint64_t v = 0;
    pthread_mutex_lock(&g_prof.mu);
    if (g_prof.hits && layer < g_prof.n_rows && expert < g_prof.n_expert) {
        v = g_prof.hits[(size_t)layer * g_prof.n_expert + expert];
    }
    pthread_mutex_unlock(&g_prof.mu);
    return v;
}

double p36_expertprof_layer_mass(uint32_t layer, uint32_t expert) {
    double v = 0.0;
    pthread_mutex_lock(&g_prof.mu);
    if (g_prof.mass && layer < g_prof.n_rows && expert < g_prof.n_expert) {
        v = g_prof.mass[(size_t)layer * g_prof.n_expert + expert];
    }
    pthread_mutex_unlock(&g_prof.mu);
    return v;
}

/* --- JSON rendering ------------------------------------------------------- */

typedef struct {
    char *p;
    size_t len;
    size_t cap;
    int failed;
} p36_xbuf;

static void p36_xb_grow(p36_xbuf *b, size_t extra) {
    size_t need = b->len + extra + 1u;
    char *np;
    size_t ncap;
    if (b->failed) return;
    if (need <= b->cap) return;
    ncap = b->cap ? b->cap : 4096u;
    while (ncap < need) ncap *= 2u;
    np = (char *)realloc(b->p, ncap);
    if (!np) {
        b->failed = 1;
        return;
    }
    b->p = np;
    b->cap = ncap;
}

static void p36_xb_putn(p36_xbuf *b, const char *s, size_t n) {
    if (b->failed) return;
    p36_xb_grow(b, n);
    if (b->failed) return;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void p36_xb_puts(p36_xbuf *b, const char *s) {
    p36_xb_putn(b, s, strlen(s));
}

static void p36_xb_printf(p36_xbuf *b, const char *fmt, ...) {
    va_list ap;
    va_list aq;
    int n;
    if (b->failed) return;
    va_start(ap, fmt);
    va_copy(aq, ap);
    n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (n < 0) {
        b->failed = 1;
        va_end(ap);
        return;
    }
    p36_xb_grow(b, (size_t)n);
    if (!b->failed) {
        vsnprintf(b->p + b->len, b->cap - b->len, fmt, ap);
        b->len += (size_t)n;
    }
    va_end(ap);
}

static void p36_xb_json_string(p36_xbuf *b, const char *s) {
    p36_xb_puts(b, "\"");
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        char esc[8];
        switch (*c) {
        case '"': p36_xb_puts(b, "\\\""); break;
        case '\\': p36_xb_puts(b, "\\\\"); break;
        case '\b': p36_xb_puts(b, "\\b"); break;
        case '\f': p36_xb_puts(b, "\\f"); break;
        case '\n': p36_xb_puts(b, "\\n"); break;
        case '\r': p36_xb_puts(b, "\\r"); break;
        case '\t': p36_xb_puts(b, "\\t"); break;
        default:
            if (*c < 0x20u) {
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*c);
                p36_xb_puts(b, esc);
            } else {
                p36_xb_putn(b, (const char *)c, 1u);
            }
        }
    }
    p36_xb_puts(b, "\"");
}

/* Build the document.  Caller holds g_prof.mu. */
static void p36_expertprof_render_locked(p36_xbuf *b) {
    /* Identity without counters (opted out, or allocation failed): emit the
     * shape with zero histograms rather than dereferencing NULL. */
    const bool have_counters = g_prof.hits != NULL;
    const uint32_t n_rows = have_counters ? g_prof.n_rows : g_prof.n_layer + 1u;
    if (!g_prof.have_identity) {
        p36_xb_printf(b,
                      "{\n  \"format\": \"p36-expert-profile\",\n"
                      "  \"format_version\": %u,\n  \"enabled\": false\n}\n",
                      P36_EXPERT_PROF_FORMAT_VERSION);
        return;
    }
    p36_xb_puts(b, "{\n  \"format\": \"p36-expert-profile\",\n");
    p36_xb_printf(b, "  \"format_version\": %u,\n", P36_EXPERT_PROF_FORMAT_VERSION);
    p36_xb_puts(b, "  \"enabled\": ");
    p36_xb_puts(b, g_prof.on ? "true" : "false");
    p36_xb_puts(b, ",\n  \"model\": ");
    p36_xb_json_string(b, g_prof.model_name);
    p36_xb_printf(b,
                  ",\n  \"n_layer\": %u,\n  \"n_expert\": %u,\n"
                  "  \"n_expert_used\": %u,\n"
                  "  \"total_routed_tokens\": %llu,\n"
                  "  \"total_routed_slots\": %llu,\n"
                  "  \"layers\": [",
                  g_prof.n_layer, g_prof.n_expert, g_prof.n_expert_used,
                  (unsigned long long)g_prof.total_tokens,
                  (unsigned long long)g_prof.total_slots);
    for (uint32_t il = 0; il < n_rows; il++) {
        bool mtp_row = (il == g_prof.n_layer);
        uint64_t row_tok = have_counters ? g_prof.row_tokens[il] : 0u;
        if (mtp_row && row_tok == 0u) continue; /* no MTP head used */
        p36_xb_printf(b, "%s\n    {\"layer\": %u", il == 0u ? "" : ",", il);
        if (mtp_row) p36_xb_puts(b, ", \"role\": \"mtp_draft_head\"");
        p36_xb_printf(b, ", \"routed_tokens\": %llu, \"experts\": [",
                      (unsigned long long)row_tok);
        for (uint32_t e = 0; e < g_prof.n_expert; e++) {
            size_t idx = (size_t)il * g_prof.n_expert + e;
            uint64_t hits = have_counters ? g_prof.hits[idx] : 0u;
            double mass = have_counters ? g_prof.mass[idx] : 0.0;
            p36_xb_printf(b, "%s\n      {\"id\": %u, \"hits\": %llu, \"mass\": %.9g}",
                          e == 0u ? "" : ",",
                          e,
                          (unsigned long long)hits,
                          mass);
        }
        p36_xb_puts(b, "\n    ]}");
    }
    p36_xb_puts(b, "\n  ]\n}\n");
}

size_t p36_expertprof_render_json(char *out, size_t cap) {
    p36_xbuf b = { NULL, 0u, 0u, 0 };
    size_t total;
    pthread_mutex_lock(&g_prof.mu);
    p36_expertprof_render_locked(&b);
    pthread_mutex_unlock(&g_prof.mu);
    if (b.failed) {
        free(b.p);
        if (out && cap) out[0] = '\0';
        return 0;
    }
    total = b.len;
    if (out && cap) {
        size_t n = total < cap - 1u ? total : cap - 1u;
        if (b.p) memcpy(out, b.p, n);
        out[n] = '\0';
    }
    free(b.p);
    return total;
}

int p36_expertprof_dump_to_path(void) {
    p36_xbuf b = { NULL, 0u, 0u, 0 };
    char path[P36_EXPERT_PROF_PATH_CAP];
    FILE *fp;
    int rc = 1;
    pthread_mutex_lock(&g_prof.mu);
    if (!g_prof.on || !g_prof.path[0]) {
        pthread_mutex_unlock(&g_prof.mu);
        return 1;
    }
    snprintf(path, sizeof(path), "%s", g_prof.path);
    p36_expertprof_render_locked(&b);
    pthread_mutex_unlock(&g_prof.mu);
    if (b.failed) {
        free(b.p);
        return 1;
    }
    fp = fopen(path, "wb");
    if (fp) {
        if (b.len == 0u || fwrite(b.p, 1u, b.len, fp) == b.len) rc = 0;
        if (fclose(fp) != 0) rc = 1;
    }
    if (rc == 0) {
        fprintf(stderr, "p36: expert profile: wrote %s (%llu routed tokens)\n",
                path, (unsigned long long)p36_expertprof_total_routed_tokens());
    } else {
        fprintf(stderr, "p36: expert profile: FAILED to write %s\n", path);
    }
    free(b.p);
    return rc;
}

void p36_expertprof_reset(void) {
    pthread_mutex_lock(&g_prof.mu);
    p36_expertprof_free_counters_locked();
    g_prof.on = 0;
    g_prof.have_identity = 0;
    g_prof.pending_path[0] = '\0';
    g_prof.path[0] = '\0';
    g_prof.model_name[0] = '\0';
    g_prof.n_layer = 0u;
    g_prof.n_expert = 0u;
    g_prof.n_expert_used = 0u;
    g_prof.n_rows = 0u;
    pthread_mutex_unlock(&g_prof.mu);
}
