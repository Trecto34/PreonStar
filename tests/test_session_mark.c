/* Model-backed gate: a text session rolled back to a session mark continues bit-identically.
 * Not part of `make check`.
 *
 *   P36_TEST_CTK=sealkv4 P36_TEST_CTV=sealkv2 tests/test_session_mark MODEL [P_TOKENS] [X_TOKENS]
 *
 *   control:  sync P, sync P+Y                                         -> logits, N_STEP greedy steps
 *   rollback: sync P, MARK, sync P+X, MARK, ROLLBACK (to the P mark), sync P+Y -> must match bitwise
 * SealKV: X (default 2000 tokens) is longer than the window ring, so blocks covering positions below the
 * mark are sealed and the mark's window rows are overwritten before the rollback.  P = 1531 puts the
 * mark's window [bound, P) across the ring's wrap (ring 1312 at the default prefill chunk).
 * Unset P36_TEST_CTK/CTV runs the default q8_0/q4_0 cache (the same gate for the old path). */
#include "p36.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_STEP 16

static void build_text(p36_engine *e, int seed, int want, p36_tokens *out) {
    char line[256];
    size_t cap = 1 << 16, len = 0;
    char *text = malloc(cap);
    text[0] = 0;
    for (int i = 0; out->len < want; i++) {
        int n = snprintf(line, sizeof(line), "Note %d (log %d): valve %d read %d bar at gate %s.\n", i, seed,
                         (i * 7 + seed) % 61, (i * 31 + seed * 17) % 997, (i + seed) % 3 ? "north" : "east");
        if (len + (size_t)n + 1 > cap) text = realloc(text, cap *= 2);
        memcpy(text + len, line, (size_t)n + 1);
        len += (size_t)n;
        if (i % 16 == 15) { out->len = 0; p36_tokenize_text(e, text, out); }
    }
    out->len = want;
    free(text);
}

static void cat(p36_tokens *dst, const p36_tokens *a, const p36_tokens *b) {
    for (int i = 0; i < a->len; i++) p36_tokens_push(dst, a->v[i]);
    for (int i = 0; b && i < b->len; i++) p36_tokens_push(dst, b->v[i]);
}

static int sync(p36_session *s, const p36_tokens *p) {
    char err[256] = {0};
    int rc = p36_session_sync(s, p, err, sizeof(err));
    if (rc) printf("sync failed at %d tokens: %s\n", p->len, err);
    return rc;
}

/* Logits now, then N_STEP greedy evals; rows[N_STEP + 1][nv], toks[N_STEP]. */
static int tail(p36_session *s, float *rows, int *toks, int nv) {
    char err[256] = {0};
    for (int k = 0; k <= N_STEP; k++) {
        int n = 0;
        const float *l = p36_session_logits(s, &n);
        if (!l || n != nv) { printf("no logits at step %d\n", k); return 1; }
        memcpy(rows + (size_t)k * nv, l, (size_t)nv * sizeof(float));
        if (k == N_STEP) break;
        toks[k] = p36_session_argmax(s);
        if (p36_session_eval(s, toks[k], err, sizeof(err))) { printf("eval: %s\n", err); return 1; }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL [P_TOKENS] [X_TOKENS]\n", argv[0]); return 2; }
    const int np = argc > 2 ? atoi(argv[2]) : 1531, nx = argc > 3 ? atoi(argv[3]) : 2000, ny = 300;
    const int ctx = 8192;
    setvbuf(stdout, NULL, _IOLBF, 0);
    p36_engine_options opt = {
        .model_path = argv[1],
        .backend = P36_BACKEND_VULKAN,
        .context_size = ctx,
        .session_count = 2,
        .mtp_draft_tokens = getenv("P36_TEST_MTP") ? atoi(getenv("P36_TEST_MTP")) : 0,
        .mtp_margin = 1.0f,
    };
    opt.cache_type_k = p36_default_kv_cache_type_k(P36_BACKEND_VULKAN, false);
    opt.cache_type_v = p36_default_kv_cache_type_v(P36_BACKEND_VULKAN, false);
    if (getenv("P36_TEST_CTK") && !p36_parse_kv_cache_type(getenv("P36_TEST_CTK"), &opt.cache_type_k)) return 2;
    if (getenv("P36_TEST_CTV") && !p36_parse_kv_cache_type(getenv("P36_TEST_CTV"), &opt.cache_type_v)) return 2;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed\n"); return 1; }
    const int nv = p36_engine_vocab_size(e);

    p36_tokens P = {0}, X = {0}, Y = {0}, PX = {0}, PY = {0}, PY2 = {0};
    build_text(e, 1, np, &P);
    build_text(e, 2, nx, &X);
    build_text(e, 3, ny, &Y);
    cat(&PX, &P, &X);
    cat(&PY, &P, &Y);
    cat(&PY2, &P, &Y);
    printf("session mark gate: cache %s/%s |P|=%d |X|=%d |Y|=%d\n", p36_kv_cache_type_name(opt.cache_type_k),
           p36_kv_cache_type_name(opt.cache_type_v), P.len, X.len, Y.len);

    p36_session *a = NULL, *b = NULL;
    if (p36_session_create(&a, e, ctx) || p36_session_create(&b, e, ctx)) { fprintf(stderr, "session create failed\n"); return 1; }
    float *ra = malloc((size_t)(N_STEP + 1) * nv * sizeof(float));
    float *rb = malloc((size_t)(N_STEP + 1) * nv * sizeof(float));
    int ta[N_STEP], tb[N_STEP];
    char err[256] = {0};
    int fail = 0;

    if (sync(a, &P) || sync(a, &PY) || tail(a, ra, ta, nv)) return 1;

    if (sync(b, &P)) return 1;
    int rc = p36_session_mark(b, err, sizeof(err));
    if (rc) { printf("FAIL: mark at %d: %s\n", P.len, err); return 1; }
    if (sync(b, &PX)) return 1;
    rc = p36_session_mark(b, err, sizeof(err));
    if (rc) { printf("FAIL: mark at %d: %s\n", PX.len, err); fail++; }
    rc = p36_session_rollback_to_mark(b, PY.len, err, sizeof(err));
    if (rc != P.len) { printf("FAIL: rollback got %d, want %d: %s\n", rc, P.len, err); return 1; }
    if (sync(b, &PY2) || tail(b, rb, tb, nv)) return 1;

    int equal = 0, first_tok = -1;
    float max_diff = 0.0f;
    for (int k = 0; k <= N_STEP; k++) {
        const float *x = ra + (size_t)k * nv, *y = rb + (size_t)k * nv;
        equal += !memcmp(x, y, (size_t)nv * sizeof(float));
        for (int v = 0; v < nv; v++) { float d = x[v] > y[v] ? x[v] - y[v] : y[v] - x[v]; if (d > max_diff) max_diff = d; }
        if (k < N_STEP && ta[k] != tb[k] && first_tok < 0) first_tok = k;
    }
    printf("rollback vs control: %d of %d logits rows bitwise equal, max_abs_diff=%g, first_token_mismatch=%d\n",
           equal, N_STEP + 1, max_diff, first_tok);
    if (equal != N_STEP + 1 || first_tok >= 0) fail++;

    free(ra); free(rb);
    p36_tokens_free(&P); p36_tokens_free(&X); p36_tokens_free(&Y);
    p36_tokens_free(&PX); p36_tokens_free(&PY); p36_tokens_free(&PY2);
    p36_session_free(a); p36_session_free(b);
    p36_engine_close(e);
    printf(fail ? "session mark gate: FAIL\n" : "session mark gate: PASS\n");
    return fail ? 1 : 0;
}
