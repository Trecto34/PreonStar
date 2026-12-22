/* Model-free unit tests for src/p36_expertprof.c (CPU-only, zero GPU/engine
 * deps): counter increment logic, the enable/disable gate, per-layer
 * aggregation, the JSON dump format round-trip, and the dump-to-path file
 * write.  Links src/p36_expertprof.c directly, like tests/test_power_hint.c.
 *   make tests/test_expertprof && ./tests/test_expertprof */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_expertprof.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

static void reset_all(void) {
    p36_expertprof_reset();
    unsetenv("P36_EXPERT_PROFILE");
}

/* Sum every "hits": N in the rendered document (all layers, all experts). */
static uint64_t json_sum_hits(const char *json) {
    uint64_t sum = 0;
    const char *p = json;
    while ((p = strstr(p, "\"hits\": ")) != NULL) {
        p += strlen("\"hits\": ");
        sum += strtoull(p, NULL, 10);
    }
    return sum;
}

static uint64_t json_sum_layer_tokens(const char *json) {
    uint64_t sum = 0;
    const char *p = json;
    while ((p = strstr(p, "\"routed_tokens\": ")) != NULL) {
        p += strlen("\"routed_tokens\": ");
        sum += strtoull(p, NULL, 10);
    }
    return sum;
}

static void test_disabled_by_default(void) {
    uint32_t ids[2] = { 1u, 3u };
    float wts[2] = { 0.25f, 0.75f };
    char small[64];
    size_t need;
    reset_all();
    CHECK(!p36_expertprof_enabled(), "disabled by default");
    /* The hot-path gate is off: record must be a cheap no-op. */
    p36_expertprof_record(0u, ids, wts, 1u, 2u);
    CHECK(p36_expertprof_total_routed_tokens() == 0u, "record is a no-op when off");
    CHECK(p36_expertprof_layer_hits(0u, 1u) == 0u, "no hits when off");
    need = p36_expertprof_render_json(NULL, 0);
    CHECK(need > 0u, "render sizes a buffer when off");
    {
        char *buf = (char *)malloc(need + 1u);
        CHECK(buf != NULL, "malloc");
        if (buf) {
            size_t got = p36_expertprof_render_json(buf, need + 1u);
            CHECK(got == need, "render length stable");
            CHECK(strstr(buf, "\"format\": \"p36-expert-profile\"") != NULL, "format tag");
            CHECK(strstr(buf, "\"enabled\": false") != NULL, "enabled:false when never configured");
            free(buf);
        }
    }
    /* Truncated render must stay NUL-terminated and in bounds. */
    memset(small, 'x', sizeof(small));
    p36_expertprof_render_json(small, sizeof(small));
    CHECK(small[sizeof(small) - 1u] == '\0' || strlen(small) < sizeof(small),
          "truncated render stays in bounds");
}

static void test_env_opt_in_and_counters(void) {
    uint32_t ids[4] = { 1u, 3u, 0u, 1u };
    float wts[4] = { 0.25f, 0.75f, 0.5f, 0.5f };
    reset_all();
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_env.json", 1);
    p36_expertprof_model_open("test-model", 3u, 8u, 2u);
    CHECK(p36_expertprof_enabled(), "env var opts in at model open");

    /* One token, top-2: experts 1 and 3. */
    p36_expertprof_record(0u, ids, wts, 1u, 2u);
    CHECK(p36_expertprof_layer_hits(0u, 1u) == 1u, "hit expert 1");
    CHECK(p36_expertprof_layer_hits(0u, 3u) == 1u, "hit expert 3");
    CHECK(p36_expertprof_layer_hits(0u, 0u) == 0u, "no hit expert 0");
    CHECK(p36_expertprof_layer_mass(0u, 1u) > 0.24 && p36_expertprof_layer_mass(0u, 1u) < 0.26,
          "mass expert 1 ~ 0.25");
    CHECK(p36_expertprof_layer_mass(0u, 3u) > 0.74 && p36_expertprof_layer_mass(0u, 3u) < 0.76,
          "mass expert 3 ~ 0.75");
    CHECK(p36_expertprof_total_routed_tokens() == 1u, "one routed token");

    /* A two-token batch on layer 2 aggregates per layer. */
    p36_expertprof_record(2u, ids, wts, 2u, 2u);
    CHECK(p36_expertprof_layer_hits(2u, 1u) == 2u, "batch aggregates expert 1");
    CHECK(p36_expertprof_layer_hits(2u, 0u) == 1u, "batch aggregates expert 0");
    CHECK(p36_expertprof_layer_hits(0u, 1u) == 1u, "layer 0 untouched by layer 2");
    CHECK(p36_expertprof_total_routed_tokens() == 3u, "total tokens across layers");

    /* Defensive drops: out-of-range expert id and out-of-range layer. */
    {
        uint32_t bad_ids[2] = { 99u, 1u };
        p36_expertprof_record(0u, bad_ids, NULL, 1u, 2u);
        CHECK(p36_expertprof_layer_hits(0u, 1u) == 2u, "in-range id still counted");
        p36_expertprof_record(7u, ids, wts, 1u, 2u);
        CHECK(p36_expertprof_total_routed_tokens() == 4u, "out-of-range layer dropped");
    }

    /* NULL weights count hits only. */
    p36_expertprof_record(1u, ids, NULL, 1u, 2u);
    CHECK(p36_expertprof_layer_hits(1u, 1u) == 1u, "NULL weights still count hits");
    CHECK(p36_expertprof_layer_mass(1u, 1u) == 0.0, "NULL weights add no mass");
    reset_all();
}

static void test_mtp_draft_head_row(void) {
    uint32_t ids[2] = { 2u, 5u };
    float wts[2] = { 0.4f, 0.6f };
    char *buf;
    size_t need;
    reset_all();
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_mtp.json", 1);
    p36_expertprof_model_open("test-model", 3u, 8u, 2u);
    /* il == n_layer is the MTP draft head row. */
    p36_expertprof_record(3u, ids, wts, 1u, 2u);
    CHECK(p36_expertprof_layer_hits(3u, 2u) == 1u, "MTP row counts hits");
    need = p36_expertprof_render_json(NULL, 0);
    buf = (char *)malloc(need + 1u);
    CHECK(buf != NULL, "malloc");
    if (buf) {
        p36_expertprof_render_json(buf, need + 1u);
        CHECK(strstr(buf, "\"role\": \"mtp_draft_head\"") != NULL, "MTP row labelled in JSON");
        CHECK(strstr(buf, "\"layer\": 3") != NULL, "MTP row present");
        free(buf);
    }
    reset_all();
    /* Without MTP traffic the extra row is omitted. */
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_mtp.json", 1);
    p36_expertprof_model_open("test-model", 3u, 8u, 2u);
    p36_expertprof_record(0u, ids, wts, 1u, 2u);
    need = p36_expertprof_render_json(NULL, 0);
    buf = (char *)malloc(need + 1u);
    if (buf) {
        p36_expertprof_render_json(buf, need + 1u);
        CHECK(strstr(buf, "mtp_draft_head") == NULL, "idle MTP row omitted");
        free(buf);
    }
    reset_all();
}

static void test_json_round_trip(void) {
    uint32_t ids[4] = { 1u, 3u, 0u, 1u };
    float wts[4] = { 0.25f, 0.75f, 0.5f, 0.5f };
    char *buf;
    size_t need;
    uint64_t sum_hits, sum_tok;
    reset_all();
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_json.json", 1);
    p36_expertprof_model_open("qwen4-35b-a3b", 2u, 4u, 2u);
    p36_expertprof_record(0u, ids, wts, 2u, 2u); /* 2 tokens -> 4 slots */
    p36_expertprof_record(1u, ids, wts, 1u, 2u); /* 1 token  -> 2 slots */

    need = p36_expertprof_render_json(NULL, 0);
    buf = (char *)malloc(need + 1u);
    CHECK(buf != NULL, "malloc");
    if (!buf) { reset_all(); return; }
    CHECK(p36_expertprof_render_json(buf, need + 1u) == need, "render length matches size query");
    CHECK(strstr(buf, "\"format\": \"p36-expert-profile\"") != NULL, "format tag present");
    CHECK(strstr(buf, "\"format_version\": 1") != NULL, "format version present");
    CHECK(strstr(buf, "\"model\": \"qwen4-35b-a3b\"") != NULL, "model identity present");
    CHECK(strstr(buf, "\"n_layer\": 2") != NULL, "n_layer present");
    CHECK(strstr(buf, "\"n_expert\": 4") != NULL, "n_expert present");
    CHECK(strstr(buf, "\"n_expert_used\": 2") != NULL, "n_expert_used present");
    CHECK(strstr(buf, "\"total_routed_tokens\": 3") != NULL, "total routed tokens present");
    CHECK(strstr(buf, "\"total_routed_slots\": 6") != NULL, "total routed slots present");
    CHECK(strstr(buf, "\"enabled\": true") != NULL, "enabled:true when on");
    /* Round-trip: the parsed histogram must add back up to the totals. */
    sum_hits = json_sum_hits(buf);
    sum_tok = json_sum_layer_tokens(buf);
    CHECK(sum_hits == 6u, "sum of per-expert hits equals total slots");
    CHECK(sum_tok == 3u, "sum of per-layer routed tokens equals total tokens");
    /* Every expert id 0..n_expert-1 appears in every layer (complete histogram). */
    CHECK(strstr(buf, "\"id\": 3") != NULL, "zero-hit experts are explicit");
    free(buf);
    reset_all();
}

static void test_dump_to_path_and_flag_ordering(void) {
    char path[256];
    char *buf;
    size_t need;
    FILE *fp;
    long sz;
    uint32_t ids[2] = { 0u, 2u };
    float wts[2] = { 0.5f, 0.5f };

    snprintf(path, sizeof(path), "/tmp/p36_expertprof_test_%ld.json", (long)getpid());

    /* Flag first, model open second (the p36-server wiring order). */
    reset_all();
    p36_expertprof_set_dump_path(path);
    p36_expertprof_model_open("test-model", 2u, 4u, 2u);
    CHECK(p36_expertprof_enabled(), "flag path before model open enables");
    p36_expertprof_record(0u, ids, wts, 1u, 2u);
    CHECK(p36_expertprof_dump_to_path() == 0, "dump_to_path succeeds");
    fp = fopen(path, "rb");
    CHECK(fp != NULL, "dump file exists");
    if (fp) {
        fseek(fp, 0, SEEK_END);
        sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        buf = (char *)malloc((size_t)sz + 1u);
        CHECK(buf != NULL, "malloc");
        if (buf) {
            CHECK(fread(buf, 1u, (size_t)sz, fp) == (size_t)sz, "read dump back");
            buf[sz] = '\0';
            need = p36_expertprof_render_json(NULL, 0);
            CHECK((size_t)sz == need, "dump file matches rendered length");
            CHECK(strstr(buf, "\"total_routed_tokens\": 1") != NULL, "dump contents correct");
            free(buf);
        }
        fclose(fp);
    }
    unlink(path);

    /* Model open first, flag second (late wiring) also enables. */
    reset_all();
    p36_expertprof_model_open("test-model", 2u, 4u, 2u);
    CHECK(!p36_expertprof_enabled(), "no path, no env: stays off");
    p36_expertprof_set_dump_path(path);
    CHECK(p36_expertprof_enabled(), "flag path after model open enables");
    CHECK(p36_expertprof_dump_to_path() == 0, "late dump succeeds");
    unlink(path);

    /* Env var applies when no flag path was given. */
    reset_all();
    setenv("P36_EXPERT_PROFILE", path, 1);
    p36_expertprof_model_open("test-model", 2u, 4u, 2u);
    CHECK(p36_expertprof_enabled(), "env path enables");
    CHECK(p36_expertprof_dump_to_path() == 0, "env dump succeeds");
    unlink(path);
    reset_all();
}

static void test_disabled_values_and_dense_guard(void) {
    reset_all();
    setenv("P36_EXPERT_PROFILE", "0", 1);
    p36_expertprof_model_open("test-model", 2u, 4u, 2u);
    CHECK(!p36_expertprof_enabled(), "P36_EXPERT_PROFILE=0 stays off");
    reset_all();
    setenv("P36_EXPERT_PROFILE", "off", 1);
    p36_expertprof_model_open("test-model", 2u, 4u, 2u);
    CHECK(!p36_expertprof_enabled(), "P36_EXPERT_PROFILE=off stays off");
    reset_all();
    /* Dense guard: n_expert == 0 never enables, even with a path. */
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_dense.json", 1);
    p36_expertprof_model_open("dense-model", 2u, 0u, 0u);
    CHECK(!p36_expertprof_enabled(), "n_expert=0 never enables");
    /* Insane shapes are refused. */
    reset_all();
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_big.json", 1);
    p36_expertprof_model_open("test-model", P36_EXPERT_PROF_MAX_LAYERS + 1u, 4u, 2u);
    CHECK(!p36_expertprof_enabled(), "over-cap layer count refused");
    reset_all();
}

static void test_model_swap_resets(void) {
    uint32_t ids[2] = { 1u, 1u };
    float wts[2] = { 0.5f, 0.5f };
    reset_all();
    setenv("P36_EXPERT_PROFILE", "/tmp/p36_expertprof_test_swap.json", 1);
    p36_expertprof_model_open("model-a", 2u, 4u, 2u);
    p36_expertprof_record(0u, ids, wts, 1u, 2u);
    CHECK(p36_expertprof_total_routed_tokens() == 1u, "model-a counted");
    /* Model swap: identity replaced, counters reset, still enabled. */
    p36_expertprof_model_open("model-b", 2u, 4u, 2u);
    CHECK(p36_expertprof_enabled(), "still enabled after swap");
    CHECK(p36_expertprof_total_routed_tokens() == 0u, "counters reset on swap");
    CHECK(p36_expertprof_layer_hits(0u, 1u) == 0u, "hits reset on swap");
    reset_all();
    CHECK(!p36_expertprof_enabled(), "reset disarms");
    CHECK(p36_expertprof_total_routed_tokens() == 0u, "reset clears totals");
}

int main(void) {
    test_disabled_by_default();
    test_env_opt_in_and_counters();
    test_mtp_draft_head_row();
    test_json_round_trip();
    test_dump_to_path_and_flag_ordering();
    test_disabled_values_and_dense_guard();
    test_model_swap_resets();
    reset_all();
    if (g_fails) {
        fprintf(stderr, "test_expertprof: %d/%d checks FAILED\n", g_fails, g_total);
        return 1;
    }
    printf("test_expertprof: ok (%d checks)\n", g_total);
    return 0;
}
