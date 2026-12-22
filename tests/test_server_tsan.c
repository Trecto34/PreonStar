#define P36_SERVER_TEST
#define P36_SERVER_TEST_NO_MAIN
#include "../src/p36_server.c"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TSAN_THREADS 8
#define TSAN_CORS_ITERS 2000
#define TSAN_TELEM_ITERS 1000
#define TSAN_KV_ITERS 4000
#define TSAN_SYSFS_ITERS 1000

static int g_tsan_failures = 0;

static void tsan_fail(const char *msg) {
    fprintf(stderr, "test_server_tsan: FAIL: %s\n", msg);
    __atomic_fetch_add(&g_tsan_failures, 1, __ATOMIC_RELAXED);
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int arrived;
    int total;
} tsan_gate;

static void tsan_gate_init(tsan_gate *g, int total) {
    pthread_mutex_init(&g->mu, NULL);
    pthread_cond_init(&g->cv, NULL);
    g->arrived = 0;
    g->total = total;
}

static void tsan_gate_destroy(tsan_gate *g) {
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
}

static void tsan_gate_wait(tsan_gate *g) {
    pthread_mutex_lock(&g->mu);
    g->arrived++;
    if (g->arrived >= g->total) {
        pthread_cond_broadcast(&g->cv);
    } else {
        while (g->arrived < g->total) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    pthread_mutex_unlock(&g->mu);
}

static void tsan_run_threads(int nthreads, void *(*fn)(void *), void *args, size_t arg_stride) {
    pthread_t threads[TSAN_THREADS];
    for (int i = 0; i < nthreads; i++) {
        void *arg = (char *)args + (size_t)i * arg_stride;
        if (pthread_create(&threads[i], NULL, fn, arg) != 0) {
            tsan_fail("pthread_create failed");
            for (int j = 0; j < i; j++) pthread_join(threads[j], NULL);
            return;
        }
    }
    for (int i = 0; i < nthreads; i++) {
        pthread_join(threads[i], NULL);
    }
}

/* --- 1. CORS & keep-alive fd table contention --- */

typedef struct {
    int tid;
    tsan_gate *gate;
} cors_worker_arg;

static void *cors_worker(void *p) {
    cors_worker_arg *a = p;
    static const char *const origins[] = {
        "http://localhost:3000",
        "https://example.com:8443",
        "http://untrusted.invalid",
    };
    tsan_gate_wait(a->gate);
    for (int i = 0; i < TSAN_CORS_ITERS; i++) {
        int fd = 10 + ((a->tid * 3 + i) % 24);
        const char *origin = origins[(a->tid + i) % 3];
        cors_set_fd_origin(fd, origin);
        http_set_fd_keepalive(fd, (i & 1) == 0);
        (void)http_fd_keepalive(fd);
        buf h = {0};
        append_cors_headers(&h, fd);
        buf_free(&h);
        if ((i % 3) == 0) cors_clear_fd_origin(fd);
        if ((i % 5) == 0) http_clear_fd_state(fd);
    }
    return NULL;
}

static void test_tsan_cors_and_keepalive_fds(void) {
    bool old_cors = g_enable_cors;
    int old_n = g_n_cors_origins;
    cors_origin_entry saved[P36_MAX_CORS_ORIGINS];
    if (old_n > 0) memcpy(saved, g_cors_origins, (size_t)old_n * sizeof(saved[0]));

    g_enable_cors = true;
    g_n_cors_origins = 0;
    if (!server_add_cors_origin("http://localhost:3000") ||
        !server_add_cors_origin("https://example.com:8443")) {
        tsan_fail("server_add_cors_origin failed");
    }

    tsan_gate gate;
    tsan_gate_init(&gate, TSAN_THREADS);
    cors_worker_arg args[TSAN_THREADS];
    for (int i = 0; i < TSAN_THREADS; i++) {
        args[i].tid = i;
        args[i].gate = &gate;
    }
    tsan_run_threads(TSAN_THREADS, cors_worker, args, sizeof(args[0]));
    tsan_gate_destroy(&gate);

    /* Exercise wildcard branch (g_enable_cors=true, g_n_cors_origins=0) under contention. */
    g_n_cors_origins = 0;
    tsan_gate_init(&gate, TSAN_THREADS);
    tsan_run_threads(TSAN_THREADS, cors_worker, args, sizeof(args[0]));
    tsan_gate_destroy(&gate);

    for (int fd = 10; fd < 34; fd++) http_clear_fd_state(fd);
    g_enable_cors = old_cors;
    g_n_cors_origins = old_n;
    if (old_n > 0) memcpy(g_cors_origins, saved, (size_t)old_n * sizeof(saved[0]));
}

/* --- 2. Telemetry observers, slot lifecycle, snapshot_build, append_metrics --- */

typedef struct {
    int tid;
    server *srv;
    tsan_gate *gate;
} telem_worker_arg;

static void *telem_observer_worker(void *p) {
    telem_worker_arg *a = p;
    server *s = a->srv;
    server_slot *slot = &s->slots[a->tid % s->slot_count];
    tsan_gate_wait(a->gate);

    for (int i = 0; i < TSAN_TELEM_ITERS; i++) {
        telemetry_observe_ttft(s, 0.01 * (double)(1 + (i % 20)));
        telemetry_observe_itl(s, 0.002 * (double)(1 + (i % 15)));
        telemetry_note_decode(s, 1 + (i % s->slot_count));

        request req;
        memset(&req, 0, sizeof(req));
        req.max_tokens = 64;
        req.top_k = 40;
        req.temperature = 0.7f;
        req.top_p = 0.9f;
        req.repeat_penalty = 1.0f;
        req.prefill_s = 0.05;
        req.decode_s = 0.12;
        req.cached_tokens = 4;

        pthread_mutex_lock(&s->mu);
        s->active_requests = (a->tid % s->slot_count) + 1;
        slot->busy = true;
        pthread_mutex_unlock(&s->mu);

        telemetry_begin_request(s, slot, &req, 32, 4);
        if ((i % 4) == 0) {
            telemetry_finish_request(s, slot);
        } else {
            telemetry_record_request(s, slot, &req, 32, 12);
        }

        pthread_mutex_lock(&s->mu);
        slot->busy = false;
        s->active_requests = 0;
        pthread_mutex_unlock(&s->mu);
    }
    return NULL;
}

static void *telem_scraper_worker(void *p) {
    telem_worker_arg *a = p;
    server *s = a->srv;
    tsan_gate_wait(a->gate);

    for (int i = 0; i < TSAN_TELEM_ITERS; i++) {
        telemetry_snapshot snap;
        if (!telemetry_snapshot_build(s, &snap, (i & 1) == 0)) {
            tsan_fail("telemetry_snapshot_build failed");
            continue;
        }
        buf b = {0};
        telemetry_append_metrics(&b, &snap);
        telemetry_append_slots(&b, &snap);
        if (!b.ptr || strstr(b.ptr, "p36:ttft_seconds_count") == NULL) {
            tsan_fail("metrics output missing ttft histogram");
        }
        buf_free(&b);
        telemetry_snapshot_free(&snap);
    }
    return NULL;
}

static void *telem_dispatch_worker(void *p) {
    telem_worker_arg *a = p;
    if ((a->tid & 1) == 0) return telem_observer_worker(p);
    return telem_scraper_worker(p);
}

static void test_tsan_telemetry_concurrent(void) {
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 4;
    s.slots = xmalloc((size_t)s.slot_count * sizeof(*s.slots));
    memset(s.slots, 0, (size_t)s.slot_count * sizeof(*s.slots));
    for (int i = 0; i < s.slot_count; i++) s.slots[i].id = i;
    s.telemetry_enabled = true;
    s.telemetry = telemetry_create(s.slot_count);

    tsan_gate gate;
    tsan_gate_init(&gate, TSAN_THREADS);
    telem_worker_arg args[TSAN_THREADS];
    for (int i = 0; i < TSAN_THREADS; i++) {
        args[i].tid = i;
        args[i].srv = &s;
        args[i].gate = &gate;
    }
    tsan_run_threads(TSAN_THREADS, telem_dispatch_worker, args, sizeof(args[0]));
    tsan_gate_destroy(&gate);

    telemetry_snapshot snap;
    if (!telemetry_snapshot_build(&s, &snap, true)) {
        tsan_fail("final telemetry_snapshot_build failed");
    } else {
        uint64_t expected_obs = (uint64_t)(TSAN_THREADS / 2) * TSAN_TELEM_ITERS;
        if (snap.ttft.count != expected_obs) tsan_fail("ttft.count mismatch");
        if (snap.itl.count != expected_obs) tsan_fail("itl.count mismatch");
        if (snap.n_decode_total != expected_obs) tsan_fail("n_decode_total mismatch");
        telemetry_snapshot_free(&snap);
    }

    telemetry_free(s.telemetry);
    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);
}

/* --- 3. kv_disk_stats_note_* / kv_disk_stats_get --- */

typedef struct {
    int tid;
    tsan_gate *gate;
    uint64_t h0, m0, st0, ev0;
} kv_worker_arg;

static void *kv_worker(void *p) {
    kv_worker_arg *a = p;
    tsan_gate_wait(a->gate);

    if (a->tid < 6) {
        for (int i = 0; i < TSAN_KV_ITERS; i++) {
            kv_disk_stats_note_hit();
            kv_disk_stats_note_miss();
            kv_disk_stats_note_store();
            kv_disk_stats_note_evictions(2);
        }
    } else {
        uint64_t prev_h = a->h0, prev_m = a->m0, prev_st = a->st0, prev_ev = a->ev0;
        for (int i = 0; i < TSAN_KV_ITERS; i++) {
            uint64_t h = 0, m = 0, st = 0, ev = 0;
            kv_disk_stats_get(&h, &m, &st, &ev);
            if (h < prev_h || m < prev_m || st < prev_st || ev < prev_ev) {
                tsan_fail("kv_disk_stats_get went backwards");
                break;
            }
            prev_h = h;
            prev_m = m;
            prev_st = st;
            prev_ev = ev;
        }
    }
    return NULL;
}

static void test_tsan_kv_disk_stats_concurrent(void) {
    uint64_t h0 = 0, m0 = 0, st0 = 0, ev0 = 0;
    kv_disk_stats_get(&h0, &m0, &st0, &ev0);

    tsan_gate gate;
    tsan_gate_init(&gate, TSAN_THREADS);
    kv_worker_arg args[TSAN_THREADS];
    for (int i = 0; i < TSAN_THREADS; i++) {
        args[i].tid = i;
        args[i].gate = &gate;
        args[i].h0 = h0;
        args[i].m0 = m0;
        args[i].st0 = st0;
        args[i].ev0 = ev0;
    }
    tsan_run_threads(TSAN_THREADS, kv_worker, args, sizeof(args[0]));
    tsan_gate_destroy(&gate);

    uint64_t h1 = 0, m1 = 0, st1 = 0, ev1 = 0;
    kv_disk_stats_get(&h1, &m1, &st1, &ev1);
    const uint64_t delta = 6ULL * TSAN_KV_ITERS;
    if (h1 - h0 != delta || m1 - m0 != delta || st1 - st0 != delta || ev1 - ev0 != delta * 2ULL) {
        tsan_fail("kv_disk_stats exact count mismatch");
    }
}

/* --- 4. p36_mem_guard_ok + telemetry_sysfs_get 1 s TTL cache --- */

typedef struct {
    uint64_t calls;
} sysfs_probe_ctx;

static void tsan_mock_sysfs_probe(void *ctx, telemetry_sysfs_info *out) {
    sysfs_probe_ctx *p = ctx;
    uint64_t n = __atomic_add_fetch(&p->calls, 1, __ATOMIC_RELAXED);
    memset(out, 0, sizeof(*out));
    out->has_gpu_clock_mhz = true;
    out->gpu_clock_mhz = 1800.0 + (double)(n % 10);
    out->has_gpu_temp_celsius = true;
    out->gpu_temp_celsius = 52.0;
    out->has_cpu_governor_perf = true;
    out->cpu_governor_performance = 1;
}

typedef struct {
    int tid;
    tsan_gate *gate;
    telemetry_sysfs_cache *cache;
    sysfs_probe_ctx *probe_ctx;
    const p36_mem_info *mem_info;
    double fixed_now;
} sysfs_worker_arg;

static void *sysfs_ttl_barrier_worker(void *p) {
    sysfs_worker_arg *a = p;
    tsan_gate_wait(a->gate);
    telemetry_sysfs_info got;
    telemetry_sysfs_get(a->cache, a->fixed_now, tsan_mock_sysfs_probe, a->probe_ctx, &got);
    if (!got.has_gpu_clock_mhz || !got.has_gpu_temp_celsius || !got.has_cpu_governor_perf) {
        tsan_fail("sysfs cached output incomplete");
    }
    return NULL;
}

static void *sysfs_and_memguard_worker(void *p) {
    sysfs_worker_arg *a = p;
    tsan_gate_wait(a->gate);

    for (int i = 0; i < TSAN_SYSFS_ITERS; i++) {
        if (!p36_mem_guard_ok(a->mem_info, 256ULL << 20)) {
            tsan_fail("p36_mem_guard_ok failed unexpectedly");
            break;
        }
        char err[256];
        if (!p36_mem_guard_check_request("POST", "/v1/chat/completions",
                                         a->mem_info, 256ULL << 20,
                                         err, sizeof(err))) {
            tsan_fail("p36_mem_guard_check_request failed unexpectedly");
            break;
        }
        p36_mem_info proc_info;
        (void)p36_mem_read_proc(&proc_info);

        double now = 2000.0 + 0.25 * (double)(i / 50);
        telemetry_sysfs_info got;
        telemetry_sysfs_get(a->cache, now, tsan_mock_sysfs_probe, a->probe_ctx, &got);
        if (!got.has_gpu_clock_mhz || got.gpu_clock_mhz < 1800.0) {
            tsan_fail("sysfs clock invalid");
            break;
        }
    }
    return NULL;
}

static void test_tsan_memguard_and_sysfs_ttl_cache(void) {
    p36_mem_info mem_info;
    static const char meminfo_text[] =
        "MemTotal:       16384000 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:    4096000 kB\n"
        "SwapTotal:       2097152 kB\n"
        "SwapFree:        1048576 kB\n";
    if (!p36_mem_parse_meminfo(meminfo_text, &mem_info)) {
        tsan_fail("p36_mem_parse_meminfo failed");
        return;
    }

    telemetry_sysfs_cache cache;
    memset(&cache, 0, sizeof(cache));
    pthread_mutex_init(&cache.mu, NULL);
    sysfs_probe_ctx probe_ctx = {0};

    /* Phase 1: concurrent stampede at t=1000.0 (1 refresh), t=1000.5 (0 refreshes), t=1001.0 (1 refresh). */
    const double timestamps[3] = {1000.0, 1000.5, 1001.0};
    const uint64_t expected_refreshes[3] = {1, 1, 2};
    for (int step = 0; step < 3; step++) {
        tsan_gate gate;
        tsan_gate_init(&gate, TSAN_THREADS);
        sysfs_worker_arg args[TSAN_THREADS];
        for (int i = 0; i < TSAN_THREADS; i++) {
            args[i].tid = i;
            args[i].gate = &gate;
            args[i].cache = &cache;
            args[i].probe_ctx = &probe_ctx;
            args[i].mem_info = &mem_info;
            args[i].fixed_now = timestamps[step];
        }
        tsan_run_threads(TSAN_THREADS, sysfs_ttl_barrier_worker, args, sizeof(args[0]));
        tsan_gate_destroy(&gate);
        if (cache.refresh_count != expected_refreshes[step]) {
            tsan_fail("sysfs 1s TTL refresh_count mismatch");
        }
    }

    /* Phase 2: sustained contention across multiple 1s TTL steps + memguard checks. */
    tsan_gate gate;
    tsan_gate_init(&gate, TSAN_THREADS);
    sysfs_worker_arg args[TSAN_THREADS];
    for (int i = 0; i < TSAN_THREADS; i++) {
        args[i].tid = i;
        args[i].gate = &gate;
        args[i].cache = &cache;
        args[i].probe_ctx = &probe_ctx;
        args[i].mem_info = &mem_info;
        args[i].fixed_now = 0.0;
    }
    tsan_run_threads(TSAN_THREADS, sysfs_and_memguard_worker, args, sizeof(args[0]));
    tsan_gate_destroy(&gate);

    if (__atomic_load_n(&probe_ctx.calls, __ATOMIC_RELAXED) != cache.refresh_count) {
        tsan_fail("sysfs probe calls != refresh_count");
    }
    pthread_mutex_destroy(&cache.mu);
}

int main(void) {
    test_tsan_cors_and_keepalive_fds();
    test_tsan_telemetry_concurrent();
    test_tsan_kv_disk_stats_concurrent();
    test_tsan_memguard_and_sysfs_ttl_cache();

    int fails = __atomic_load_n(&g_tsan_failures, __ATOMIC_RELAXED) + test_failures;
    if (fails != 0) {
        fprintf(stderr, "test_server_tsan: %d failure(s)\n", fails);
        return 1;
    }
    puts("test_server_tsan: ok");
    return 0;
}
