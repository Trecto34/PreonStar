/* the p36-server main() (normal build).
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
#include "p36_load_prof.h"
typedef struct {
    p36_backend backend;
    uint32_t prefill_chunk;
    p36_kv_cache_type cache_type_k;
    p36_kv_cache_type cache_type_v;
} server_plan_ctx_ud;

static p36_mem_kv_type server_mem_kv_type(p36_kv_cache_type t) {
    switch (t) {
    case P36_KV_CACHE_F16: return P36_MEM_KV_F16;
    case P36_KV_CACHE_Q8_0: return P36_MEM_KV_Q8_0;
    case P36_KV_CACHE_Q4_0: return P36_MEM_KV_Q4_0;
    case P36_KV_CACHE_SEALKV4: return P36_MEM_KV_SEALKV4;
    case P36_KV_CACHE_SEALKV2: return P36_MEM_KV_SEALKV2;
    default: return P36_MEM_KV_F16;
    }
}

static p36_mem_ctx_est server_plan_ctx_cb(int ctx_size, void *ud) {
    const server_plan_ctx_ud *u = (const server_plan_ctx_ud *)ud;
    p36_context_memory m = p36_context_memory_estimate_configured(
        u->backend, ctx_size, u->prefill_chunk, u->cache_type_k, u->cache_type_v);
    p36_mem_ctx_est out = {
        .total_bytes = m.total_bytes,
        .raw_bytes = m.raw_bytes,
        .compressed_bytes = m.compressed_bytes,
        .scratch_bytes = m.scratch_bytes,
        .prefill_cap = m.prefill_cap,
    };
    return out;
}

static p36_mem_plan_input server_make_plan_input(const server_config *cfg,
                                                 server_plan_ctx_ud *cud) {
    cud->backend = cfg->engine.backend;
    cud->prefill_chunk = cfg->engine.prefill_chunk;
    cud->cache_type_k = cfg->engine.cache_type_k;
    cud->cache_type_v = cfg->engine.cache_type_v;
    p36_mem_plan_input pin = {
        .model_path = cfg->engine.model_path,
        .vision_path = cfg->engine.vision_path,
        .mtp_path = cfg->engine.mtp_path,
        .backend_name = p36_backend_name(cfg->engine.backend),
        .is_cpu = cfg->engine.backend == P36_BACKEND_CPU,
        .ssd_streaming = cfg->engine.ssd_streaming,
        .ctx_auto = cfg->ctx_auto,
        .cache_type_k = server_mem_kv_type(cfg->engine.cache_type_k),
        .cache_type_v = server_mem_kv_type(cfg->engine.cache_type_v),
        .ctx_size = cfg->ctx_size,
        .prefill_chunk = cfg->engine.prefill_chunk,
        .slot_count = cfg->batched_sessions > 0 ? cfg->batched_sessions : 1,
        .mtp_draft_tokens = cfg->engine.mtp_draft_tokens,
        .guard_bytes = p36_mem_guard_resolve_bytes(cfg->mem_guard_mib),
        .ram_kv_pool_bytes = cfg->ram_kv_pool_mib * 1048576ULL,
        /* Only invoke the engine's estimator on CPU; on Vulkan it opens a device to probe gfx1013. */
        .ctx_fn = (cfg->engine.backend == P36_BACKEND_CPU) ? server_plan_ctx_cb : NULL,
        .ctx_ud = cud,
    };
    return pin;
}

int main(int argc, char **argv) {
    uint64_t lp_main_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
    g_process_start_unix = (int64_t)time(NULL);
    p36_cli_expand_long_equals(&argc, &argv, "p36-server");
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = stop_signal_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    server_config cfg = parse_options(argc, argv);
    g_enable_cors = cfg.enable_cors;
    g_exit_on_device_loss = cfg.exit_on_device_loss ? 1 : 0;
    g_device_lost_exit = 0;
    if (g_model_alias && cfg.n_models_dirs) {
        server_log(P36_LOG_DEFAULT, "p36-server: --alias is ignored with --models-dir (catalog ids are used)");
        g_model_alias = NULL;
    }
    if (cfg.n_models_dirs && cfg.batched_sessions > 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: --models-dir cannot be combined with --batched-session");
        return 2;
    }
    g_mem_guard_cli_mib = cfg.mem_guard_mib;
    if (cfg.plan_only) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        if (!p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr))) {
            server_log(P36_LOG_ERROR, "p36-server: --plan: %s", perr);
            return 1;
        }
        p36_mem_print_plan(stdout, &pin, &plan);
        if (cfg.ctx_auto && (!plan.has_mem || plan.ctx_auto_failed)) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto cannot fit minimum %u tokens under current memory budget",
                       (unsigned)P36_MEM_CTX_AUTO_MIN);
            return 1;
        }
        return 0;
    }
    /* Probe the catalog before any GPU state exists: probes fork. */
    server s;
    memset(&s, 0, sizeof(s));
    if (cfg.n_models_dirs) {
        s.model_initial = server_models_scan(&s, cfg.models_dirs, cfg.n_models_dirs,
                                             cfg.engine.model_path);
        if (s.model_initial < 0) {
            server_log(P36_LOG_DEFAULT, "p36-server: cannot resolve startup model %s",
                       cfg.engine.model_path);
            server_models_free(&s);
            return 1;
        }
        s.model_current = s.model_initial;
        server_models_pair_vision(&s, cfg.vision_dirs, cfg.n_vision_dirs, cfg.vision_for,
                                  cfg.n_vision_for, cfg.engine.vision_path);
        cfg.engine.vision_path = s.models[s.model_initial].vision;
    }
    bool mtp_requested = cfg.engine.mtp_path != NULL || cfg.engine.mtp_draft_tokens > 1;
    if (cfg.engine.qpool_addr) {
        /* The engine open below would ignore a pool it cannot build and serve on S1 alone: refuse first. */
        if (!p36_qpool_available()) {
            server_log(P36_LOG_DEFAULT, "p36-server: --qpool: the pool coordinator is not built into this binary");
            return 2;
        }
        server_qpool_init_globals();
        if (mtp_requested)
            server_log(P36_LOG_DEFAULT, "p36-server: --qpool: --mtp, --mtp-draft and --lookup-k belong on the last stage worker, MTP on this stage is ignored");
    } else if (cfg.batched_sessions > 0) {
        cfg.engine.mtp_path = NULL;
        cfg.engine.mtp_draft_tokens = 1;
    }

    if (cfg.ctx_auto) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        if (!p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr))) {
            server_log(P36_LOG_ERROR, "p36-server: --ctx auto: %s", perr);
            server_models_free(&s);
            return 1;
        }
        if (!plan.has_mem) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto: cannot read /proc/meminfo (MemAvailable); pass an explicit --ctx N");
            server_models_free(&s);
            return 1;
        }
        if (plan.ctx_auto_failed || plan.resolved_ctx < P36_MEM_CTX_AUTO_MIN) {
            const double mib = 1024.0 * 1024.0;
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto: cannot fit minimum %u tokens "
                       "(MemAvailable=%.0f MiB, min_est=%.0f MiB, headroom=%.0f MiB [%.0f MiB guard + %.0f MiB spike cushion]); "
                       "try --ssd-streaming, a smaller quant, --mtp-draft 1, or fewer --batched-session slots",
                       (unsigned)P36_MEM_CTX_AUTO_MIN,
                       (double)plan.mem.mem_available_bytes / mib,
                       (double)plan.total_estimated_bytes / mib,
                       (double)plan.safety_headroom_bytes / mib,
                       (double)plan.guard_bytes / mib,
                       (double)plan.spike_cushion_bytes / mib);
            server_models_free(&s);
            return 1;
        }
        cfg.ctx_size = (int)plan.resolved_ctx;
        server_log(P36_LOG_DEFAULT,
                   "p36-server: resolved --ctx auto -> %d tokens (MemAvailable=%.0f MiB, est=%.0f MiB, headroom=%.0f MiB)",
                   cfg.ctx_size,
                   (double)plan.mem.mem_available_bytes / (1024.0 * 1024.0),
                   (double)plan.total_estimated_bytes / (1024.0 * 1024.0),
                   (double)plan.safety_headroom_bytes / (1024.0 * 1024.0));
    } else if (!cfg.engine.qpool_addr && !cfg.engine.pool_connect) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        char wmsg[320];
        if (p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr)) &&
            p36_mem_explicit_ctx_warning(&pin, &plan, wmsg, sizeof(wmsg))) {
            server_log(P36_LOG_DEFAULT, "p36-server: %s", wmsg);
        }
    }

    p36_engine *engine = NULL;
    cfg.engine.context_size = cfg.ctx_size;
    cfg.engine.session_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        if (p36_engine_open(&engine, &cfg.engine) != 0) return 1;
        if (lp_t0) p36_load_prof_log("server_engine_open", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    if (cfg.engine.qpool_addr && !(p36_pool_decode_supported(engine) && p36_pool_head_remote(engine))) {
        server_log(P36_LOG_DEFAULT, "p36-server: --qpool: the engine did not come up as a pool coordinator (continuous decode and a remote head are required)");
        p36_engine_close(engine);
        return 1;
    }

    const int slot_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    log_context_memory(cfg.engine.backend, cfg.ctx_size,
                       cfg.engine.prefill_chunk, slot_count,
                       cfg.engine.cache_type_k, cfg.engine.cache_type_v);
    {
        const uint64_t g_mib = p36_mem_guard_resolve_mib(cfg.mem_guard_mib);
        if (g_mib > 0) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: runtime memory guard %llu MiB (MemAvailable floor)",
                       (unsigned long long)g_mib);
        } else {
            server_log(P36_LOG_DEFAULT, "p36-server: runtime memory guard disabled");
        }
    }

    s.engine = engine;
    s.engine_opt = cfg.engine;
    s.ctx_size = cfg.ctx_size;
    s.slot_count = slot_count;
    s.batched_mode = cfg.batched_sessions > 0;
    s.mixed_prefill_quantum = cfg.mixed_prefill_quantum;
    s.qpool = cfg.engine.qpool_addr != NULL;
    s.qpool_mtp_default = cfg.engine.qpool_mtp == 2;
    s.qpool_mtp_fill_always = cfg.engine.qpool_mtp_fill == 2;
    if (p36_mtp_load_parse(cfg.qpool_mtp_load ? cfg.qpool_mtp_load : "fixed", &s.qpool_mtp_load, NULL, 0) != 0)
        p36_mtp_load_fixed(&s.qpool_mtp_load);   /* server_qpool_check refused a bad table already */
    if (p36_mtp_load_force_parse(getenv("P36_QPOOL_MTP_LOAD_FORCE"), &s.qpool_mtp_force) < 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: invalid P36_QPOOL_MTP_LOAD_FORCE (POS:K[,POS:K...], positions increasing)");
        exit(2);
    }
    s.qpool_parity = cfg.engine.qpool_parity;
    s.telemetry_enabled = cfg.enable_metrics;
    s.slots_enabled = cfg.enable_slots;
    p36_spec_stats_set_enabled(cfg.enable_metrics);
    s.last_prefill_slot = slot_count - 1;
    s.slots = xmalloc((size_t)slot_count * sizeof(*s.slots));
    memset(s.slots, 0, (size_t)slot_count * sizeof(*s.slots));
    if (s.batched_mode) {
        s.slot_threads = xmalloc((size_t)slot_count * sizeof(*s.slot_threads));
        memset(s.slot_threads, 0, (size_t)slot_count * sizeof(*s.slot_threads));
    }
    s.default_tokens = cfg.default_tokens;
    s.default_presence_penalty = cfg.default_presence_penalty;
    s.default_frequency_penalty = cfg.default_frequency_penalty;
    s.default_presence_penalty_set = cfg.default_presence_penalty_set;
    s.default_frequency_penalty_set = cfg.default_frequency_penalty_set;
    s.default_temperature = cfg.default_temperature;
    s.default_top_k = cfg.default_top_k;
    s.default_top_p = cfg.default_top_p;
    s.default_min_p = cfg.default_min_p;
    s.default_repeat_penalty = cfg.default_repeat_penalty;
    s.default_temperature_set = cfg.default_temperature_set;
    s.default_top_k_set = cfg.default_top_k_set;
    s.default_top_p_set = cfg.default_top_p_set;
    s.default_min_p_set = cfg.default_min_p_set;
    s.default_repeat_penalty_set = cfg.default_repeat_penalty_set;
    s.default_seed = cfg.default_seed;
    memcpy(s.ban_text, cfg.ban_text, sizeof(s.ban_text));
    s.n_ban_text = cfg.n_ban_text;
    server_scan_bans(&s);
    s.disable_exact_tool_replay = cfg.disable_exact_tool_replay;
    s.tool_mem.max_entries = cfg.tool_memory_max_ids;
    if (cfg.kv_disk_dir) {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        if (s.model_count > 0) {
            /* One cache directory per model: checkpoints never cross models. */
            s.kv_root = xstrdup(cfg.kv_disk_dir);
            s.kv_budget_mb = cfg.kv_disk_space_mb;
            s.kv_reject_different_quant = cfg.kv_cache_reject_different_quant;
            s.kv_opt = cfg.kv_cache;
            server_kv_open_for_model(&s, s.model_current);
        } else {
            kv_cache_open(&s.kv, cfg.kv_disk_dir, cfg.kv_disk_space_mb,
                          cfg.kv_cache_reject_different_quant, cfg.kv_cache);
            server_kv_set_identity(&s, cfg.engine.model_path);
        }
        if (lp_t0) p36_load_prof_log("server_kv_open", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    if (cfg.ram_kv_pool_mib > 0) {
        p36_ramkv_pool_init(&s.ramkv, cfg.ram_kv_pool_mib * 1048576ULL);
        server_ramkv_set_identity(&s, cfg.engine.model_path,
                                  cfg.engine.directional_steering_file);
    }
    if (s.disable_exact_tool_replay) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: exact tool replay disabled; tool history uses canonical JSON rendering");
    }
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    pthread_mutex_init(&s.tool_mu, NULL);
    pthread_mutexattr_t recursive_attr;
    pthread_mutexattr_init(&recursive_attr);
    pthread_mutexattr_settype(&recursive_attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&s.kv_mu, &recursive_attr);
    pthread_mutex_init(&s.inference_mu, &recursive_attr);
    pthread_mutexattr_destroy(&recursive_attr);
    pthread_mutex_init(&s.model_mu, NULL);
    pthread_cond_init(&s.model_cv, NULL);
    {
        pthread_rwlockattr_t rwa;
        pthread_rwlockattr_init(&rwa);
#ifdef __GLIBC__
        /* A queued swap must not starve behind a steady stream of readers. */
        pthread_rwlockattr_setkind_np(&rwa, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
        pthread_rwlock_init(&s.swap_lock, &rwa);
        pthread_rwlockattr_destroy(&rwa);
    }
    pthread_mutex_init(&s.trace_mu, NULL);
    {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        for (int i = 0; i < slot_count; i++) {
            server_slot *slot = &s.slots[i];
            slot->srv = &s;
            slot->id = i;
            if (p36_session_create(&slot->session, engine, cfg.ctx_size) != 0) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: failed to create %s session %d/%d",
                           p36_backend_name(cfg.engine.backend), i + 1, slot_count);
                server_close_resources(&s);
                return 1;
            }
        }
        if (lp_t0) p36_load_prof_log("server_session_create", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    s.session = s.slots[0].session;
    s.telemetry = telemetry_create(slot_count);
    telemetry_set_engine_speculative(&s);
    if (s.batched_mode) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: batched mode resident_sessions=%d prefill_quantum=%d mixed_prefill_quantum=%d decode_coalesce_us=%ld",
                   slot_count, server_prefill_quantum_for(&s, false),
                   server_prefill_quantum_for(&s, true), server_decode_coalesce_us());
        if (mtp_requested && !s.qpool) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: MTP is disabled while multi-session batching is active");
        }
    }
    if (s.qpool) {
        server_log(P36_LOG_DEFAULT, "p36-server: qpool workers=%s cuts=%s sessions=%d mtp default=%s fill=%s parity=%s",
                   cfg.engine.qpool_addr, cfg.engine.qpool_cuts ? cfg.engine.qpool_cuts : "default", slot_count,
                   s.qpool_mtp_default ? "on" : "off", s.qpool_mtp_fill_always ? "always" : "request",
                   s.qpool_parity ? "on" : "off");
        char lt[160];
        p36_mtp_load_format(&s.qpool_mtp_load, lt, sizeof(lt));
        server_log(P36_LOG_DEFAULT, "p36-server: qpool mtp-load=%s worker draft=%d batched MTP-fill rows=%s force=%d entries",
                   lt, p36_pool_mtp_draft_tokens(engine), p36_pool_batch_mtp(engine) ? "yes" : "no",
                   s.qpool_mtp_force.n);
    }
    if (cfg.trace_path) {
        s.trace = fopen(cfg.trace_path, "w");
        if (!s.trace) {
            server_log(P36_LOG_DEFAULT, "p36-server: failed to open trace file %s: %s",
                       cfg.trace_path, strerror(errno));
            server_close_resources(&s);
            return 1;
        }
        setvbuf(s.trace, NULL, _IONBF, 0);
        server_log(P36_LOG_DEFAULT, "p36-server: tracing session to %s", cfg.trace_path);
    } else if (g_log_level >= 2) {
        s.trace = stderr;   /* --debug alone: the full trace goes to the console */
    }
    if (g_log_level >= 2)
        server_log(P36_LOG_DEFAULT, "p36-server: debug logging: per-token lines%s",
                   s.trace == stderr ? ", full request trace on stderr" : "");

    pthread_t worker = (pthread_t){0};
    int slot_threads_started = 0;
    bool decode_thread_started = false;
    /* Worker threads run the KV save/open paths, which have 64 KiB stack frames. musl (Alpine) defaults a
     * created thread's stack to 128 KiB, so those frames overflow and land as a segfault right after prefill;
     * glibc's 8 MiB default hides it. Ask for 8 MiB explicitly on every libc. */
    pthread_attr_t thattr;
    pthread_attr_init(&thattr);
    pthread_attr_setstacksize(&thattr, (size_t)8u * 1024u * 1024u);
    if (s.batched_mode) {
        if (pthread_create(&s.decode_thread, &thattr, decode_worker_main, &s) != 0)
            die("failed to start decode coordinator");
        decode_thread_started = true;
        for (int i = 0; i < slot_count; i++) {
            if (pthread_create(&s.slot_threads[i], &thattr, slot_worker_main,
                               &s.slots[i]) != 0)
                die("failed to start session worker");
            slot_threads_started++;
        }
    } else if (pthread_create(&worker, &thattr, worker_main, &s) != 0) {
        die("failed to start worker");
    }

    pthread_attr_destroy(&thattr);
    int lfd = listen_on(cfg.host, cfg.port);
    if (lfd < 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: failed to listen on %s:%d: %s", cfg.host, cfg.port, strerror(errno));
        pthread_mutex_lock(&s.mu);
        s.stopping = true;
        pthread_cond_broadcast(&s.cv);
        pthread_mutex_unlock(&s.mu);
        if (s.batched_mode) {
            for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
            pthread_mutex_lock(&s.model_mu);
            s.model_stopping = true;
            pthread_cond_broadcast(&s.model_cv);
            pthread_mutex_unlock(&s.model_mu);
            if (decode_thread_started) pthread_join(s.decode_thread, NULL);
        } else {
            pthread_join(worker, NULL);
        }
        server_close_resources(&s);
        return 1;
    }
    int stop_pipe[2] = {-1, -1};
    if (pipe(stop_pipe) == 0) {
        for (int pi = 0; pi < 2; pi++) {
            int fl = fcntl(stop_pipe[pi], F_GETFL, 0);
            if (fl >= 0) fcntl(stop_pipe[pi], F_SETFL, fl | O_NONBLOCK);
            fcntl(stop_pipe[pi], F_SETFD, FD_CLOEXEC);
        }
        g_stop_pipe_wr = stop_pipe[1];
    }
    const int max_clients = 64;
    p36_power_hint_init("p36-server");
    server_log(P36_LOG_DEFAULT, "p36-server: listening on http://%s:%d", cfg.host, cfg.port);
    if (lp_main_t0) p36_load_prof_log("server_ready_total", p36_load_prof_elapsed_ms(lp_main_t0), 0);

    while (!g_stop_requested) {
        server_check_device_loss_exit();
        if (g_stop_requested) break;
        pthread_mutex_lock(&s.mu);
        bool srv_busy = s.clients > 0 || s.model_busy || s.decode_pending > 0;
        pthread_mutex_unlock(&s.mu);
        p36_power_hint_busy(srv_busy);
        if (stop_pipe[0] >= 0) {
            struct pollfd pfds[2] = {
                {.fd = lfd, .events = POLLIN},
                {.fd = stop_pipe[0], .events = POLLIN},
            };
            int prc = poll(pfds, 2, 1000);
            if (prc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (prc == 0) continue;
            if (pfds[1].revents & POLLIN) break;
            if (!(pfds[0].revents & POLLIN)) continue;
        }
        int fd = accept(lfd, NULL, NULL);
        if (fd < 0) {
            if (g_stop_requested) break;
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            server_log(P36_LOG_DEFAULT, "p36-server: accept failed: %s", strerror(errno));
            if (errno == EMFILE || errno == ENFILE) usleep(50000);
            continue;
        }
        if (g_stop_requested) {
            close(fd);
            break;
        }

        configure_client_socket(fd);
        pthread_mutex_lock(&s.mu);
        bool full = s.clients >= max_clients;
        if (!full) s.clients++;
        pthread_mutex_unlock(&s.mu);
        if (full) {
            http_error(fd, 503, "server busy: too many concurrent connections");
            close(fd);
            continue;
        }
        client_arg *ca = xmalloc(sizeof(*ca));
        ca->srv = &s;
        ca->fd = fd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_main, ca) != 0) {
            pthread_mutex_lock(&s.mu);
            s.clients--;
            pthread_cond_broadcast(&s.clients_cv);
            pthread_mutex_unlock(&s.mu);
            free(ca);
            close(fd);
            continue;
        }
        pthread_detach(th);
    }
    g_stop_pipe_wr = -1;
    if (stop_pipe[0] >= 0) close(stop_pipe[0]);
    if (stop_pipe[1] >= 0) close(stop_pipe[1]);
    close(lfd);

    server_log(P36_LOG_DEFAULT, "p36-server: shutdown requested, cancelling in-flight requests and stopping workers");
    pthread_mutex_lock(&s.mu);
    s.stopping = true;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    pthread_mutex_lock(&s.model_mu);
    server_cancel_decode_waiters_locked(&s);
    pthread_cond_broadcast(&s.model_cv);
    pthread_mutex_unlock(&s.model_mu);
    if (s.batched_mode) {
        for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
        pthread_mutex_lock(&s.model_mu);
        s.model_stopping = true;
        pthread_cond_broadcast(&s.model_cv);
        pthread_mutex_unlock(&s.model_mu);
        if (decode_thread_started) pthread_join(s.decode_thread, NULL);
    } else {
        pthread_join(worker, NULL);
    }
    pthread_mutex_lock(&s.mu);
    while (s.clients > 0) pthread_cond_wait(&s.clients_cv, &s.mu);
    pthread_mutex_unlock(&s.mu);

    const bool skip_kv_save = g_device_lost_exit != 0 || server_gpu_device_lost();
    if (skip_kv_save) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: skipping shutdown KV disk save after Vulkan device loss");
    }
    for (int i = 0; !skip_kv_save && s.kv.enabled && i < s.slot_count; i++) {
        server_slot *slot = &s.slots[i];
        const p36_tokens *tokens = p36_session_tokens(slot->session);
        if (!tokens || tokens->len < s.kv.opt.min_tokens) continue;
        server_log(P36_LOG_KVCACHE,
                   "p36-server: persisting resident KV cache slot=%d tokens=%d",
                   i, tokens->len);
        server_kv_store_current(&s, slot, "shutdown");
    }
    const int exit_code =
        (g_device_lost_exit || (cfg.exit_on_device_loss && server_gpu_device_lost())) ? 75 : 0;
    server_close_resources(&s);
    p36_power_hint_shutdown();
    return exit_code;
}
