/* p36-eval: run clock, string buffers, case selection, argument parsing (parse_options).
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
static void tui_run_clock_tick(eval_ui *ui) {
    if (!ui || !ui->run_clock_active) return;
    double now = run_clock_sec();
    double delta = now - ui->run_last_sec;
    if (delta > 0.0) ui->run_elapsed_sec += delta;
    ui->run_last_sec = now;
}

static void tui_run_clock_start(eval_ui *ui) {
    if (!ui || ui->run_clock_active) return;
    ui->run_last_sec = run_clock_sec();
    ui->run_clock_active = true;
}

static void tui_run_clock_stop(eval_ui *ui) {
    if (!ui || !ui->run_clock_active) return;
    tui_run_clock_tick(ui);
    ui->run_clock_active = false;
}

static double tui_run_clock_visible_sec(const eval_ui *ui) {
    if (!ui) return 0.0;
    double elapsed = ui->run_elapsed_sec;
    if (ui->run_clock_active) {
        double delta = run_clock_sec() - ui->run_last_sec;
        if (delta > 0.0) elapsed += delta;
    }
    return elapsed;
}

static void format_run_elapsed(char *dst, size_t dstlen, double sec) {
    if (sec < 0.0) sec = 0.0;
    unsigned long long minutes = (unsigned long long)(sec / 60.0);
    unsigned long long hours = minutes / 60ull;
    minutes %= 60ull;
    snprintf(dst, dstlen, "%02lluh:%02llum", hours, minutes);
}

typedef struct {
    bool enabled;
    bool raw_mode;
    bool thread_started;
    volatile sig_atomic_t running;
    pthread_t thread;
    pthread_mutex_t mu;
    struct termios orig_termios;
    int move_delta;
    bool enter_pressed;
    bool pause_pressed;
    bool quit_pressed;
} eval_input;

static eval_input global_input = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
};

static void buf_append(byte_buf *b, const char *p, size_t n) {
    if (n == 0) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (cap < b->len + n + 1) cap *= 2;
        char *v = realloc(b->v, cap);
        if (!v) {
            fprintf(stderr, "p36-eval: out of memory\n");
            exit(1);
        }
        b->v = v;
        b->cap = cap;
    }
    memcpy(b->v + b->len, p, n);
    b->len += n;
    b->v[b->len] = '\0';
}

static void buf_appendf(byte_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    int n = vsnprintf(NULL, 0, fmt, copy);
    va_end(copy);
    if (n < 0) {
        va_end(ap);
        return;
    }
    char *tmp = malloc((size_t)n + 1);
    if (!tmp) {
        fprintf(stderr, "p36-eval: out of memory\n");
        exit(1);
    }
    vsnprintf(tmp, (size_t)n + 1, fmt, ap);
    va_end(ap);
    buf_append(b, tmp, (size_t)n);
    free(tmp);
}

static int eval_case_nchoices(const eval_case *tc) {
    int n = 0;
    while (n < EVAL_MAX_CHOICES && tc->choice[n]) n++;
    return n;
}

static bool eval_case_is_multiple_choice(const eval_case *tc) {
    return eval_case_nchoices(tc) > 0;
}

static bool eval_case_is_compsec(const eval_case *tc) {
    return tc->source && !strcmp(tc->source, "COMPSEC");
}

static size_t eval_core_case_count(void) {
    return sizeof(eval_core_cases) / sizeof(eval_core_cases[0]);
}

static eval_answer_kind eval_case_answer_kind(const eval_case *tc) {
    if (tc->answer_kind != EVAL_ANSWER_AUTO) return tc->answer_kind;
    if (eval_case_is_multiple_choice(tc)) return EVAL_ANSWER_CHOICE;
    if (eval_case_is_compsec(tc)) return EVAL_ANSWER_LINE_SET;
    return EVAL_ANSWER_INTEGER;
}

static const char *eval_answer_kind_name(eval_answer_kind kind) {
    switch (kind) {
    case EVAL_ANSWER_CHOICE: return "choice";
    case EVAL_ANSWER_INTEGER: return "integer";
    case EVAL_ANSWER_RATIONAL: return "reduced_rational";
    case EVAL_ANSWER_EXACT_TEXT: return "exact_text";
    case EVAL_ANSWER_ORDERED_SEQUENCE: return "ordered_sequence";
    case EVAL_ANSWER_LINE_SET: return "security_line_set";
    case EVAL_ANSWER_AUTO:
    default: return "auto";
    }
}

static uint32_t parse_suite(const char *s, const char *opt) {
    if (!strcmp(s, "core")) return EVAL_SUITE_CORE;
    if (!strcmp(s, "hard")) return EVAL_SUITE_HARD;
    if (!strcmp(s, "all")) return EVAL_SUITE_CORE | EVAL_SUITE_HARD;
    if (!strcmp(s, "hard-smoke")) return EVAL_SUITE_HARD_SMOKE;
    if (!strcmp(s, "lifeos")) return EVAL_SUITE_LIFEOS;
    if (!strcmp(s, "multilingual")) return EVAL_SUITE_MULTILINGUAL;
    fprintf(stderr,
            "p36-eval: invalid value for %s: %s (expected core, hard, all, hard-smoke, "
            "lifeos, or multilingual)\n",
            opt, s);
    exit(2);
}

static const char *eval_suite_name(uint32_t mask) {
    if (mask == EVAL_SUITE_CORE) return "core";
    if (mask == EVAL_SUITE_HARD) return "hard";
    if (mask == (EVAL_SUITE_CORE | EVAL_SUITE_HARD)) return "all";
    if (mask == EVAL_SUITE_HARD_SMOKE) return "hard-smoke";
    if (mask == EVAL_SUITE_LIFEOS) return "lifeos";
    if (mask == EVAL_SUITE_MULTILINGUAL) return "multilingual";
    return "custom";
}

static bool eval_case_matches_filters(const eval_case *tc,
                                      const eval_config *cfg) {
    if (cfg->source_filter && strcasecmp(tc->source, cfg->source_filter)) return false;
    if (cfg->domain_filter && strcasecmp(tc->domain, cfg->domain_filter)) return false;
    if (cfg->case_id_filter && strcmp(tc->id, cfg->case_id_filter)) return false;
    return true;
}

static eval_case *select_eval_cases(const eval_config *cfg, int *count_out) {
    const size_t core_count = eval_core_case_count();
    const size_t max_count = core_count + eval_hard_case_count;
    eval_case *selected = calloc(max_count ? max_count : 1, sizeof(*selected));
    if (!selected) {
        fprintf(stderr, "p36-eval: out of memory while selecting cases\n");
        return NULL;
    }

    int count = 0;
    if (cfg->suite_mask & EVAL_SUITE_CORE) {
        for (size_t i = 0; i < core_count; i++) {
            if (eval_case_matches_filters(&eval_core_cases[i], cfg))
                selected[count++] = eval_core_cases[i];
        }
    }
    /* Every table case carries its suite bits (smoke cases also carry HARD). */
    for (size_t i = 0; i < eval_hard_case_count; i++) {
        const eval_case *tc = &eval_hard_cases[i];
        if ((tc->suites & cfg->suite_mask) && eval_case_matches_filters(tc, cfg))
            selected[count++] = *tc;
    }

    if (cfg->question_limit > count) {
        fprintf(stderr, "p36-eval: only %d questions match the selected suite and filters\n",
                count);
        free(selected);
        return NULL;
    }
    if (cfg->question_limit > 0 && cfg->question_limit < count)
        count = cfg->question_limit;
    if (count == 0) {
        fprintf(stderr, "p36-eval: no questions match the selected suite and filters\n");
        free(selected);
        return NULL;
    }
    *count_out = count;
    return selected;
}

static void style_append(style_buf *b, unsigned char style, size_t n) {
    if (n == 0) return;
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (cap < b->len + n) cap *= 2;
        unsigned char *v = realloc(b->v, cap);
        if (!v) {
            fprintf(stderr, "p36-eval: out of memory\n");
            exit(1);
        }
        b->v = v;
        b->cap = cap;
    }
    memset(b->v + b->len, style, n);
    b->len += n;
}

static void buf_free(byte_buf *b) {
    free(b->v);
    memset(b, 0, sizeof(*b));
}

static void style_free(style_buf *b) {
    free(b->v);
    memset(b, 0, sizeof(*b));
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static double run_clock_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static int parse_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v <= 0 || v > INT_MAX) {
        fprintf(stderr, "p36-eval: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonnegative_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v < 0 || v > INT_MAX) {
        fprintf(stderr, "p36-eval: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static uint64_t parse_u64_arg(const char *s, const char *opt) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v == 0) {
        fprintf(stderr, "p36-eval: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (uint64_t)v;
}

static float parse_float_arg(const char *s, const char *opt, float min, float max) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (s[0] == '\0' || *end != '\0' || !isfinite(v) || v < min || v > max) {
        fprintf(stderr, "p36-eval: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return v;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc || p36_cli_token_is_option(argv[*i + 1])) {
        fprintf(stderr, "p36-eval: %s requires an argument\n", opt);
        exit(2);
    }
    return argv[++*i];
}

static p36_backend parse_backend(const char *s, const char *opt) {
    if (!strcmp(s, "vulkan")) return P36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return P36_BACKEND_CPU;
    fprintf(stderr, "p36-eval: invalid value for %s: %s\n", opt, s);
    fprintf(stderr, "p36-eval: valid backends are: vulkan, cpu\n");
    exit(2);
}

static p36_backend default_backend(void) {
#ifdef P36_NO_GPU
    return P36_BACKEND_CPU;
#else
    return P36_BACKEND_VULKAN;
#endif
}

static void usage(FILE *fp, const char *topic) {
    p36_help_print(fp, P36_HELP_EVAL, topic);
}

static eval_config parse_options(int argc, char **argv) {
    eval_config c = {
        .model_path = P36_DEFAULT_MODEL_PATH,
        .backend = default_backend(),
        .max_tokens = 16000,
        .suite_mask = EVAL_SUITE_CORE,
        .temperature = P36_DEFAULT_TEMPERATURE,
        .top_k = 0,
        .top_p = P36_DEFAULT_TOP_P,
        .min_p = P36_DEFAULT_MIN_P,
        .repeat_penalty = 1.0f,
        .pause_ms = 350,
        .soft_limit_reply_budget = 1024,
        .hard_limit_reply_budget = 512,
        .soft_limit_think_close_rank = 3,
        .think_mode = P36_THINK_HIGH,
    };

    bool cache_type_k_set = false;
    bool cache_type_v_set = false;
    bool show_help = false;
    const char *help_topic = NULL;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            show_help = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') help_topic = argv[++i];
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp")) {
            c.mtp_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--chat-template")) {
            c.chat_template = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "-sys") || !strcmp(arg, "--system")) {
            c.system_prompt = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            c.ctx_size = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.cache_type_k)) {
                fprintf(stderr, "p36-eval: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.cache_type_v)) {
                fprintf(stderr, "p36-eval: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_v_set = true;
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.max_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.max_tokens_set = true;
        } else if (!strcmp(arg, "--questions")) {
            c.question_limit = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--case-sequence")) {
            c.case_sequence = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--suite")) {
            c.suite_mask = parse_suite(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--source")) {
            c.source_filter = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--domain")) {
            c.domain_filter = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--case-id")) {
            c.case_id_filter = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--list-cases")) {
            c.list_cases = true;
        } else if (!strcmp(arg, "--validate-cases")) {
            c.validate_cases = true;
        } else if (!strcmp(arg, "--retry-incomplete")) {
            c.retry_incomplete = true;
        } else if (!strcmp(arg, "--temp")) {
            c.temperature = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 100.0f);
        } else if (!strcmp(arg, "--top-k")) {
            c.top_k = parse_nonnegative_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--top-p")) {
            c.top_p = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
        } else if (!strcmp(arg, "--min-p")) {
            c.min_p = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
        } else if (!strcmp(arg, "--presence-penalty")) {
            c.presence_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -2.0f, 2.0f);
        } else if (!strcmp(arg, "--frequency-penalty")) {
            c.frequency_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -2.0f, 2.0f);
        } else if (!strcmp(arg, "--repeat-penalty")) {
            c.repeat_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.5f, 2.0f);
        } else if (!strcmp(arg, "--seed")) {
            c.seed = parse_u64_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--trace")) {
            c.trace_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--regrade-trace")) {
            c.regrade_trace_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--soft-limit-reply-budget")) {
            c.soft_limit_reply_budget = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--hard-limit-reply-budget")) {
            c.hard_limit_reply_budget = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--soft-limit-think-close-rank")) {
            c.soft_limit_think_close_rank = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--pause-ms")) {
            c.pause_ms = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.threads = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--backend")) {
            c.backend = parse_backend(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--vulkan")) {
            c.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--cpu")) {
            c.backend = P36_BACKEND_CPU;
        } else if (!strcmp(arg, "--cuda") ||
                   !strcmp(arg, "--rocm") || !strcmp(arg, "--role") ||
                   !strcmp(arg, "--layers") || !strcmp(arg, "--listen") ||
                   !strcmp(arg, "--coordinator")) {
            fprintf(stderr, "p36-eval: %s is not supported in this p36 port\n", arg);
            exit(2);
        } else if (!strcmp(arg, "--quality")) {
            c.quality = true;
        } else if (!strcmp(arg, "--ssd-streaming")) {
            c.ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-cold")) {
            c.ssd_streaming_cold = true;
        } else if (!strcmp(arg, "--ssd-streaming-cache-experts")) {
            uint32_t experts = 0;
            uint64_t bytes = 0;
            if (!p36_parse_streaming_cache_experts_arg(
                    need_arg(&i, argc, argv, arg), &experts, &bytes)) {
                fprintf(stderr,
                        "p36-eval: --ssd-streaming-cache-experts must be a positive count or <number>GB\n");
                exit(2);
            }
            c.ssd_streaming_cache_experts = experts;
            c.ssd_streaming_cache_bytes = bytes;
        } else if (!strcmp(arg, "--ssd-streaming-full-layers")) {
            c.ssd_streaming = true;
            c.ssd_streaming_full_layers =
                (uint32_t)parse_nonnegative_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.ssd_streaming_full_layers_set = true;
        } else if (!strcmp(arg, "--ssd-streaming-preload-experts")) {
            int v = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "p36-eval: --ssd-streaming-preload-experts must be positive\n");
                exit(2);
            }
            c.ssd_streaming_preload_experts = (uint32_t)v;
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!p36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.simulate_used_memory_bytes)) {
                fprintf(stderr,
                        "p36-eval: --simulate-used-memory must be a positive GiB value, e.g. 64GB\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--f32-fast-wide")) {
            p36_set_gpu_fast_path_env("P36_VK_F32_FAST_WIDE", "1");
        } else if (!strcmp(arg, "--attn-span")) {
            p36_set_gpu_fast_path_env("P36_VK_ATTN_SPAN", need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--prefill-chunk")) {
            int v = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "p36-eval: --prefill-chunk must be positive\n");
                exit(2);
            }
            c.prefill_chunk = (uint32_t)v;
        } else if (!strcmp(arg, "--power")) {
            c.power_percent = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.power_percent < 1 || c.power_percent > 100) {
                fprintf(stderr, "p36-eval: --power must be between 1 and 100\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--warm-weights")) {
            c.warm_weights = true;
        } else if (!strcmp(arg, "--think")) {
            c.think_mode = P36_THINK_HIGH;
        } else if (!strcmp(arg, "--think-max")) {
            c.think_mode = P36_THINK_MAX;
        } else if (!strcmp(arg, "--nothink")) {
            c.think_mode = P36_THINK_NONE;
        } else if (!strcmp(arg, "--plain")) {
            c.plain = true;
        } else if (!strcmp(arg, "--self-test-extractors")) {
            c.self_test_extractors = true;
        } else {
            fprintf(stderr, "p36-eval: unknown option: %s\n", arg);
            usage(stderr, NULL);
            exit(2);
        }
    }
    if (show_help) {
        if (help_topic && !p36_help_topic_valid(P36_HELP_EVAL, help_topic)) {
            fprintf(stderr, "p36-eval: unknown help topic: %s\n", help_topic);
            exit(2);
        }
        usage(stdout, help_topic);
        exit(0);
    }
    if (!cache_type_k_set)
        c.cache_type_k = p36_default_kv_cache_type_k(c.backend, c.ssd_streaming);
    if (!cache_type_v_set)
        c.cache_type_v = p36_default_kv_cache_type_v(c.backend, c.ssd_streaming);
    if (c.self_test_extractors || c.regrade_trace_path || c.validate_cases || c.list_cases) return c;

    if (c.max_tokens > EVAL_MAX_CONTEXT) {
        fprintf(stderr,
                "p36-eval: --tokens (%d) exceeds the %d token context cap\n",
                c.max_tokens, EVAL_MAX_CONTEXT);
        exit(2);
    }
    if (c.ctx_size > EVAL_MAX_CONTEXT) {
        fprintf(stderr,
                "p36-eval: --ctx (%d) exceeds the %d token context cap\n",
                c.ctx_size, EVAL_MAX_CONTEXT);
        exit(2);
    }
    if (p36_think_mode_enabled(c.think_mode) &&
        c.hard_limit_reply_budget >= c.max_tokens) {
        fprintf(stderr,
                "p36-eval: --hard-limit-reply-budget (%d) must be smaller than --tokens (%d)\n",
                c.hard_limit_reply_budget, c.max_tokens);
        exit(2);
    }
    if (p36_think_mode_enabled(c.think_mode) &&
        c.soft_limit_reply_budget < c.hard_limit_reply_budget) {
        fprintf(stderr,
                "p36-eval: --soft-limit-reply-budget (%d) must be >= --hard-limit-reply-budget (%d)\n",
                c.soft_limit_reply_budget, c.hard_limit_reply_budget);
        exit(2);
    }
    return c;
}
