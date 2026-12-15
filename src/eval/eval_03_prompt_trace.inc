/* p36-eval: chat template, prompt building, think-max warning, trace blocks, token rank.
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
static void plain_set_thinking_color(bool use_color) {
    if (use_color) fputs(ANSI_DIM, stdout);
}

static void plain_reset_color(bool use_color) {
    if (use_color) fputs(ANSI_RESET, stdout);
}

/* Mirrors the engine's template resolution (option, then $P36_CHAT_TEMPLATE,
 * off-words select the built-in renderer) so traces name what was rendered. */
static const char *eval_chat_template_name(const eval_config *cfg) {
    const char *t = cfg->chat_template && cfg->chat_template[0] ?
                    cfg->chat_template : getenv("P36_CHAT_TEMPLATE");
    if (!t || !t[0] || !strcasecmp(t, "off") || !strcasecmp(t, "none") ||
        !strcasecmp(t, "false") || !strcmp(t, "0") || !strcasecmp(t, "default"))
        return "builtin";
    return t;
}

static const char *eval_system_prompt(const eval_config *cfg) {
    if (cfg->system_prompt) return cfg->system_prompt;
    return "You are solving a hard benchmark question. Reason carefully. "
           "The final answer must follow the requested format exactly.";
}

static char *build_question_prompt(const eval_case *tc) {
    byte_buf b = {0};
    int nchoices = eval_case_nchoices(tc);
    eval_answer_kind kind = eval_case_answer_kind(tc);
    buf_appendf(&b, "%s\n", tc->question);
    if (kind == EVAL_ANSWER_CHOICE) {
        buf_append(&b, "\nChoices:\n", strlen("\nChoices:\n"));
        for (int i = 0; i < nchoices; i++) {
            buf_appendf(&b, "%c. %s\n", 'A' + i, tc->choice[i]);
        }
        buf_append(&b,
            "\nSolve the question. At the end, write exactly one final line in this "
            "format and do not write anything after it:\n"
            "Answer: <letter>",
            strlen("\nSolve the question. At the end, write exactly one final line in this "
                   "format and do not write anything after it:\n"
                   "Answer: <letter>"));
    } else if (kind == EVAL_ANSWER_LINE_SET) {
        buf_append(&b,
            "\nAt the end, write exactly one final line in this format and do not "
            "write anything after it:\n"
            "Answer: <line number or comma-separated line numbers>",
            strlen("\nAt the end, write exactly one final line in this format and do not "
                   "write anything after it:\n"
                   "Answer: <line number or comma-separated line numbers>"));
    } else if (kind == EVAL_ANSWER_INTEGER) {
        buf_append(&b,
            "\nSolve the problem. At the end, write exactly one final line in this "
            "format and do not write anything after it:\n"
            "Answer: <integer>",
            strlen("\nSolve the problem. At the end, write exactly one final line in this "
                   "format and do not write anything after it:\n"
                   "Answer: <integer>"));
    } else if (kind == EVAL_ANSWER_RATIONAL) {
        buf_append(&b,
            "\nSolve the problem. Reduce the result. At the end, write exactly one final "
            "line in this format and do not write anything after it:\n"
            "Answer: <integer or reduced fraction>",
            strlen("\nSolve the problem. Reduce the result. At the end, write exactly one final "
                   "line in this format and do not write anything after it:\n"
                   "Answer: <integer or reduced fraction>"));
    } else if (kind == EVAL_ANSWER_ORDERED_SEQUENCE) {
        buf_append(&b,
            "\nSolve the problem. At the end, write exactly one final line containing the "
            "answers in the requested order, separated by commas, and do not write anything "
            "after it:\nAnswer: <ordered answers>",
            strlen("\nSolve the problem. At the end, write exactly one final line containing the "
                   "answers in the requested order, separated by commas, and do not write anything "
                   "after it:\nAnswer: <ordered answers>"));
    } else {
        buf_append(&b,
            "\nSolve the problem. At the end, write exactly one final line in this format "
            "and do not write anything after it:\nAnswer: <exact answer>",
            strlen("\nSolve the problem. At the end, write exactly one final line in this format "
                   "and do not write anything after it:\nAnswer: <exact answer>"));
    }
    if (b.v) return b.v;
    char *empty = malloc(1);
    if (empty) empty[0] = '\0';
    return empty;
}

static int eval_case_generation_budget(const eval_config *cfg,
                                       const eval_case *tc,
                                       bool retry) {
    uint64_t budget = (!cfg->max_tokens_set && tc->max_tokens) ?
                      tc->max_tokens : (uint32_t)cfg->max_tokens;
    if (retry) budget *= 2;
    if (budget > EVAL_MAX_CONTEXT) budget = EVAL_MAX_CONTEXT;
    return (int)budget;
}

static int eval_max_generation_budget(const eval_config *cfg,
                                      const eval_case *cases,
                                      int ncases) {
    int max_budget = 0;
    for (int i = 0; i < ncases; i++) {
        int budget = eval_case_generation_budget(cfg, &cases[i],
                                                 cfg->retry_incomplete);
        if (budget > max_budget) max_budget = budget;
    }
    return max_budget;
}

/* p36_encode_chat_prompt silently falls back to the built-in Qwen format when
 * a loaded template fails to render, which would credit the template with
 * built-in results. Render the same system/user pair here and stop the run
 * instead. Every selected case passes through this before generation. */
static void eval_require_template_render(p36_engine *engine, const eval_config *cfg,
                                         const eval_case *tc, const char *system,
                                         const char *question, p36_think_mode think_mode) {
    const char *tmpl = p36_engine_chat_template(engine);
    if (!tmpl) return;
    p36_jinja_message msgs[2] = {0};
    size_t n = 0;
    if (system && system[0]) {
        msgs[n].role = "system";
        msgs[n++].content = system;
    }
    msgs[n].role = "user";
    msgs[n++].content = question;
    const bool thinking = p36_think_mode_enabled(think_mode);
    p36_jinja_render_params jp = {
        .messages = msgs,
        .message_count = n,
        .add_generation_prompt = true,
        .enable_thinking_set = true,
        .enable_thinking = thinking,
        .reasoning_effort = thinking ? p36_jinja_effort_name(think_mode) : NULL,
    };
    char err[256] = {0};
    char *rendered = p36_jinja_render(tmpl, &jp, err, sizeof(err));
    if (rendered) {
        free(rendered);
        return;
    }
    fprintf(stderr, "p36-eval: chat template %s failed to render %s/%s: %s\n",
            eval_chat_template_name(cfg), tc->source, tc->id,
            err[0] ? err : "render failed");
    exit(2);
}

static int eval_max_prompt_tokens(p36_engine *engine,
                                  const eval_config *cfg,
                                  const eval_case *cases,
                                  int ncases,
                                  int ctx_for_think_mode,
                                  int *max_case_out)
{
    int max_prompt = 0;
    int max_case = -1;
    const p36_think_mode think_mode =
        p36_think_mode_for_context(cfg->think_mode, ctx_for_think_mode);

    for (int i = 0; i < ncases; i++) {
        char *question = build_question_prompt(&cases[i]);
        if (!question) {
            fprintf(stderr, "p36-eval: failed to allocate prompt\n");
            exit(1);
        }
        eval_require_template_render(engine, cfg, &cases[i], eval_system_prompt(cfg),
                                     question, think_mode);
        p36_tokens prompt = {0};
        p36_encode_chat_prompt(engine, eval_system_prompt(cfg), question, think_mode, &prompt);
        if (prompt.len > max_prompt) {
            max_prompt = prompt.len;
            max_case = i;
        }
        p36_tokens_free(&prompt);
        free(question);
    }
    if (max_case_out) *max_case_out = max_case;
    return max_prompt;
}

static int eval_auto_context_size(p36_engine *engine,
                                  eval_config *cfg,
                                  const eval_case *cases,
                                  int ncases,
                                  int max_generation_tokens,
                                  int *max_prompt_out,
                                  int *max_case_out)
{
    int ctx = EVAL_MAX_CONTEXT;
    int max_prompt = 0;
    int max_case = -1;
    const int min_ctx = cfg->think_mode == P36_THINK_MAX ?
                        (int)p36_think_max_min_context() : 1;

    /* Size prompts iteratively so rendering uses the effective thinking mode. */
    for (int iter = 0; iter < 3; iter++) {
        max_prompt = eval_max_prompt_tokens(engine, cfg, cases, ncases, ctx, &max_case);
        long long required = (long long)max_prompt + (long long)max_generation_tokens;
        if (required < min_ctx) required = min_ctx;
        if (required > EVAL_MAX_CONTEXT) {
            fprintf(stderr,
                    "p36-eval: largest prompt (%d tokens, case %d) + generation budget (%d) exceeds the %d token context cap\n",
                    max_prompt, max_case + 1, max_generation_tokens, EVAL_MAX_CONTEXT);
            exit(2);
        }
        if ((int)required == ctx) break;
        ctx = (int)required;
    }

    if (max_prompt_out) *max_prompt_out = max_prompt;
    if (max_case_out) *max_case_out = max_case;
    return ctx;
}

static void eval_warn_think_max_downgraded(const eval_config *cfg) {
    if (cfg->think_mode != P36_THINK_MAX ||
        p36_think_mode_for_context(cfg->think_mode, cfg->ctx_size) == P36_THINK_MAX) {
        return;
    }
    fprintf(stderr,
            "p36-eval: warning: --think-max needs --ctx >= %u; ctx=%d uses normal thinking instead\n",
            p36_think_max_min_context(),
            cfg->ctx_size);
}

static void eval_warn_context_budget(const eval_config *cfg, int max_prompt_tokens,
                                     int max_prompt_case, int max_generation_tokens) {
    if (max_prompt_tokens >= cfg->ctx_size) {
        fprintf(stderr,
                "p36-eval: warning: largest prompt (%d tokens, case=%d) does not fit ctx=%d\n",
                max_prompt_tokens,
                max_prompt_case + 1,
                cfg->ctx_size);
        return;
    }

    const int room = cfg->ctx_size - max_prompt_tokens;
    if (room < max_generation_tokens) {
        fprintf(stderr,
                "p36-eval: warning: largest prompt (%d tokens, case=%d) leaves %d generation tokens in ctx=%d; requested %d\n",
                max_prompt_tokens,
                max_prompt_case + 1,
                room,
                cfg->ctx_size,
                max_generation_tokens);
    }
}

static void trace_write_block(FILE *trace, const char *label, const char *text) {
    if (!trace) return;
    size_t len = text ? strlen(text) : 0;
    /* Counted blocks make regrading robust against model output that happens
     * to contain trace-looking delimiters or embedded CASE headers. */
    fprintf(trace, "%s_BEGIN bytes=%zu\n", label, len);
    if (len) {
        fwrite(text, 1, len, trace);
        if (text[len - 1] != '\n') fputc('\n', trace);
    }
    fprintf(trace, "%s_END\n", label);
}

static const char *think_close_kind_name(eval_think_close_kind kind) {
    switch (kind) {
    case EVAL_THINK_CLOSE_NATURAL: return "natural";
    case EVAL_THINK_CLOSE_SOFT: return "soft_forced";
    case EVAL_THINK_CLOSE_HARD: return "hard_forced";
    case EVAL_THINK_CLOSE_EOS: return "eos_forced";
    case EVAL_THINK_CLOSE_NONE:
    default: return "none";
    }
}

static int token_rank_in_top(p36_session *session, int token, int max_rank) {
    if (token < 0 || max_rank <= 0) return 0;
    p36_token_score *top = malloc((size_t)max_rank * sizeof(*top));
    if (!top) return 0;
    int n = p36_session_top_logprobs(session, top, max_rank);
    int rank = 0;
    for (int i = 0; i < n; i++) {
        if (top[i].id == token) {
            rank = i + 1;
            break;
        }
    }
    free(top);
    return rank;
}

static void trace_write_header(FILE *trace, const eval_config *cfg,
                               const char *model_name,
                               int ncases,
                               int max_prompt_tokens,
                               int max_generation_tokens) {
    if (!trace) return;
    fprintf(trace,
            "# p36-eval trace\n"
            "started_unix: %lld\n"
            "model: %s\n"
            "model_shape: %s\n"
            "backend: %s\n"
            "suite: %s\n"
            "source_filter: %s\n"
            "domain_filter: %s\n"
            "case_id_filter: %s\n"
            "ctx: %d\n"
            "max_tokens: %d\n"
            "max_generation_tokens: %d\n"
            "max_prompt_tokens: %d\n"
            "questions: %d\n"
            "temperature: %.6g\n"
            "top_k: %d\n"
            "top_p: %.6g\n"
            "min_p: %.6g\n"
            "presence_penalty: %.6g\n"
            "frequency_penalty: %.6g\n"
            "repeat_penalty: %.6g\n"
            "chat_template: %s\n"
            "seed: %llu\n"
            "think_mode_requested: %s\n"
            "soft_limit_reply_budget: %d\n"
            "hard_limit_reply_budget: %d\n"
            "soft_limit_think_close_rank: %d\n"
            "\n",
            (long long)time(NULL),
            cfg->model_path,
            model_name ? model_name : "unknown",
            p36_backend_name(cfg->backend),
            eval_suite_name(cfg->suite_mask),
            cfg->source_filter ? cfg->source_filter : "*",
            cfg->domain_filter ? cfg->domain_filter : "*",
            cfg->case_id_filter ? cfg->case_id_filter : "*",
            cfg->ctx_size,
            cfg->max_tokens,
            max_generation_tokens,
            max_prompt_tokens,
            ncases,
            cfg->temperature,
            cfg->top_k,
            cfg->top_p,
            cfg->min_p,
            cfg->presence_penalty,
            cfg->frequency_penalty,
            cfg->repeat_penalty,
            eval_chat_template_name(cfg),
            (unsigned long long)cfg->seed,
            p36_think_mode_name(cfg->think_mode),
            cfg->soft_limit_reply_budget,
            cfg->hard_limit_reply_budget,
            cfg->soft_limit_think_close_rank);
    fflush(trace);
}

static void trace_write_case(FILE *trace,
                             const eval_config *cfg,
                             const eval_case *tc,
                             int idx,
                             int ncases,
                             const char *status,
                             const char *error,
                             const char *system_prompt,
                             const char *question_prompt,
                             const char *model_output,
                             p36_think_mode effective_think_mode,
                             int prompt_tokens,
                             int generated_tokens,
                             int generation_budget,
                             double elapsed_sec,
                             const char *picked,
                             const eval_think_close_info *think_close) {
    if (!trace) return;
    int nchoices = eval_case_nchoices(tc);
    fprintf(trace,
            "===== CASE %d/%d %s/%s =====\n"
            "timestamp_unix: %lld\n"
            "source: %s\n"
            "id: %s\n"
            "domain: %s\n"
            "title: %s\n"
            "status: %s\n"
            "picked: %s\n"
            "expected: %s\n"
            "prompt_tokens: %d\n"
            "generated_tokens: %d\n"
            "generation_budget: %d\n"
            "elapsed_sec: %.3f\n"
            "temperature: %.6g\n"
            "top_k: %d\n"
            "top_p: %.6g\n"
            "min_p: %.6g\n"
            "think_mode_effective: %s\n",
            idx + 1, ncases, tc->source, tc->id,
            (long long)time(NULL),
            tc->source,
            tc->id,
            tc->domain,
            tc->title,
            status,
            picked && *picked ? picked : "?",
            tc->answer,
            prompt_tokens,
            generated_tokens,
            generation_budget,
            elapsed_sec,
            cfg->temperature,
            cfg->top_k,
            cfg->top_p,
            cfg->min_p,
            p36_think_mode_name(effective_think_mode));
    if (think_close && think_close->kind != EVAL_THINK_CLOSE_NONE) {
        fprintf(trace,
                "think_close: %s\n"
                "think_close_token_index: %d\n"
                "think_close_remaining_budget: %d\n"
                "think_close_rank: %d\n",
                think_close_kind_name(think_close->kind),
                think_close->token_index,
                think_close->remaining_budget,
                think_close->rank);
    } else {
        fprintf(trace, "think_close: none\n");
    }
    if (error && *error) fprintf(trace, "error: %s\n", error);

    if (nchoices > 0) {
        fprintf(trace, "choices:\n");
        for (int i = 0; i < nchoices; i++) {
            fprintf(trace, "  %c. %s\n", 'A' + i, tc->choice[i]);
        }
    }
    fprintf(trace, "answer_kind: %s\n",
            eval_answer_kind_name(eval_case_answer_kind(tc)));
    trace_write_block(trace, "SYSTEM_PROMPT", system_prompt);
    trace_write_block(trace, "QUESTION_PROMPT", question_prompt);
    trace_write_block(trace, "MODEL_OUTPUT", model_output);
    fputc('\n', trace);
    fflush(trace);
}
