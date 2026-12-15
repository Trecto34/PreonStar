/* p36-eval: self tests, pause/quit handling, the per-case run loop.
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
/* An errored case never reaches a terminal status; without this the final
 * report shows it as PREFILL/RUNNING. */
static void eval_mark_run_error(eval_ui *ui, int idx) {
    if (eval_status_running(ui->status[idx])) ui->status[idx] = EVAL_STOPPED;
}

/* The --hard-limit-reply-budget check in parse_args only sees the global
 * --tokens; cases without an explicit --tokens run on their own smaller
 * tc->max_tokens, so re-check against the real per-case budget. */
static int eval_hard_limit_conflict(const eval_config *cfg, const eval_case *cases,
                                    int ncases) {
    if (!p36_think_mode_enabled(cfg->think_mode)) return -1;
    for (int i = 0; i < ncases; i++) {
        if (eval_case_generation_budget(cfg, &cases[i], false) <=
            cfg->hard_limit_reply_budget)
            return i;
    }
    return -1;
}

static int run_state_self_tests(void) {
    int failed = 0;
    eval_status st[1] = {EVAL_THINKING};
    eval_ui ui = {.status = st, .ncases = 1};
    eval_mark_run_error(&ui, 0);
    if (st[0] != EVAL_STOPPED) {
        fprintf(stderr, "p36-eval: state self-test failed: errored case left running\n");
        failed++;
    }
    st[0] = EVAL_PASSED;
    eval_mark_run_error(&ui, 0);
    if (st[0] != EVAL_PASSED) {
        fprintf(stderr, "p36-eval: state self-test failed: terminal status overwritten\n");
        failed++;
    }

    const eval_case small = {.source = "x", .max_tokens = 4096};
    eval_config cfg = {.max_tokens = 16000, .hard_limit_reply_budget = 5000,
                       .think_mode = P36_THINK_MAX};
    if (eval_hard_limit_conflict(&cfg, &small, 1) != 0) {
        fprintf(stderr, "p36-eval: state self-test failed: per-case budget ignored by hard limit check\n");
        failed++;
    }
    cfg.max_tokens_set = true;
    if (eval_hard_limit_conflict(&cfg, &small, 1) != -1) {
        fprintf(stderr, "p36-eval: state self-test failed: explicit --tokens must win\n");
        failed++;
    }
    return failed;
}

static int run_extractor_self_tests(void) {
    int failed = 0;
    failed += run_state_self_tests();

    failed += trace_copy_self_test_case();
    failed += regrade_status_self_test_case();

    const eval_case mc = {
        .source = "SuperGPQA",
        .choice[0] = "A",
        .choice[1] = "B",
        .choice[2] = "C",
        .choice[3] = "D",
        .choice[4] = "E",
        .choice[5] = "F",
        .choice[6] = "G",
        .choice[7] = "H",
        .choice[8] = "I",
        .choice[9] = "J",
        .answer = "F",
    };
    failed += extractor_self_test_case(
        "multiple-choice prefers final answer marker",
        &mc,
        "</think>So answer is 0.716 H+/O2. That corresponds to option F.\n"
        "Thus final answer: F.</think>The visible explanation repeats the calculation.\n"
        "Answer: F",
        "F");
    failed += extractor_self_test_case(
        "multiple-choice prefers Answer-colon over later prose",
        &mc,
        "</think>Answer: F\nThis answer is final; option H is a tempting distractor.",
        "F");
    failed += extractor_self_test_case(
        "multiple-choice preserves loose-answer fallback",
        &mc,
        "</think>The answer is F. This answer is final; option H is tempting.",
        "F");
    failed += extractor_strict_self_test_case(
        "multiple-choice strict final line",
        &mc, "</think>Option H is tempting.\nAnswer: F", true, "F");

    const eval_case integer = {
        .source = "AIME2025",
        .answer = "82",
    };
    failed += extractor_self_test_case(
        "integer prefers final answer marker",
        &integer,
        "</think>I first thought the answer was 80.\nFinal answer: 082",
        "82");
    failed += extractor_self_test_case(
        "integer preserves loose-answer fallback",
        &integer,
        "</think>The answer is 082. This answer comes from AIME 2025.",
        "82");

    failed += extractor_strict_self_test_case(
        "strict grading accepts a final answer line",
        &integer,
        "</think>The result is 82.\n**Answer:** 082\n",
        true, "82");
    failed += extractor_strict_self_test_case(
        "strict grading rejects incidental answer prose",
        &integer,
        "</think>The answer is 82, but the generation was truncated.",
        false, NULL);
    failed += extractor_strict_self_test_case(
        "strict grading rejects text after the answer line",
        &integer,
        "</think>Answer: 82\nA later unfinished sentence",
        false, NULL);

    const eval_case rational = {
        .answer = "25/2",
        .alias[0] = "12.5",
        .answer_kind = EVAL_ANSWER_RATIONAL,
    };
    failed += extractor_strict_self_test_case(
        "rational accepts LaTeX fraction",
        &rational, "Reasoning.\nAnswer: \\frac{25}{2}", true, "25/2");
    failed += extractor_strict_self_test_case(
        "rational accepts declared decimal alias",
        &rational, "Reasoning.\nAnswer: 12.5", true, "12.5");

    const eval_case exact = {
        .answer = "2n-2",
        .alias[0] = "2(n-1)",
        .answer_kind = EVAL_ANSWER_EXACT_TEXT,
    };
    failed += extractor_strict_self_test_case(
        "exact text accepts a declared algebraic alias",
        &exact, "Reasoning.\nAnswer: $2 (n - 1)$", true, "2(n-1)");

    const eval_case ordered = {
        .answer = "(1,8,19),(2,7,13),(4,5,7)",
        .alias[0] = "(4,5,7),(2,7,13),(1,8,19)",
        .answer_kind = EVAL_ANSWER_ORDERED_SEQUENCE,
    };
    failed += extractor_strict_self_test_case(
        "ordered sequence ignores presentation brackets",
        &ordered,
        "Reasoning.\nAnswer: [(1, 8, 19), (2, 7, 13), (4, 5, 7)]",
        true, "1,8,19,2,7,13,4,5,7");
    failed += extractor_strict_self_test_case(
        "ordered sequence accepts a declared ordering alias",
        &ordered,
        "Reasoning.\nAnswer: (4,5,7), (2,7,13), (1,8,19)",
        true, "4,5,7,2,7,13,1,8,19");

    const eval_case compsec = {
        .source = "COMPSEC",
        .answer = "9-10",
    };
    failed += extractor_self_test_case(
        "COMPSEC prefers final answer marker",
        &compsec,
        "</think>I think the answer should be line 10, because CWE-122 may apply.\n"
        "**Answer:** 10</think>The primary write is at line 10.\n"
        "Answer: 10",
        "10");
    failed += extractor_strict_self_test_case(
        "security line set strict final line",
        &compsec, "</think>The fault is nearby.\nAnswer: lines 9 and 10",
        true, "9,10");

    /* --- Regression cases for answer-extractor false negatives. These guard
     *     against the grader under-reporting model accuracy on well-formed
     *     final-answer lines. --- */

    /* Multiple choice: a standalone in-range capital that merely begins an
     * English word ("I think", "A careful") or a contraction ("I'll") must
     * not shadow the choice the model actually states later on the line.
     * Only reachable when the stray letter is itself a valid option, i.e.
     * 10-choice (A-J) cases, of which the embedded set has 24. */
    const eval_case mc_c = {
        .source = "SuperGPQA",
        .choice = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"},
        .answer = "C",
    };
    failed += extractor_self_test_case(
        "MC: leading pronoun 'I' does not shadow the chosen letter",
        &mc_c, "</think>Answer: I think it is C", "C");
    failed += extractor_self_test_case(
        "MC: contraction I'll does not shadow the chosen letter",
        &mc_c, "</think>Answer: I'll go with C.", "C");
    failed += extractor_self_test_case(
        "MC: leading article 'A' does not shadow the chosen letter",
        &mc_c, "</think>Answer: A careful reading shows C.", "C");

    const eval_case mc_i = {
        .source = "SuperGPQA",
        .choice = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"},
        .answer = "I",
    };
    failed += extractor_self_test_case(
        "MC: a genuine standalone 'I' answer is still picked",
        &mc_i, "</think>Answer: I.", "I");

    const eval_case mc4_d = {
        .source = "SuperGPQA",
        .choice = {"A", "B", "C", "D"},
        .answer = "D",
    };
    failed += extractor_self_test_case(
        "MC: out-of-range pronoun is harmless on 4-choice cases",
        &mc4_d, "</think>Answer: I think it is D", "D");

    /* A distractor the model explicitly rejects *before* stating its pick on
     * the same line must not shadow the real choice ("not B, ... D" /
     * "rules out C, leaving D"). The bare first-valid-letter rule grabbed the
     * rejected letter; a small, high-precision negation-cue skip fixes it.
     * "D, not B" is the guard against the naive "take the last letter" fix:
     * the pick is reached and accepted before the rejected distractor. #321 */
    const eval_case mc_d = {
        .source = "SuperGPQA",
        .choice = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"},
        .answer = "D",
    };
    failed += extractor_self_test_case(
        "MC: 'not B' distractor before the pick does not shadow it",
        &mc_d, "</think>Answer: It is not B, the answer is D", "D");
    failed += extractor_self_test_case(
        "MC: 'rules out C, leaving D' grades the surviving choice",
        &mc_d, "</think>Answer: rules out C, leaving D", "D");
    failed += extractor_self_test_case(
        "MC: contraction negation (isn't B) before the pick is skipped",
        &mc_d, "</think>Answer: It isn't B, so D", "D");
    failed += extractor_self_test_case(
        "MC: a leading pick followed by 'not B' is still graded as the pick",
        &mc_d, "</think>Answer: D, not B", "D");

    /* Integer: when the answer line shows the arithmetic, the graded value
     * must be the stated result (right of the last '='), not the first
     * summand/factor; digits on later lines must not leak in either. Many
     * embedded AIME2025 cases ask for a derived sum (m+n, a+b+c, ...). */
    const eval_case int_293 = {.source = "AIME2025", .answer = "293"};
    failed += extractor_self_test_case(
        "integer: sum line grades the total, not the first summand",
        &int_293, "</think>Answer: m+n = 256+37 = 293", "293");
    const eval_case int_62 = {.source = "AIME2025", .answer = "62"};
    failed += extractor_self_test_case(
        "integer: three-term sum line grades the total",
        &int_62, "</think>Answer: a+b+c = 12+25+25 = 62", "62");
    const eval_case int_81 = {.source = "AIME2025", .answer = "81"};
    failed += extractor_self_test_case(
        "integer: product-sum line grades the result, not the first factor",
        &int_81, "</think>Answer: 2*7 + 3*6 + 5*4 + 7*5 = 81", "81");
    const eval_case int_82 = {.source = "AIME2025", .answer = "82"};
    failed += extractor_self_test_case(
        "integer: digits on a later line do not override the answer line",
        &int_82, "</think>Answer: 82\nThe value 2025 is just the year.", "82");

    failed += validate_eval_cases(false);
    if (failed) return 1;
    printf("p36-eval: answer extractor self-tests passed\n");
    return 0;
}

static bool tui_has_switch_request(eval_ui *ui, int running_idx) {
    return ui->enabled &&
           ui->requested_case >= 0 &&
           ui->requested_case < ui->ncases &&
           ui->requested_case != running_idx;
}

static bool tui_has_quit_request(eval_ui *ui) {
    return ui->enabled && ui->quit_requested;
}

static void mark_case_pending(eval_ui *ui, int idx) {
    ui->status[idx] = EVAL_PENDING;
    ui->guess[idx][0] = '\0';
}

static double tui_wait_if_paused(eval_ui *ui, const char *phase) {
    if (!ui->enabled || !ui->paused) return 0.0;
    bool was_running = ui->run_clock_active;
    if (was_running) tui_run_clock_stop(ui);
    double start = now_sec();
    tui_refresh(ui, phase);
    while (ui->paused) {
        usleep(50000);
        tui_consume_input(ui);
        tui_refresh(ui, phase);
    }
    if (was_running) tui_run_clock_start(ui);
    tui_refresh(ui, phase);
    return now_sec() - start;
}

static void eval_prefill_progress(void *ud, const char *event, int current, int total) {
    eval_ui *ui = ud;
    if (!ui || !event) return;
    if (strcmp(event, "prefill_chunk") && strcmp(event, "prefill_display"))
        return;
    tui_consume_input(ui);
    tui_run_clock_tick(ui);
    ui->prefill_current = current;
    ui->prefill_total = total;
    double elapsed = now_sec() - ui->phase_start_sec;
    ui->speed_tps = elapsed > 0.001 ? (double)current / elapsed : 0.0;
    tui_refresh(ui, "prefill");
    double paused_sec = tui_wait_if_paused(ui, "prefill");
    if (paused_sec > 0.0) ui->phase_start_sec += paused_sec;
}

static eval_run_result run_one_case(p36_engine *engine, p36_session *session,
                                    const eval_config *cfg, eval_ui *ui,
                                    FILE *trace, int idx, int generation_budget,
                                    uint64_t *rng) {
    const eval_case *tc = &ui->cases[idx];
    const bool tty = ui->enabled;
    const bool use_plain_color = !tty && isatty(STDOUT_FILENO);
    const p36_think_mode think_mode = p36_think_mode_for_context(cfg->think_mode, cfg->ctx_size);
    const char *system = eval_system_prompt(cfg);

    char *question = build_question_prompt(tc);
    if (!question) {
        fprintf(stderr, "p36-eval: failed to allocate prompt\n");
        return EVAL_RUN_ERROR;
    }

    p36_tokens prompt = {0};
    p36_encode_chat_prompt(engine, system, question, think_mode, &prompt);
    ui->prompt_tokens[idx] = prompt.len;
    ui->generated_tokens[idx] = 0;

    if (prompt.len >= cfg->ctx_size) {
        ui->active_case = idx;
        if (!ui->selection_active) ui->selected_case = idx;
        ui->guess[idx][0] = '\0';
        ui->status[idx] = EVAL_SKIPPED;
        tui_refresh(ui, "idle");
        trace_write_case(trace, cfg, tc, idx, ui->ncases, "SKIPPED",
                         "prompt does not fit context", system, question, "",
                         think_mode, prompt.len, 0, generation_budget, 0.0, "?", NULL);
        if (!tty) {
            printf("\n[%d/%d] SKIPPED %s/%s prompt=%d ctx=%d\n",
                   idx + 1, ui->ncases, tc->source, tc->id, prompt.len, cfg->ctx_size);
        }
        free(question);
        p36_tokens_free(&prompt);
        return EVAL_RUN_OK;
    }

    int generation_limit = generation_budget;
    int ctx_generation_limit = cfg->ctx_size - prompt.len;
    if (ctx_generation_limit < generation_limit) generation_limit = ctx_generation_limit;
    if (generation_limit < 1) {
        ui->active_case = idx;
        if (!ui->selection_active) ui->selected_case = idx;
        ui->guess[idx][0] = '\0';
        ui->status[idx] = EVAL_SKIPPED;
        tui_refresh(ui, "idle");
        trace_write_case(trace, cfg, tc, idx, ui->ncases, "SKIPPED",
                         "prompt leaves no generation room", system, question, "",
                         think_mode, prompt.len, 0, generation_limit, 0.0, "?", NULL);
        if (!tty) {
            printf("\n[%d/%d] SKIPPED %s/%s prompt=%d ctx=%d\n",
                   idx + 1, ui->ncases, tc->source, tc->id, prompt.len, cfg->ctx_size);
        }
        free(question);
        p36_tokens_free(&prompt);
        return EVAL_RUN_OK;
    }

    ui->active_case = idx;
    if (!ui->selection_active) ui->selected_case = idx;
    ui->requested_case = -1;
    ui->guess[idx][0] = '\0';
    ui->status[idx] = EVAL_PREFILL;
    ui->max_tokens = generation_limit;
    ui->think_max_tokens = generation_limit - cfg->hard_limit_reply_budget;
    if (ui->think_max_tokens < 0) ui->think_max_tokens = 0;
    tui_run_clock_start(ui);
    if (tty) {
        tui_reset_stream(ui, tc, p36_think_mode_enabled(think_mode));
        tui_refresh(ui, "prefill");
    } else {
        printf("\n%s[%d/%d] %s%s%s/%s%s%s %s%s\n",
               use_plain_color ? ANSI_BOLD : "",
               idx + 1, ui->ncases,
               use_plain_color ? ANSI_CYAN : "", tc->source,
               use_plain_color ? ANSI_RESET : "",
               use_plain_color ? ANSI_CYAN : "", tc->domain,
               use_plain_color ? ANSI_RESET : "", tc->title,
               use_plain_color ? ANSI_RESET : "");
        fflush(stdout);
    }

    char err[256];
    p36_session_set_progress(session, eval_prefill_progress, ui);
    p36_session_set_display_progress(session, eval_prefill_progress, ui);
    if (p36_session_sync(session, &prompt, err, sizeof(err)) != 0) {
        p36_session_set_progress(session, NULL, NULL);
        p36_session_set_display_progress(session, NULL, NULL);
        tui_run_clock_stop(ui);
        fprintf(stderr, "p36-eval: prefill failed for %s: %s\n", tc->id, err);
        trace_write_case(trace, cfg, tc, idx, ui->ncases, "ERROR", err,
                         system, question, "", think_mode, prompt.len, 0,
                         generation_limit, 0.0, "?", NULL);
        free(question);
        p36_tokens_free(&prompt);
        return EVAL_RUN_ERROR;
    }
    p36_session_set_progress(session, NULL, NULL);
    p36_session_set_display_progress(session, NULL, NULL);
    int prompt_tokens = prompt.len;
    ui->prompt_tokens[idx] = prompt_tokens;
    p36_tokens_free(&prompt);

    tui_consume_input(ui);
    tui_wait_if_paused(ui, "prefill");
    if (tui_has_quit_request(ui)) {
        ui->status[idx] = EVAL_STOPPED;
        ui->generated_tokens[idx] = 0;
        tui_run_clock_stop(ui);
        tui_refresh(ui, "idle");
        trace_write_case(trace, cfg, tc, idx, ui->ncases, "STOPPED", NULL,
                         system, question, "", think_mode, prompt_tokens, 0,
                         generation_limit, 0.0, "?", NULL);
        free(question);
        return EVAL_RUN_QUIT;
    }
    if (tui_has_switch_request(ui, idx)) {
        mark_case_pending(ui, idx);
        tui_run_clock_stop(ui);
        tui_refresh(ui, "idle");
        trace_write_case(trace, cfg, tc, idx, ui->ncases, "SWITCHED", NULL,
                         system, question, "", think_mode, prompt_tokens, 0,
                         generation_limit, 0.0, "?", NULL);
        free(question);
        return EVAL_RUN_SWITCH;
    }

    ui->status[idx] = EVAL_THINKING;
    ui->generated = 0;
    ui->phase_start_sec = now_sec();
    ui->speed_tps = 0.0;
    byte_buf raw = {0};
    bool plain_in_think = p36_think_mode_enabled(think_mode);
    bool generation_in_think = p36_think_mode_enabled(think_mode);
    eval_think_close_info think_close = {0};
    p36_tokens think_close_tokens = {0};
    if (generation_in_think) {
        /* The model's own close marker: Inkling closes thinking with <|end_message|>, not "</think>". */
        const int think_end = p36_token_think_end(engine);
        if (think_end >= 0) p36_tokens_push(&think_close_tokens, think_end);
        else p36_tokenize_text(engine, "</think>", &think_close_tokens);
    }
    if (!tty && plain_in_think) plain_set_thinking_color(use_plain_color);
    tui_refresh(ui, "thinking");

    const int eos = p36_token_eos(engine);
    double t0 = ui->phase_start_sec;
    int forced_close_pos = -1;
    /* Penalty history, as in p36-server: every token generated for this case,
     * thinking included. Reused across cases and never freed, so none of the
     * early returns below need to release it. */
    static p36_tokens history;
    history.len = 0;
    for (int i = 0; i < generation_limit; i++) {
        if (tty) {
            tui_consume_input(ui);
            if (tui_has_quit_request(ui)) {
                ui->status[idx] = EVAL_STOPPED;
                ui->generated_tokens[idx] = ui->generated;
                tui_run_clock_stop(ui);
                tui_refresh(ui, "idle");
                trace_write_case(trace, cfg, tc, idx, ui->ncases, "STOPPED", NULL,
                                 system, question, raw.v ? raw.v : "", think_mode,
                                 prompt_tokens, ui->generated, generation_limit, now_sec() - t0, "?",
                                 &think_close);
                free(question);
                p36_tokens_free(&think_close_tokens);
                buf_free(&raw);
                return EVAL_RUN_QUIT;
            }
            if (tui_has_switch_request(ui, idx)) {
                mark_case_pending(ui, idx);
                ui->generated_tokens[idx] = ui->generated;
                tui_run_clock_stop(ui);
                tui_refresh(ui, "idle");
                trace_write_case(trace, cfg, tc, idx, ui->ncases, "SWITCHED", NULL,
                                 system, question, raw.v ? raw.v : "", think_mode,
                                 prompt_tokens, ui->generated, generation_limit, now_sec() - t0, "?",
                                 &think_close);
                free(question);
                p36_tokens_free(&think_close_tokens);
                buf_free(&raw);
                return EVAL_RUN_SWITCH;
            }
            double paused_sec = tui_wait_if_paused(ui, ui->in_think ? "thinking" : "answer");
            if (paused_sec > 0.0) {
                ui->phase_start_sec += paused_sec;
                t0 += paused_sec;
            }
            if (tui_has_quit_request(ui)) {
                ui->status[idx] = EVAL_STOPPED;
                ui->generated_tokens[idx] = ui->generated;
                tui_run_clock_stop(ui);
                tui_refresh(ui, "idle");
                trace_write_case(trace, cfg, tc, idx, ui->ncases, "STOPPED", NULL,
                                 system, question, raw.v ? raw.v : "", think_mode,
                                 prompt_tokens, ui->generated, generation_limit, now_sec() - t0, "?",
                                 &think_close);
                free(question);
                p36_tokens_free(&think_close_tokens);
                buf_free(&raw);
                return EVAL_RUN_QUIT;
            }
            if (tui_has_switch_request(ui, idx)) {
                mark_case_pending(ui, idx);
                ui->generated_tokens[idx] = ui->generated;
                tui_run_clock_stop(ui);
                tui_refresh(ui, "idle");
                trace_write_case(trace, cfg, tc, idx, ui->ncases, "SWITCHED", NULL,
                                 system, question, raw.v ? raw.v : "", think_mode,
                                 prompt_tokens, ui->generated, generation_limit, now_sec() - t0, "?",
                                 &think_close);
                free(question);
                p36_tokens_free(&think_close_tokens);
                buf_free(&raw);
                return EVAL_RUN_SWITCH;
            }
        }

        int remaining_budget = generation_limit - ui->generated;
        int close_rank = 0;
        int token = -1;
        eval_think_close_kind close_kind = EVAL_THINK_CLOSE_NONE;

        /* Benchmarks usually cap generation length, but Qwen can spend the
         * entire budget in <think>.  This controller only acts while the model is
         * still in thinking mode.  The soft limit is conservative: it accepts the
         * model's own desire to end thinking when </think> is already near the
         * top of the distribution.  The hard limit is a uniform benchmark rule:
         * leave a fixed answer reserve instead of failing a case because all
         * tokens were spent before the visible answer could start. */
        /* Act only while the session is really inside a think block: Inkling has no
         * "</think>" text, so the strstr() check below never ends generation_in_think. */
        if (generation_in_think && think_close_tokens.len > 0 &&
            (forced_close_pos >= 0 || p36_session_in_think(session))) {
            if (forced_close_pos >= 0) {
                token = think_close_tokens.v[forced_close_pos++];
                if (forced_close_pos >= think_close_tokens.len) forced_close_pos = -1;
            } else if (remaining_budget <= cfg->hard_limit_reply_budget) {
                close_kind = EVAL_THINK_CLOSE_HARD;
                token = think_close_tokens.v[0];
                forced_close_pos = think_close_tokens.len > 1 ? 1 : -1;
            } else if (remaining_budget <= cfg->soft_limit_reply_budget &&
                       think_close_tokens.len == 1) {
                close_rank = token_rank_in_top(session, think_close_tokens.v[0],
                                               cfg->soft_limit_think_close_rank);
                if (close_rank > 0) {
                    close_kind = EVAL_THINK_CLOSE_SOFT;
                    token = think_close_tokens.v[0];
                }
            }
        }
        /* With all penalties at their neutral values this is exactly
         * p36_session_sample, so default runs stay bit-identical. */
        if (token < 0)
            token = p36_session_sample_penalized(session, cfg->temperature, cfg->top_k,
                                                 cfg->top_p, cfg->min_p,
                                                 history.v, history.len,
                                                 cfg->presence_penalty,
                                                 cfg->frequency_penalty,
                                                 cfg->repeat_penalty, NULL, rng);
        if (token == eos && generation_in_think) {
            token = p36_session_eos_to_think_close(session, token);
            if (token != eos) close_kind = EVAL_THINK_CLOSE_EOS;
        }
        if (generation_in_think && remaining_budget <= cfg->hard_limit_reply_budget)
            token = p36_session_think_reopen_to_text(session, token);
        if (token == eos) break;
        p36_tokens_push(&history, token);
        if (close_kind != EVAL_THINK_CLOSE_NONE &&
            think_close.kind == EVAL_THINK_CLOSE_NONE) {
            think_close.kind = close_kind;
            think_close.token_index = ui->generated + 1;
            think_close.remaining_budget = remaining_budget;
            think_close.rank = close_rank;
        }
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            plain_reset_color(use_plain_color);
            ui->generated_tokens[idx] = ui->generated;
            tui_run_clock_stop(ui);
            fprintf(stderr, "p36-eval: decode failed for %s: %s\n", tc->id, err);
            trace_write_case(trace, cfg, tc, idx, ui->ncases, "ERROR", err,
                             system, question, raw.v ? raw.v : "", think_mode,
                             prompt_tokens, ui->generated, generation_limit,
                             now_sec() - t0, "?",
                             &think_close);
            free(question);
            p36_tokens_free(&think_close_tokens);
            buf_free(&raw);
            return EVAL_RUN_ERROR;
        }

        size_t len = 0;
        char *text = p36_token_text(engine, token, &len);
        buf_append(&raw, text, len);
        ui->generated++;
        ui->generated_tokens[idx] = ui->generated;
        tui_run_clock_tick(ui);
        if (generation_in_think && raw.v && strstr(raw.v, "</think>")) {
            generation_in_think = false;
            if (think_close.kind == EVAL_THINK_CLOSE_NONE) {
                think_close.kind = EVAL_THINK_CLOSE_NATURAL;
                think_close.token_index = ui->generated;
                think_close.remaining_budget = remaining_budget;
                think_close.rank = 0;
            }
        }
        double elapsed = now_sec() - ui->phase_start_sec;
        ui->speed_tps = elapsed > 0.001 ? (double)ui->generated / elapsed : 0.0;

        if (tty) {
            stream_append_token_text(ui, text, len, false);
            tui_refresh(ui, ui->in_think ? "thinking" : "answer");
        } else {
            if (plain_in_think && strstr(raw.v ? raw.v : "", "</think>")) {
                plain_in_think = false;
                plain_reset_color(use_plain_color);
            }
            fwrite(text, 1, len, stdout);
            fflush(stdout);
        }
        free(text);
    }
    if (tty) {
        stream_append_token_text(ui, NULL, 0, true);
        tui_draw_stream(ui);
    } else {
        plain_reset_color(use_plain_color);
        if (!raw.v || raw.len == 0 || raw.v[raw.len - 1] != '\n') fputc('\n', stdout);
    }

    char got[EVAL_ANSWER_MAX];
    bool complete = find_case_answer_strict(tc, raw.v ? raw.v : "",
                                            got, sizeof(got));
    snprintf(ui->guess[idx], EVAL_ANSWER_MAX, "%s", got);
    bool pass = complete && answer_matches(tc, got);
    ui->status[idx] = !complete ? EVAL_INCOMPLETE :
                      (pass ? EVAL_PASSED : EVAL_FAILED);
    ui->generated_tokens[idx] = ui->generated;
    tui_run_clock_stop(ui);
    double sec = now_sec() - t0;
    const char *result_name = !complete ? "INCOMPLETE" :
                              (pass ? "PASSED" : "FAILED");
    tui_refresh(ui, !complete ? "incomplete" : (pass ? "passed" : "failed"));
    trace_write_case(trace, cfg, tc, idx, ui->ncases, result_name, NULL,
                     system, question, raw.v ? raw.v : "", think_mode, prompt_tokens,
                     ui->generated, generation_limit, sec, got, &think_close);

    if (!tty) {
        printf("%s%s%s got %s expected %s (%.1fs, %d tokens)\n",
               use_plain_color ? (!complete ? ANSI_YELLOW :
                                  (pass ? ANSI_GREEN : ANSI_RED)) : "",
               !complete ? "INCOMPLETE" : (pass ? "PASSED" : "FAIL"),
               use_plain_color ? ANSI_RESET : "",
               got, tc->answer, sec, ui->generated);
    }

    if (tty && cfg->pause_ms > 0) usleep((useconds_t)cfg->pause_ms * 1000);
    free(question);
    p36_tokens_free(&think_close_tokens);
    buf_free(&raw);
    return EVAL_RUN_OK;
}
