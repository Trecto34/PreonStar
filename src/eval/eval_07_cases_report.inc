/* p36-eval: case sequencing, report status names, case validation and listing.
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
static int next_pending_case(eval_ui *ui, int start) {
    if (ui->ncases <= 0) return -1;
    for (int off = 0; off < ui->ncases; off++) {
        int i = (start + off) % ui->ncases;
        if (ui->status[i] == EVAL_PENDING) return i;
    }
    return -1;
}

static int parse_case_sequence(const char *arg, int ncases, int **seq_out, int *len_out) {
    int cap = 8;
    int len = 0;
    int *seq = malloc((size_t)cap * sizeof(*seq));
    if (!seq) {
        fprintf(stderr, "p36-eval: out of memory while parsing --case-sequence\n");
        return -1;
    }

    const char *p = arg;
    while (p && *p) {
        while (isspace((unsigned char)*p)) p++;
        if (!*p) break;
        errno = 0;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || errno != 0 || v < 1 || v > ncases) {
            fprintf(stderr,
                    "p36-eval: invalid --case-sequence entry near '%s' "
                    "(valid range: 1..%d)\n",
                    p, ncases);
            free(seq);
            return -1;
        }
        if (len == cap) {
            cap *= 2;
            int *new_seq = realloc(seq, (size_t)cap * sizeof(*seq));
            if (!new_seq) {
                fprintf(stderr, "p36-eval: out of memory while parsing --case-sequence\n");
                free(seq);
                return -1;
            }
            seq = new_seq;
        }
        seq[len++] = (int)v - 1;
        p = end;
        while (isspace((unsigned char)*p)) p++;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p) {
            fprintf(stderr, "p36-eval: expected comma in --case-sequence near '%s'\n", p);
            free(seq);
            return -1;
        }
    }
    if (len == 0) {
        fprintf(stderr, "p36-eval: --case-sequence cannot be empty\n");
        free(seq);
        return -1;
    }
    *seq_out = seq;
    *len_out = len;
    return 0;
}

static void log_context_memory(p36_backend backend,
                               int         ctx_size,
                               uint32_t    prefill_chunk,
                               p36_kv_cache_type cache_type_k,
                               p36_kv_cache_type cache_type_v) {
    p36_context_memory m =
        p36_context_memory_estimate_configured(backend,
                                               ctx_size,
                                               prefill_chunk,
                                               cache_type_k,
                                               cache_type_v);
    fprintf(stderr,
            "p36-eval: context buffers %.2f MiB (ctx=%d, backend=%s, prefill_chunk=%u, raw_kv_rows=%u, compressed_kv_rows=%u)\n",
            (double)m.total_bytes / (1024.0 * 1024.0),
            ctx_size,
            p36_backend_name(backend),
            m.prefill_cap,
            m.raw_cap,
            m.comp_cap);
}

static const char *report_status_name(eval_status st) {
    switch (st) {
    case EVAL_PASSED: return "PASSED";
    case EVAL_FAILED: return "FAILED";
    case EVAL_INCOMPLETE: return "INCOMPLETE";
    case EVAL_SKIPPED: return "SKIPPED";
    case EVAL_STOPPED: return "STOPPED";
    case EVAL_PREFILL: return "PREFILL";
    case EVAL_THINKING: return "RUNNING";
    case EVAL_PENDING:
    default: return "PENDING";
    }
}

static void print_eval_report(const eval_ui *ui, int ncases, int passed, int failed,
                              int incomplete) {
    char elapsed[32];
    format_run_elapsed(elapsed, sizeof(elapsed), tui_run_clock_visible_sec(ui));

    printf("p36-eval: %d/%d passed", passed, ncases);
    if (failed) printf(", %d failed", failed);
    if (incomplete) printf(", %d incomplete", incomplete);
    printf(", runtime %s\n", elapsed);
    printf("%-3s %-10s %8s %8s %8s %-20s %-20s %s\n",
           "#", "state", "prompt", "gen", "total", "given", "correct", "test");
    for (int i = 0; i < ncases; i++) {
        int prompt_tokens = ui->prompt_tokens ? ui->prompt_tokens[i] : 0;
        int generated_tokens = ui->generated_tokens ? ui->generated_tokens[i] : 0;
        int total_tokens = prompt_tokens + generated_tokens;
        const char *given = ui->guess && ui->guess[i][0] ? ui->guess[i] : "-";
        printf("%3d %-10s %8d %8d %8d %-20.20s %-20.20s %s/%s\n",
               i + 1,
               report_status_name(ui->status[i]),
               prompt_tokens,
               generated_tokens,
               total_tokens,
               given,
               ui->cases[i].answer,
               ui->cases[i].source,
               ui->cases[i].id);
    }
}

static const eval_case *eval_case_at(size_t index, bool *hard_out) {
    size_t core_count = eval_core_case_count();
    if (index < core_count) {
        if (hard_out) *hard_out = false;
        return &eval_core_cases[index];
    }
    if (hard_out) *hard_out = true;
    return &eval_hard_cases[index - core_count];
}

static bool eval_source_is_declared(const char *source) {
    for (size_t i = 0; i < eval_hard_source_count; i++)
        if (!strcmp(source, eval_hard_sources[i].name)) return true;
    return false;
}

static int validate_eval_cases(bool verbose) {
    const size_t core_count = eval_core_case_count();
    const size_t total = core_count + eval_hard_case_count;
    int errors = 0;
    size_t smoke_count = 0, hard_count = 0, lifeos_count = 0, multi_count = 0;

    for (size_t i = 0; i < total; i++) {
        bool hard = false;
        const eval_case *tc = eval_case_at(i, &hard);
        const char *where = hard ? "hard" : "core";
#define REQUIRE_CASE_FIELD(field) do { \
        if (!tc->field || !tc->field[0]) { \
            fprintf(stderr, "p36-eval: %s case %zu has no %s\n", \
                    where, i + 1, #field); \
            errors++; \
        } \
    } while (0)
        REQUIRE_CASE_FIELD(source);
        REQUIRE_CASE_FIELD(id);
        REQUIRE_CASE_FIELD(domain);
        REQUIRE_CASE_FIELD(title);
        REQUIRE_CASE_FIELD(question);
        REQUIRE_CASE_FIELD(answer);
#undef REQUIRE_CASE_FIELD

        if (hard && (tc->suites & EVAL_SUITE_HARD_SMOKE)) smoke_count++;
        if (hard && (tc->suites & EVAL_SUITE_HARD)) hard_count++;
        if (hard && (tc->suites & EVAL_SUITE_LIFEOS)) lifeos_count++;
        if (hard && (tc->suites & EVAL_SUITE_MULTILINGUAL)) multi_count++;
        if (!tc->source || !tc->id || !tc->answer) continue;
        if (tc->answer_kind < EVAL_ANSWER_AUTO ||
            tc->answer_kind > EVAL_ANSWER_LINE_SET) {
            fprintf(stderr, "p36-eval: %s/%s has an invalid answer kind\n",
                    tc->source, tc->id);
            errors++;
            continue;
        }

        int nchoices = eval_case_nchoices(tc);
        bool saw_gap = false;
        for (int c = 0; c < EVAL_MAX_CHOICES; c++) {
            if (!tc->choice[c]) saw_gap = true;
            else if (saw_gap) {
                fprintf(stderr, "p36-eval: %s/%s has a gap in its choices\n",
                        tc->source, tc->id);
                errors++;
                break;
            }
        }

        eval_answer_kind kind = eval_case_answer_kind(tc);
        if (kind == EVAL_ANSWER_CHOICE) {
            if (nchoices < 2 || strlen(tc->answer) != 1 ||
                tc->answer[0] < 'A' || tc->answer[0] >= 'A' + nchoices) {
                fprintf(stderr, "p36-eval: %s/%s has an invalid choice key\n",
                        tc->source, tc->id);
                errors++;
            }
        } else if (nchoices != 0) {
            fprintf(stderr, "p36-eval: %s/%s has choices but is not choice-graded\n",
                    tc->source, tc->id);
            errors++;
        } else if (kind == EVAL_ANSWER_LINE_SET) {
            bool lines[256] = {0};
            if (!parse_line_spec(tc->answer, lines, sizeof(lines))) {
                fprintf(stderr, "p36-eval: %s/%s has an invalid line-set key\n",
                        tc->source, tc->id);
                errors++;
            }
        } else {
            char normalized[EVAL_ANSWER_MAX];
            normalize_expected_answer(kind, tc->answer,
                                      normalized, sizeof(normalized));
            if (!normalized[0] || !strcmp(normalized, "?")) {
                fprintf(stderr, "p36-eval: %s/%s has an invalid answer key\n",
                        tc->source, tc->id);
                errors++;
            }
        }

        if (hard) {
            if (tc->answer_kind == EVAL_ANSWER_AUTO ||
                !(tc->suites & (EVAL_SUITE_HARD | EVAL_SUITE_LIFEOS |
                                EVAL_SUITE_MULTILINGUAL)) || tc->max_tokens == 0 ||
                !eval_source_is_declared(tc->source)) {
                fprintf(stderr,
                        "p36-eval: hard case %s/%s lacks type, suite, budget, or source metadata\n",
                        tc->source, tc->id);
                errors++;
            }
        }

        for (size_t j = i + 1; j < total; j++) {
            const eval_case *other = eval_case_at(j, NULL);
            if (other->source && other->id &&
                !strcmp(tc->source, other->source) && !strcmp(tc->id, other->id)) {
                fprintf(stderr, "p36-eval: duplicate case ID %s/%s\n",
                        tc->source, tc->id);
                errors++;
            }
        }
    }

    if (hard_count != 50 || smoke_count != 12 || lifeos_count != 6 || multi_count != 16) {
        fprintf(stderr,
                "p36-eval: suite shape changed: hard=%zu smoke=%zu lifeos=%zu "
                "multilingual=%zu (expected 50/12/6/16)\n",
                hard_count, smoke_count, lifeos_count, multi_count);
        errors++;
    }
    if (verbose || errors)
        printf("p36-eval: validated %zu core, %zu hard (%zu hard-smoke), %zu lifeos, "
               "%zu multilingual cases: %s\n",
               core_count, hard_count, smoke_count, lifeos_count, multi_count,
               errors ? "FAILED" : "ok");
    return errors ? 1 : 0;
}

static void list_eval_cases(const eval_case *cases, int ncases) {
    printf("#\tsource\tdomain\tid\tanswer-kind\ttitle\n");
    for (int i = 0; i < ncases; i++) {
        printf("%d\t%s\t%s\t%s\t%s\t%s\n",
               i + 1, cases[i].source, cases[i].domain, cases[i].id,
               eval_answer_kind_name(eval_case_answer_kind(&cases[i])),
               cases[i].title);
    }
}
