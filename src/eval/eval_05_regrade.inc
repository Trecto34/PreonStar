/* p36-eval: trace file reading and regrading.
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
static char *read_text_file(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "p36-eval: cannot open trace '%s': %s\n",
                path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "p36-eval: cannot seek trace '%s': %s\n",
                path, strerror(errno));
        fclose(fp);
        return NULL;
    }
    long len_long = ftell(fp);
    if (len_long < 0) {
        fprintf(stderr, "p36-eval: cannot tell trace size '%s': %s\n",
                path, strerror(errno));
        fclose(fp);
        return NULL;
    }
    rewind(fp);

    size_t len = (size_t)len_long;
    char *buf = malloc(len + 1);
    if (!buf) {
        fprintf(stderr, "p36-eval: out of memory\n");
        fclose(fp);
        return NULL;
    }
    if (len && fread(buf, 1, len, fp) != len) {
        fprintf(stderr, "p36-eval: cannot read trace '%s': %s\n",
                path, ferror(fp) ? strerror(errno) : "short read");
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    buf[len] = '\0';
    if (len_out) *len_out = len;
    return buf;
}

static const char *bounded_strstr(const char *start, const char *end,
                                  const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return start;
    if ((size_t)(end - start) < nlen) return NULL;
    for (const char *p = start; p + nlen <= end; p++) {
        if (!memcmp(p, needle, nlen)) return p;
    }
    return NULL;
}

static void copy_span(char *dst, size_t dstlen, const char *start, const char *end) {
    if (dstlen == 0) return;
    while (end > start && (end[-1] == '\r' || end[-1] == '\n')) end--;
    size_t n = (size_t)(end - start);
    if (n >= dstlen) n = dstlen - 1;
    memcpy(dst, start, n);
    dst[n] = '\0';
}

static const char *trace_skip_counted_block(const char *line,
                                            const char *line_end,
                                            const char *end) {
    /*
     * Trace regrading must scan metadata lines without being confused by model
     * output.  Prefer the byte count written by trace_write_block(); the older
     * delimiter-only parser is still accepted in trace_copy_model_output for
     * compatibility with existing trace files.
     */
    const char *begin = bounded_strstr(line, line_end, "_BEGIN bytes=");
    if (!begin || begin == line) return NULL;

    size_t label_len = (size_t)(begin - line);
    if (label_len > 96) return NULL;

    char end_marker[128];
    int marker_len = snprintf(end_marker, sizeof(end_marker), "%.*s_END",
                              (int)label_len, line);
    if (marker_len <= 0 || (size_t)marker_len >= sizeof(end_marker)) return NULL;

    const char *bytes = begin + strlen("_BEGIN bytes=");
    char *endptr = NULL;
    unsigned long long declared = strtoull(bytes, &endptr, 10);
    if (endptr == bytes || endptr > line_end) return NULL;

    const char *content = line_end < end ? line_end + 1 : end;
    if (declared > (unsigned long long)(end - content)) return NULL;

    const char *marker = content + (size_t)declared;
    if (marker < end && *marker == '\n') marker++;
    if ((size_t)(end - marker) < (size_t)marker_len ||
        memcmp(marker, end_marker, (size_t)marker_len) != 0)
        return NULL;

    const char *after_marker = marker + marker_len;
    const char *after_line = memchr(after_marker, '\n', (size_t)(end - after_marker));
    return after_line ? after_line + 1 : end;
}

static const char *trace_find_next_case(const char *start, const char *end) {
    const char *p = start;
    while (p < end) {
        const char *line_end = memchr(p, '\n', (size_t)(end - p));
        if (!line_end) line_end = end;

        const char *skip = trace_skip_counted_block(p, line_end, end);
        if (skip && skip > p) {
            p = skip;
            continue;
        }

        const char *case_marker = "===== CASE ";
        size_t marker_len = strlen(case_marker);
        if ((size_t)(line_end - p) >= marker_len &&
            !memcmp(p, case_marker, marker_len))
            return p;

        p = line_end < end ? line_end + 1 : end;
    }
    return NULL;
}

static const char *trace_find_block_begin(const char *start, const char *end,
                                          const char *label) {
    size_t label_len = strlen(label);
    const char *p = start;
    while (p < end) {
        const char *line_end = memchr(p, '\n', (size_t)(end - p));
        if (!line_end) line_end = end;

        if ((size_t)(line_end - p) >= label_len &&
            !memcmp(p, label, label_len))
            return p;

        const char *skip = trace_skip_counted_block(p, line_end, end);
        if (skip && skip > p) {
            p = skip;
            continue;
        }

        p = line_end < end ? line_end + 1 : end;
    }
    return NULL;
}

static bool trace_get_line_field(const char *start, const char *end,
                                 const char *key, char *dst, size_t dstlen) {
    size_t keylen = strlen(key);
    if (dstlen > 0) dst[0] = '\0';

    const char *p = start;
    while (p < end) {
        const char *line_end = memchr(p, '\n', (size_t)(end - p));
        if (!line_end) line_end = end;
        if ((size_t)(line_end - p) >= keylen && !memcmp(p, key, keylen)) {
            copy_span(dst, dstlen, p + keylen, line_end);
            return true;
        }
        p = line_end < end ? line_end + 1 : end;
    }
    return false;
}

static const eval_case *find_eval_case_by_source_id(const char *source,
                                                    const char *id) {
    for (size_t i = 0; i < eval_core_case_count(); i++) {
        if (eval_core_cases[i].source && eval_core_cases[i].id &&
            !strcmp(eval_core_cases[i].source, source) &&
            !strcmp(eval_core_cases[i].id, id))
            return &eval_core_cases[i];
    }
    for (size_t i = 0; i < eval_hard_case_count; i++) {
        if (eval_hard_cases[i].source && eval_hard_cases[i].id &&
            !strcmp(eval_hard_cases[i].source, source) &&
            !strcmp(eval_hard_cases[i].id, id))
            return &eval_hard_cases[i];
    }
    return NULL;
}

static char *trace_copy_model_output(const char *case_start, const char *case_end) {
    const char *begin = trace_find_block_begin(case_start, case_end, "MODEL_OUTPUT_BEGIN");
    if (!begin) return NULL;
    const char *line_end = memchr(begin, '\n', (size_t)(case_end - begin));
    if (!line_end) return NULL;
    const char *content = line_end + 1;

    size_t len = 0;
    const char *bytes = bounded_strstr(begin, line_end, "bytes=");
    if (bytes) {
        char *endptr = NULL;
        unsigned long long declared = strtoull(bytes + 6, &endptr, 10);
        if (endptr == bytes + 6 || endptr > line_end ||
            declared > (unsigned long long)(case_end - content))
            return NULL;
        len = (size_t)declared;
        const char *marker = content + len;
        if (marker < case_end && *marker == '\n') marker++;
        if ((size_t)(case_end - marker) < strlen("MODEL_OUTPUT_END") ||
            memcmp(marker, "MODEL_OUTPUT_END", strlen("MODEL_OUTPUT_END")) != 0)
            return NULL;
    } else {
        const char *finish = bounded_strstr(content, case_end, "\nMODEL_OUTPUT_END");
        if (!finish) return NULL;
        len = (size_t)(finish - content);
    }

    char *out = malloc(len + 1);
    if (!out) {
        fprintf(stderr, "p36-eval: out of memory\n");
        return NULL;
    }
    memcpy(out, content, len);
    out[len] = '\0';
    return out;
}

typedef enum {
    REGRADE_NOT_GRADED,
    REGRADE_PASSED,
    REGRADE_FAILED,
} regrade_outcome;

/* Decide how one trace case regrades. Only PASSED/FAILED traces were graded by
 * a completed run; STOPPED/SKIPPED/SWITCHED/ERROR cases carry partial or no
 * model output and must be reported as not-graded rather than counted, since
 * grading them inflates the totals and raises spurious "changed" drift. An
 * empty status keeps legacy traces (written before the status line) working. */
static regrade_outcome regrade_case_outcome(const eval_case *tc,
                                            const char *traced_status,
                                            const char *model_output,
                                            char *got, size_t gotlen) {
    bool gradeable = traced_status[0] == '\0' ||
                     !strcmp(traced_status, "PASSED") ||
                     !strcmp(traced_status, "FAILED");
    if (!gradeable) {
        if (gotlen) got[0] = '\0';
        return REGRADE_NOT_GRADED;
    }
    find_case_answer(tc, model_output, got, gotlen);
    return answer_matches(tc, got) ? REGRADE_PASSED : REGRADE_FAILED;
}

static int regrade_trace_file(const char *path) {
    size_t len = 0;
    char *text = read_text_file(path, &len);
    if (!text) return 2;

    const char *start = text;
    const char *end = text + len;
    int total = 0;
    int passed = 0;
    int failed = 0;
    int changed = 0;
    int unknown = 0;
    int parse_errors = 0;
    int not_graded = 0;

    while (true) {
        const char *case_start = trace_find_next_case(start, end);
        if (!case_start) break;
        const char *after_header = memchr(case_start, '\n', (size_t)(end - case_start));
        after_header = after_header ? after_header + 1 : end;
        const char *case_end = trace_find_next_case(after_header, end);
        if (!case_end) case_end = end;
        start = case_end;
        total++;

        char source[64];
        char id[128];
        char traced_status[32];
        char traced_pick[EVAL_ANSWER_MAX];
        if (!trace_get_line_field(case_start, case_end, "source: ", source, sizeof(source)) ||
            !trace_get_line_field(case_start, case_end, "id: ", id, sizeof(id))) {
            fprintf(stderr, "p36-eval: trace case %d is missing source/id\n", total);
            parse_errors++;
            continue;
        }
        trace_get_line_field(case_start, case_end, "status: ", traced_status, sizeof(traced_status));
        trace_get_line_field(case_start, case_end, "picked: ", traced_pick, sizeof(traced_pick));

        const eval_case *tc = find_eval_case_by_source_id(source, id);
        if (!tc) {
            fprintf(stderr, "p36-eval: trace case %d not found in embedded cases: %s/%s\n",
                    total, source, id);
            unknown++;
            continue;
        }

        char *model_output = trace_copy_model_output(case_start, case_end);
        if (!model_output) {
            fprintf(stderr, "p36-eval: trace case %d is missing MODEL_OUTPUT block: %s/%s\n",
                    total, source, id);
            parse_errors++;
            continue;
        }

        char got[EVAL_ANSWER_MAX];
        regrade_outcome outcome =
            regrade_case_outcome(tc, traced_status, model_output, got, sizeof(got));
        if (outcome == REGRADE_NOT_GRADED) {
            not_graded++;
            free(model_output);
            continue;
        }
        bool ok = (outcome == REGRADE_PASSED);
        if (ok) passed++;
        else failed++;

        bool traced_ok = !strcmp(traced_status, "PASSED");
        if ((traced_status[0] && ok != traced_ok) ||
            (traced_pick[0] && strcmp(got, traced_pick) != 0)) {
            changed++;
            printf("case %d %s/%s: trace %s picked=%s -> regrade %s picked=%s expected=%s\n",
                   total, source, id,
                   traced_status[0] ? traced_status : "?",
                   traced_pick[0] ? traced_pick : "?",
                   ok ? "PASSED" : "FAILED", got, tc->answer ? tc->answer : "?");
        }
        free(model_output);
    }

    printf("p36-eval: regraded %d cases from %s: passed=%d failed=%d changed=%d not_graded=%d unknown=%d parse_errors=%d\n",
           total, path, passed, failed, changed, not_graded, unknown, parse_errors);
    free(text);
    return (unknown || parse_errors || total == 0) ? 1 : 0;
}

static int extractor_self_test_case(const char *name, const eval_case *tc,
                                    const char *generated,
                                    const char *expected_extract) {
    char got[EVAL_ANSWER_MAX];
    find_case_answer(tc, generated, got, sizeof(got));
    if (strcmp(got, expected_extract) == 0 && answer_matches(tc, got)) return 0;

    fprintf(stderr,
            "p36-eval: extractor self-test failed: %s (got %s, expected %s, key %s)\n",
            name, got, expected_extract, tc->answer ? tc->answer : "?");
    return 1;
}

static int extractor_strict_self_test_case(const char *name, const eval_case *tc,
                                           const char *generated,
                                           bool expected_complete,
                                           const char *expected_extract) {
    char got[EVAL_ANSWER_MAX];
    bool complete = find_case_answer_strict(tc, generated, got, sizeof(got));
    bool ok = complete == expected_complete;
    if (expected_complete)
        ok = ok && !strcmp(got, expected_extract) && answer_matches(tc, got);
    if (ok) return 0;

    fprintf(stderr,
            "p36-eval: strict extractor self-test failed: %s "
            "(complete %d/%d, got %s, expected %s)\n",
            name, complete, expected_complete, got,
            expected_extract ? expected_extract : "-");
    return 1;
}

static int trace_copy_self_test_case(void) {
    const char *prompt_output =
        "Prompt text may mention\n"
        "MODEL_OUTPUT_BEGIN without being the model block.\n";
    const char *model_output =
        "</think>Trace payload may mention\n"
        "MODEL_OUTPUT_END before the real marker.\n"
        "===== CASE not a real case =====\n"
        "Answer: F";
    char trace_case[1024];
    int n = snprintf(trace_case, sizeof(trace_case),
                     "===== CASE 1/2 SuperGPQA/trace-copy-self-test =====\n"
                     "source: SuperGPQA\n"
                     "id: trace-copy-self-test\n"
                     "QUESTION_PROMPT_BEGIN bytes=%zu\n"
                     "%s\n"
                     "QUESTION_PROMPT_END\n"
                     "MODEL_OUTPUT_BEGIN bytes=%zu\n"
                     "%s\n"
                     "MODEL_OUTPUT_END\n"
                     "\n"
                     "===== CASE 2/2 SuperGPQA/trace-copy-self-test-2 =====\n",
                     strlen(prompt_output), prompt_output,
                     strlen(model_output), model_output);
    if (n < 0 || (size_t)n >= sizeof(trace_case)) {
        fprintf(stderr, "p36-eval: trace self-test setup failed\n");
        return 1;
    }

    const char *trace_start = trace_case;
    const char *trace_end = trace_case + strlen(trace_case);
    const char *first = trace_find_next_case(trace_start, trace_end);
    const char *after_header = first ? memchr(first, '\n', (size_t)(trace_end - first)) : NULL;
    after_header = after_header ? after_header + 1 : trace_end;
    const char *second = first ? trace_find_next_case(after_header, trace_end) : NULL;
    if (!first || !second || !strstr(second, "===== CASE 2/2")) {
        fprintf(stderr, "p36-eval: trace self-test failed: embedded case marker skip\n");
        return 1;
    }

    char *copied = trace_copy_model_output(first, second);
    if (!copied || strcmp(copied, model_output) != 0) {
        fprintf(stderr, "p36-eval: trace self-test failed: MODEL_OUTPUT byte copy\n");
        free(copied);
        return 1;
    }
    free(copied);
    return 0;
}

static int regrade_status_self_test_case(void) {
    int failed = 0;
    const eval_case integer = {.source = "AIME2025", .answer = "82"};
    char got[EVAL_ANSWER_MAX];

    if (regrade_case_outcome(&integer, "PASSED", "</think>Answer: 82",
                             got, sizeof(got)) != REGRADE_PASSED) {
        fprintf(stderr, "p36-eval: regrade self-test failed: PASSED trace not regraded\n");
        failed++;
    }
    /* An interrupted run whose partial output happens to look correct must not
     * be counted or flagged as drift. */
    if (regrade_case_outcome(&integer, "STOPPED", "</think>Answer: 82",
                             got, sizeof(got)) != REGRADE_NOT_GRADED) {
        fprintf(stderr, "p36-eval: regrade self-test failed: STOPPED trace was graded\n");
        failed++;
    }
    /* Legacy traces without a status line stay gradeable. */
    if (regrade_case_outcome(&integer, "", "</think>Answer: 82",
                             got, sizeof(got)) != REGRADE_PASSED) {
        fprintf(stderr, "p36-eval: regrade self-test failed: legacy empty status not graded\n");
        failed++;
    }
    return failed;
}
