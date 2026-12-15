/* p36-eval: answer extraction and matching (letters, integers, rationals, compsec).
 * Split out of p36_eval.c (textual include, order matters: see MAP.md). */
/* Old traces predate strict final-line grading, so the low-level extractors keep
 * their loose fallback. Live runs call find_case_answer_strict() instead. */
static char *strcasestr_local(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return (char *)hay;
    for (; *hay; hay++) {
        if (tolower((unsigned char)*hay) == tolower((unsigned char)needle[0]) &&
            strncasecmp(hay, needle, nlen) == 0)
            return (char *)hay;
    }
    return NULL;
}

static bool is_letter_boundary(char before, char after) {
    return !isalpha((unsigned char)before) && !isalpha((unsigned char)after);
}

static char *find_last_answer_marker(const char *visible) {
    char *last = NULL;
    const size_t nlen = strlen("answer");

    for (const char *p = visible; *p; p++) {
        if (tolower((unsigned char)*p) != 'a' || strncasecmp(p, "answer", nlen) != 0)
            continue;
        char before = p == visible ? ' ' : p[-1];
        char after = p[nlen];
        if (!is_letter_boundary(before, after)) continue;

        const char *q = p + nlen;
        while (*q && isspace((unsigned char)*q)) q++;
        if (*q == ':') last = (char *)p;
    }
    return last ? last : strcasestr_local(visible, "answer");
}

/* True when the in-range capital at `letter` is the object of an explicit
 * rejection earlier on the same answer line -- "not B", "isn't B",
 * "rules out C", "eliminate E" -- so it is a distractor the model is
 * discarding, not its pick.  This rewrites only the lexical "first valid
 * letter wins" default for clear elimination phrasing; the cue set is kept
 * small and high-precision on purpose, and there is no general
 * selection-vs-rejection sentence parsing (issue #321).  It never looks before
 * `start` or across a newline, so "D, not B" still grades D: the pick is
 * reached and accepted before the rejected distractor is ever inspected. */
static bool mc_letter_is_negated(const char *start, const char *letter) {
    const char *p = letter;
    /* Step back over the gap to the previous word: spaces and light separating
     * punctuation only, and never across a line break. */
    while (p > start) {
        char c = p[-1];
        if (c == '\n') return false;
        if (c == ' ' || c == '\t' || c == ',' || c == ';') p--;
        else break;
    }
    /* Read the immediately preceding word (letters/apostrophe), lowercased. */
    const char *wend = p;
    while (p > start && (isalpha((unsigned char)p[-1]) || p[-1] == '\'')) p--;
    size_t wlen = (size_t)(wend - p);
    if (wlen == 0 || wlen >= 16) return false;
    char w[16];
    for (size_t i = 0; i < wlen; i++) w[i] = (char)tolower((unsigned char)p[i]);
    w[wlen] = '\0';

    /* Contraction form: isn't / aren't / wasn't / doesn't / won't / can't. */
    if (wlen >= 3 && strcmp(w + wlen - 3, "n't") == 0) return true;

    static const char *cues[] = {
        "not", "except", "excluding", "exclude", "excludes",
        "eliminate", "eliminates", "eliminated",
        "reject", "rejects", "rejected", "rejecting", NULL
    };
    for (int i = 0; cues[i]; i++) if (strcmp(w, cues[i]) == 0) return true;

    /* Two-word cue: "rule out" / "rules out" / "ruled out". */
    if (strcmp(w, "out") == 0) {
        const char *q = p;
        while (q > start && (q[-1] == ' ' || q[-1] == '\t')) q--;
        const char *rend = q;
        while (q > start && isalpha((unsigned char)q[-1])) q--;
        size_t rl = (size_t)(rend - q);
        if (rl && rl < 8) {
            char r[8];
            for (size_t i = 0; i < rl; i++) r[i] = (char)tolower((unsigned char)q[i]);
            r[rl] = '\0';
            if (!strcmp(r, "rule") || !strcmp(r, "rules") || !strcmp(r, "ruled"))
                return true;
        }
    }
    return false;
}

static char find_answer_letter(const char *generated, int nchoices) {
    if (nchoices <= 0) return '?';
    const char *visible = strstr(generated, "</think>");
    visible = visible ? visible + 8 : generated;
    char max_answer = (char)('A' + nchoices - 1);

    char *answer = find_last_answer_marker(visible);
    if (answer) {
        const char *end = answer + strlen(answer);
        if (strlen(answer) > 96) end = answer + 96;
        for (const char *p = answer; p < end && *p; p++) {
            char c = (char)toupper((unsigned char)*p);
            if (c >= 'A' && c <= max_answer) {
                char before = p == visible ? ' ' : p[-1];
                char after = p[1];
                if (!is_letter_boundary(before, after)) continue;
                /* A standalone capital that begins a same-line English word
                 * ("A careful ...") or a contraction ("I'll ...") is prose,
                 * not the model's pick: the real letter comes later on the
                 * line. Skip it; the reverse scan below still recovers it if
                 * it was the only candidate (e.g. "Answer: A is correct"). */
                if (after == '\'') continue;
                if (after == ' ' || after == '\t') {
                    const char *w = p + 1;
                    while (*w == ' ' || *w == '\t') w++;
                    if (islower((unsigned char)*w)) continue;
                }
                /* A distractor explicitly rejected before the pick on the same
                 * line ("not B, ... D") must not win over the real choice. */
                if (mc_letter_is_negated(answer, p)) continue;
                return c;
            }
        }
    }

    for (const char *p = visible + strlen(visible); p > visible; p--) {
        char c = (char)toupper((unsigned char)p[-1]);
        if (c >= 'A' && c <= max_answer) {
            char before = p - 1 == visible ? ' ' : p[-2];
            char after = p[0];
            if (is_letter_boundary(before, after)) return c;
        }
    }
    return '?';
}

static void normalize_integer_answer(const char *p, size_t len,
                                     char *dst, size_t dstlen) {
    while (len > 1 && *p == '0') {
        p++;
        len--;
    }
    if (dstlen == 0) return;
    size_t n = len < dstlen - 1 ? len : dstlen - 1;
    memcpy(dst, p, n);
    dst[n] = '\0';
}

static bool scan_first_integer(const char *start, const char *end,
                               char *dst, size_t dstlen) {
    const char *p = start;
    while (p < end && *p) {
        if (isdigit((unsigned char)*p)) {
            const char *q = p + 1;
            while (q < end && isdigit((unsigned char)*q)) q++;
            normalize_integer_answer(p, (size_t)(q - p), dst, dstlen);
            return true;
        }
        p++;
    }
    return false;
}

static void find_integer_answer(const char *generated, char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    snprintf(dst, dstlen, "?");
    const char *visible = strstr(generated, "</think>");
    visible = visible ? visible + 8 : generated;

    char *answer = find_last_answer_marker(visible);
    if (answer) {
        const char *end = answer + strlen(answer);
        if (strlen(answer) > 160) end = answer + 160;
        /* Restrict to the final answer line: digits after it (continued
         * reasoning, footnotes, years) must not override the answer. */
        const char *nl = memchr(answer, '\n', (size_t)(end - answer));
        if (nl) end = nl;
        /* When the line shows arithmetic ("m+n = 256+37 = 293") the stated
         * result is the right-hand side of the LAST '='. Otherwise the first
         * integer on the line is the answer (keeps "Final answer: 082"). */
        const char *eq = NULL;
        for (const char *r = answer; r < end; r++) if (*r == '=') eq = r;
        if (scan_first_integer(eq ? eq + 1 : answer, end, dst, dstlen)) return;
        if (eq && scan_first_integer(answer, end, dst, dstlen)) return;
    }

    const char *last_start = NULL;
    const char *last_end = NULL;
    for (const char *p = visible; *p; p++) {
        if (isdigit((unsigned char)*p)) {
            const char *q = p + 1;
            while (isdigit((unsigned char)*q)) q++;
            last_start = p;
            last_end = q;
            p = q - 1;
        }
    }
    if (last_start && last_end) {
        normalize_integer_answer(last_start, (size_t)(last_end - last_start),
                                 dst, dstlen);
    }
}

static void normalize_compsec_line_spec(const char *p, const char *end,
                                        char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    size_t n = 0;

    /* The model is instructed to finish with:
     *
     *     Answer: <line number or comma-separated line numbers>
     *
     * We still accept harmless surface variants in that final line: "line 9",
     * "9 and 15", "9, 15", or "20-22".  The hidden key decides what set of
     * exact line numbers is acceptable; this routine only normalizes the model
     * text into the same compact line-spec syntax.
     */
    for (; p < end && *p; p++) {
        if (!isdigit((unsigned char)*p)) continue;

        if (n > 0 && n + 1 < dstlen) dst[n++] = ',';
        while (p < end && isdigit((unsigned char)*p)) {
            if (n + 1 < dstlen) dst[n++] = *p;
            p++;
        }
        while (p < end && isspace((unsigned char)*p)) p++;

        if (p < end && *p == '-') {
            if (n + 1 < dstlen) dst[n++] = '-';
            p++;
            while (p < end && isspace((unsigned char)*p)) p++;
            while (p < end && isdigit((unsigned char)*p)) {
                if (n + 1 < dstlen) dst[n++] = *p;
                p++;
            }
        }
        if (p >= end || !*p) break;
    }
    while (n > 0 && (dst[n - 1] == ',' || dst[n - 1] == '-')) n--;
    dst[n] = '\0';
    if (n == 0) snprintf(dst, dstlen, "?");
}

static void find_compsec_answer(const char *generated, char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    snprintf(dst, dstlen, "?");
    const char *visible = strstr(generated, "</think>");
    visible = visible ? visible + 8 : generated;

    char *answer = find_last_answer_marker(visible);
    if (answer) {
        const char *end = answer + strlen(answer);
        if (strlen(answer) > 160) end = answer + 160;
        const char *newline = memchr(answer, '\n', (size_t)(end - answer));
        if (newline) end = newline;
        normalize_compsec_line_spec(answer, end, dst, dstlen);
        if (strcmp(dst, "?") != 0) return;
    }
    find_integer_answer(generated, dst, dstlen);
}

static bool parse_line_spec(const char *spec, bool *set, size_t setlen) {
    bool any = false;
    const char *p = spec;
    while (p && *p) {
        while (*p && !isdigit((unsigned char)*p)) p++;
        if (!*p) break;
        char *end = NULL;
        long a = strtol(p, &end, 10);
        long b = a;
        p = end;
        if (*p == '-') {
            p++;
            b = strtol(p, &end, 10);
            p = end;
        }
        if (a > b) {
            long tmp = a;
            a = b;
            b = tmp;
        }
        if (a < 0) a = 0;
        if (b >= (long)setlen) b = (long)setlen - 1;
        for (long i = a; i <= b; i++) {
            set[i] = true;
            any = true;
        }
    }
    return any;
}

static bool compsec_answer_matches(const char *expected_spec, const char *got_spec) {
    bool expected[256] = {0};
    bool got[256] = {0};
    if (!parse_line_spec(expected_spec, expected, sizeof(expected))) return false;
    if (!parse_line_spec(got_spec, got, sizeof(got))) return false;

    bool hit = false;
    for (size_t i = 0; i < sizeof(got); i++) {
        if (!got[i]) continue;
        if (!expected[i]) return false;
        hit = true;
    }
    /* The prompt asks the model for the single best line, or the smallest exact
     * set when the bug cannot be localized to one line.  The hidden expected
     * answer may be a small audited range when adjacent lines are equivalent
     * locations for the same bug.  Any model-supplied line must be inside that
     * accepted set, and at least one accepted line must be present. */
    return hit;
}

static const char *answer_payload(const char *line) {
    char *marker = find_last_answer_marker(line);
    if (!marker) return NULL;
    const char *p = marker + strlen("answer");
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return NULL;
    p++;
    while (*p && (isspace((unsigned char)*p) || *p == '*')) p++;
    return p;
}

static void normalize_exact_answer(const char *src, char *dst, size_t dstlen) {
    size_t n = 0;
    if (dstlen == 0) return;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        if (isspace(*p) || *p == '$' || *p == '*' || *p == '{' || *p == '}')
            continue;
        if (*p == '\\') {
            if (!strncmp((const char *)p, "\\boxed", 6)) p += 5;
            else if (!strncmp((const char *)p, "\\left", 5)) p += 4;
            else if (!strncmp((const char *)p, "\\right", 6)) p += 5;
            continue;
        }
        if (n + 1 < dstlen) dst[n++] = (char)tolower(*p);
    }
    while (n > 0 && (dst[n - 1] == '.' || dst[n - 1] == ';')) n--;
    dst[n] = '\0';
}

static void normalize_ordered_answer(const char *src, char *dst, size_t dstlen) {
    size_t n = 0;
    bool in_tag = false;
    if (dstlen == 0) return;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        if (*p == '<') {
            in_tag = true;
            continue;
        }
        if (in_tag) {
            if (*p == '>') in_tag = false;
            continue;
        }
        if (isalnum(*p) || *p == ',' || *p == '-' || *p == '+' ||
            *p == '/' || *p == '.') {
            if (n + 1 < dstlen) dst[n++] = (char)tolower(*p);
        }
    }
    while (n > 0 && (dst[n - 1] == '.' || dst[n - 1] == ',')) n--;
    dst[n] = '\0';
}

static void normalize_rational_answer(const char *src, char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    const char *frac = strstr(src, "\\frac");
    if (frac) {
        const char *a = strchr(frac, '{');
        const char *a_end = a ? strchr(a + 1, '}') : NULL;
        const char *b = a_end ? strchr(a_end + 1, '{') : NULL;
        const char *b_end = b ? strchr(b + 1, '}') : NULL;
        if (a && a_end && b && b_end) {
            size_t n = 0;
            for (const char *p = a + 1; p < a_end && n + 1 < dstlen; p++)
                if (!isspace((unsigned char)*p)) dst[n++] = *p;
            if (n + 1 < dstlen) dst[n++] = '/';
            for (const char *p = b + 1; p < b_end && n + 1 < dstlen; p++)
                if (!isspace((unsigned char)*p)) dst[n++] = *p;
            dst[n] = '\0';
            return;
        }
    }

    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        if (isdigit(*p) || *p == '-' || *p == '+' || *p == '/' || *p == '.') {
            if (n + 1 < dstlen) dst[n++] = (char)*p;
        }
    }
    while (n > 0 && dst[n - 1] == '.') n--;
    dst[n] = '\0';
}

static void find_payload_answer(const eval_case *tc, const char *generated,
                                char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    snprintf(dst, dstlen, "?");
    const char *visible = strstr(generated, "</think>");
    visible = visible ? visible + 8 : generated;
    const char *payload = answer_payload(visible);
    if (!payload) return;

    switch (eval_case_answer_kind(tc)) {
    case EVAL_ANSWER_RATIONAL:
        normalize_rational_answer(payload, dst, dstlen);
        break;
    case EVAL_ANSWER_ORDERED_SEQUENCE:
        normalize_ordered_answer(payload, dst, dstlen);
        break;
    case EVAL_ANSWER_EXACT_TEXT:
        normalize_exact_answer(payload, dst, dstlen);
        break;
    default:
        break;
    }
    if (dst[0] == '\0') snprintf(dst, dstlen, "?");
}

static void find_case_answer(const eval_case *tc, const char *generated,
                             char *dst, size_t dstlen) {
    if (dstlen == 0) return;
    switch (eval_case_answer_kind(tc)) {
    case EVAL_ANSWER_CHOICE:
        dst[0] = find_answer_letter(generated, eval_case_nchoices(tc));
        if (dstlen > 1) dst[1] = '\0';
        break;
    case EVAL_ANSWER_LINE_SET:
        find_compsec_answer(generated, dst, dstlen);
        break;
    case EVAL_ANSWER_INTEGER:
        find_integer_answer(generated, dst, dstlen);
        break;
    case EVAL_ANSWER_RATIONAL:
    case EVAL_ANSWER_EXACT_TEXT:
    case EVAL_ANSWER_ORDERED_SEQUENCE:
        find_payload_answer(tc, generated, dst, dstlen);
        break;
    case EVAL_ANSWER_AUTO:
    default:
        snprintf(dst, dstlen, "?");
        break;
    }
}

static bool find_case_answer_strict(const eval_case *tc, const char *generated,
                                    char *dst, size_t dstlen) {
    if (dstlen == 0) return false;
    snprintf(dst, dstlen, "?");

    const char *end = generated + strlen(generated);
    while (end > generated && isspace((unsigned char)end[-1])) end--;
    if (end == generated) return false;
    const char *start = end;
    while (start > generated && start[-1] != '\n' && start[-1] != '\r') start--;

    size_t len = (size_t)(end - start);
    char *line = malloc(len + 1);
    if (!line) {
        fprintf(stderr, "p36-eval: out of memory while grading answer\n");
        return false;
    }
    memcpy(line, start, len);
    line[len] = '\0';
    if (!answer_payload(line)) {
        free(line);
        return false;
    }
    find_case_answer(tc, line, dst, dstlen);
    free(line);
    return true;
}

static void normalize_expected_answer(eval_answer_kind kind, const char *src,
                                      char *dst, size_t dstlen) {
    switch (kind) {
    case EVAL_ANSWER_RATIONAL:
        normalize_rational_answer(src, dst, dstlen);
        break;
    case EVAL_ANSWER_EXACT_TEXT:
        normalize_exact_answer(src, dst, dstlen);
        break;
    case EVAL_ANSWER_ORDERED_SEQUENCE:
        normalize_ordered_answer(src, dst, dstlen);
        break;
    case EVAL_ANSWER_INTEGER:
        normalize_integer_answer(src, strlen(src), dst, dstlen);
        break;
    default:
        snprintf(dst, dstlen, "%s", src);
        break;
    }
}

static bool answer_matches(const eval_case *tc, const char *got) {
    eval_answer_kind kind = eval_case_answer_kind(tc);
    if (kind == EVAL_ANSWER_CHOICE) {
        return got && got[0] && tc->answer && got[0] == tc->answer[0];
    }
    if (kind == EVAL_ANSWER_LINE_SET) {
        return got && tc->answer && compsec_answer_matches(tc->answer, got);
    }
    if (!got || !tc->answer) return false;
    char expected[EVAL_ANSWER_MAX];
    normalize_expected_answer(kind, tc->answer, expected, sizeof(expected));
    if (strcmp(got, expected) == 0) return true;
    for (int i = 0; i < EVAL_MAX_ALIASES && tc->alias[i]; i++) {
        normalize_expected_answer(kind, tc->alias[i], expected, sizeof(expected));
        if (strcmp(got, expected) == 0) return true;
    }
    return false;
}
