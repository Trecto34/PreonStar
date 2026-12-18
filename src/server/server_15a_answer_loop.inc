/* Final-answer loop guard (opt-in "repetition_guard" on Chat Completions).
 *
 * It feeds only answer prose to agent_repetition_detector (p36_loopguard.h),
 * the same conservative check the thinking guard uses, minus its near-equal
 * line rule: 12 equal lines, or a 16..256-byte cycle repeated 8 times.  Code spans,
 * table rows (pipes) and tabs restart the window: verbatim code and table
 * columns repeat on purpose.  Reasoning and tool calls are never fed. */
static bool answer_guard_enabled(const request *r) {
    return r->repetition_guard && r->kind == REQ_CHAT && r->api == API_OPENAI && !r->json_mode;
}

struct answer_loop {
    agent_repetition_detector rep;
    struct reply_code code;
    size_t valid_len; /* bytes of text scanned; always ends on a whole UTF-8 character */
};

static void answer_loop_restart(struct answer_loop *a) {
    a->rep.len = a->rep.unchecked = 0;
}

/* text/len is the whole generated text and added is the size of the newest
 * piece.  excluded marks a piece that is reasoning or tool syntax.  On a hit,
 * valid_len is where the caller may cut: an incomplete trailing UTF-8
 * character is never kept, every complete one is. */
static bool answer_loop_feed(struct answer_loop *a, const char *text, size_t len,
                             size_t added, bool excluded) {
    a->rep.exact_only = true; /* zero-initialized state is valid */
    if (excluded || added > len || a->valid_len > len - added || len - added - a->valid_len > 3) {
        /* Excluded text, or the buffer changed under us: start after it. */
        answer_loop_restart(a);
        a->code = (struct reply_code){0};
        a->valid_len = excluded || added > len ? len : len - added;
        if (excluded || added > len) return false;
    }
    size_t i = a->valid_len, run = i;
    const size_t end = utf8_stream_safe_len(text, i, len, false);
    a->valid_len = end;
    for (; i < end; i++) {
        char c = text[i];
        bool code = reply_code_byte(&a->code, c);
        /* A tilde inside a line cannot open a fence (it is strikethrough). */
        if (c == '~' && !a->code.open && a->code.indent > 3) code = false;
        if (!code && c != '|' && c != '\t') continue;
        if (agent_repetition_detector_feed(&a->rep, text + run, i - run)) return true;
        answer_loop_restart(a);
        run = i + 1;
    }
    return agent_repetition_detector_feed(&a->rep, text + run, end - run);
}
