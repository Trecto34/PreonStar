static bool answer_guard_enabled(const request *r) {
    return r->repetition_guard && r->kind == REQ_CHAT && r->api == API_OPENAI && !r->json_mode;
}

static bool answer_letter(unsigned cp) {
    if (cp < 128) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    return (cp >= 0xc0 && cp <= 0x2af && cp != 0xd7 && cp != 0xf7) ||
           reply_script_of(cp) || reply_other_script(cp);
}

struct answer_rows {
    size_t start, end;
    unsigned number, count;
    bool bullet, blank;
};

/* 일반 공백, 줄바꿈 없는 공백(U+00A0), 전각 공백(U+3000)을 한 칸으로 본다. */
static size_t answer_spaces(const char *s, size_t i, size_t end) {
    while (i < end) {
        if (s[i] == ' ') i++;
        else if (end - i >= 2 && !memcmp(s + i, "\xc2\xa0", 2)) i += 2;
        else if (end - i >= 3 && !memcmp(s + i, "\xe3\x80\x80", 3)) i += 3;
        else break;
    }
    return i;
}

/* 이전 행은 복사하지 않고 이미 생성한 본문에서 위치로 참조한다. */
static bool answer_row(struct answer_rows *r, const char *s, size_t start, size_t end) {
    if (start < end && s[end - 1] == '\r') end--;
    if (end - start > 1024) goto reset;
    size_t i = answer_spaces(s, start, end);
    if (i == end && !r->blank) {
        r->blank = true;
        return false;
    }
    if (i == end || (end - start >= 4 && !memcmp(s + start, "    ", 4))) goto reset;

    unsigned number = 0;
    bool bullet = false;
    if (s[i] >= '0' && s[i] <= '9') {
        size_t first = i;
        while (i < end && s[i] >= '0' && s[i] <= '9') {
            if (i - first == 5) goto reset;
            number = number * 10 + (unsigned)(s[i++] - '0');
        }
        if (!number || i == end) goto reset;
        if (s[i] == '.' || s[i] == ')') i++;
        else if (end - i >= 3 && !memcmp(s + i, "、", 3)) i += 3;
        else goto reset;
    } else if (s[i] == '-' || s[i] == '+' || s[i] == '*') {
        bullet = true;
        i++;
    } else if (end - i >= 3 && !memcmp(s + i, "•", 3)) {
        bullet = true;
        i += 3;
    }
    if (number || bullet) {
        size_t body = answer_spaces(s, i, end);
        if (body == i) goto reset;
        i = body;
    }
    /* 인용과 체크리스트는 건너뛰고 본문 안의 숫자와 단어 경계는 보존한다. */
    size_t body = i, prev = r->start, chars = 0, letters = 0;
    bool same = r->count && bullet == r->bullet &&
                (number ? r->number && number == r->number + 1 : !r->number);
    while (i < end) {
        size_t next = answer_spaces(s, i, end);
        if (next == end) break;
        if (same) {
            size_t p = answer_spaces(s, prev, r->end);
            same = (p != prev) == (next != i);
            prev = p;
        }
        chars += next != i;
        i = next;
        unsigned char c = s[i];
        int width = utf8_expected_len(c);
        if (end - i < (size_t)width) goto reset;
        unsigned cp = width == 1 ? c : c & (0x7fu >> width);
        for (int j = 1; j < width; j++) cp = (cp << 6) | (s[i + j] & 63);
        if (cp == '|' || cp == '\t') goto reset;
        bool letter = answer_letter(cp);
        if ((!chars && !letter) || ++chars > 240) goto reset;
        letters += letter;
        if (same) {
            same = r->end - prev >= (size_t)width && !memcmp(s + i, s + prev, width);
            if (same) prev += width;
        }
        i += width;
    }
    if (chars < 18 || letters < 14) goto reset;
    same = same && prev == r->end;
    *r = (struct answer_rows){body, i, number, same ? r->count + 1 : 1, bullet, false};
    return r->count >= 6;
reset:
    *r = (struct answer_rows){0};
    return false;
}


enum { ANSWER_PERIOD = 512, ANSWER_HASH_BYTES = 48, ANSWER_NUMBER_CHARS = 2 + 1 + 2 + 8 };
struct answer_loop {
    struct reply_code code;
    struct answer_rows rows;
    size_t valid_len, line_start, prose_start, chars, last_letter, last_mark, anchor;
    unsigned previous, same_chars;
    uint32_t hash;
    bool skip_line, pending_number;
    /* 각 글자 끝의 바이트 위치와 같은 해시의 직전 글자까지 거리를 보관한다.
     * 512글자 안에서만 차를 사용하므로 16비트 위치가 순환해도 안전하다. */
    uint16_t last[512], pos[ANSWER_PERIOD], back[ANSWER_PERIOD];
};

/* 대시 또는 화살표와 같은 숫자가 이어진 경우만 허용한다. */
static bool answer_number_unit(const char *s, const char *end) {
    for (int i = 0; i < 2 && s < end && *s == ' '; i++) s++;
    if (end - s < 4 || (memcmp(s, "→", 3) && memcmp(s, "–", 3) && memcmp(s, "—", 3)))
        return false;
    s += 3;
    for (int i = 0; i < 2 && s < end && *s == ' '; i++) s++;
    if (s == end || end - s > 8) return false;
    while (s < end) {
        if (*s < '0' || *s > '9') return false;
        s++;
    }
    return true;
}

/* d는 글자 수이고 원문 비교에 쓰는 period와 run은 바이트 수다. */
static bool answer_matches(struct answer_loop *a, const char *text, size_t end, size_t d, bool digit) {
    const char *p = text + end;
    size_t n = a->chars;
    size_t prev = (n - d) % ANSWER_PERIOD;
    size_t period = (uint16_t)(end - a->pos[prev]);
    bool letter = a->last_letter > n - d;
    size_t run = 0;
    if (n >= 96 && (letter || a->last_mark > n - d)) {
        run = d >= 24 ? 4 * period :
              (uint16_t)(end - a->pos[(n - 96) % ANSWER_PERIOD]);
    }
    /* 짧은 다중 바이트 반복에는 기존 192바이트 기준도 유지한다. */
    if (letter && period <= 256 && d * 6 <= n && end - a->prose_start >= 192) {
        size_t bytes = period < 32 ? 192 : period * 6;
        if (!run || bytes < run) run = bytes;
    }
    if (!run && digit && d <= ANSWER_NUMBER_CHARS && 16 * d <= n &&
        period * 16 <= end - a->prose_start && answer_number_unit(p - period, p) &&
        !memcmp(p - 16 * period, p - 15 * period, 15 * period))
        a->pending_number = true;
    return run > period && run <= end - a->prose_start &&
           !memcmp(p - 4, p - 4 - period, 4) &&
           !memcmp(p - run, p - run + period, run - period);
}

/* 두 기준점은 끝에서 두 주기 안에 있다. 96글자 이상이면서 4회 이상인
 * 반복의 앞 절반(최소 48바이트)은 두 기준점 모두에서 비교할 수 있다.
 * 192바이트 6회 기준은 128바이트, 정수 사슬은 14×4바이트 이상 남는다. */
static bool answer_cycle(struct answer_loop *a, const char *text, size_t start, size_t end, unsigned cp) {
    size_t n = ++a->chars;
    if (n == 1) a->pos[0] = (uint16_t)start;
    /* 16777619의 48제곱을 32비트로 줄인 값으로 맨 앞 바이트를 뺀다. */
    uint32_t hash = n == 1 ? 0 : a->hash;
    for (size_t i = start; i < end; i++) {
        hash = hash * UINT32_C(16777619) + (unsigned char)text[i];
        if (i - a->prose_start >= ANSWER_HASH_BYTES)
            hash -= UINT32_C(3821385409) * (unsigned char)text[i - ANSWER_HASH_BYTES];
    }
    a->hash = hash;
    unsigned slot = n % ANSWER_PERIOD;
    bool is_letter = answer_letter(cp), is_mark = cp == '!' || cp == '?';
    if (is_letter) a->last_letter = n;
    if (is_mark) a->last_mark = n;

    /* 공백과 장식용 구분자까지 색인하면 같은 후보만 수백 번 조사한다.
     * 한 주기 안의 마지막 유효 문자를 기준으로 이전 주기의 같은 위치를 찾는다.
     * 연결은 기준점에서만 쓰므로 마지막 기준점 이전 한 주기만 보관하면 된다. */
    bool digit = cp >= '0' && cp <= '9';
    /* 다음 조각에서 같은 숫자가 더 긴 값으로 이어지는지 먼저 확인한다. */
    bool separator = cp == 0x2192 || cp == 0x2013 || cp == 0x2014;
    if (a->pending_number && (separator || cp == ' ' || cp == '\n' || cp == '\r')) return true;
    a->pending_number = false;
    /* 같은 글자가 긴 구간은 첫 위치만 색인한다. 한 글자만으로 이뤄진
     * 주기는 아래에서 직접 세므로 같은 해시의 긴 연결을 만들지 않는다. */
    a->same_chars = n > 1 && cp == a->previous ? a->same_chars + 1 : 1;
    a->previous = cp;
    if (a->same_chars > 1) {
        if (is_letter && a->same_chars >= (cp >= 0x10000 ? 48u : cp >= 0x800 ? 64u : 96u))
            return true;
        if (is_mark && a->same_chars >= 96) return true;
    } else if (end - a->prose_start >= ANSWER_HASH_BYTES &&
               (separator || is_letter || is_mark)) {
        unsigned h = (hash * UINT32_C(2654435761)) >> 23;
        unsigned gap = (uint16_t)(n - a->last[h]);
        a->anchor = n;
        a->back[slot] = gap <= ANSWER_PERIOD ? gap : 0;
        a->last[h] = (uint16_t)n;
    }
    size_t max = n / 4 < ANSWER_PERIOD ? n / 4 : ANSWER_PERIOD;
    if ((n < 96 && end - a->prose_start < 192) ||
        (a->last_letter + max <= n && a->last_mark + max <= n)) {
        max = digit ? n / 16 : 0;
        if (max > ANSWER_NUMBER_CHARS) max = ANSWER_NUMBER_CHARS;
    }
    if (n - a->anchor < max) {
        size_t d = 0;
        for (;;) {
            unsigned step = a->back[(a->anchor - d) % ANSWER_PERIOD];
            if (!step || step > max - d) break;
            d += step;
            if (answer_matches(a, text, end, d, digit)) return true;
        }
    }
    a->pos[slot] = (uint16_t)end;
    return false;
}

static bool answer_loop_feed(struct answer_loop *a, const char *text, size_t len,
                             size_t added, bool excluded) {
    if (excluded || added > len || a->valid_len > len - added || len - added - a->valid_len > 3) {
        a->code = (struct reply_code){0};
        a->rows = (struct answer_rows){0};
        a->valid_len = a->line_start = a->prose_start =
            excluded || added > len ? len : len - added;
        a->chars = a->last_letter = a->last_mark = a->anchor = 0;
        a->skip_line = a->pending_number = false;
        if (excluded || added > len) return false;
    }
    /* 미완성 UTF-8 꼬리는 다음 토큰과 합쳐 한 번만 읽는다. */
    size_t i = a->valid_len;
    a->valid_len = utf8_stream_safe_len(text, i, len, false);
    while (i < a->valid_len) {
        size_t start = i;
        unsigned char c = text[i++];
        unsigned cp = c;
        bool invalid = c >= 0x80 && (c < 0xc2 || c > 0xf4);
        if (c >= 0xc2 && c <= 0xf4) {
            int width = utf8_expected_len(c);
            cp &= 0x7fu >> width;
            for (int j = 1; j < width && i < a->valid_len &&
                 ((unsigned char)text[i] & 0xc0) == 0x80; j++)
                cp = (cp << 6) | (text[i++] & 63);
            invalid = i - start != (size_t)width || (width == 3 && cp < 0x800) ||
                      (width == 4 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) ||
                      cp > 0x10ffff;
        }
        bool code = reply_code_byte(&a->code, (char)c);
        /* 줄 중간의 물결표는 코드 펜스를 열 수 없다. */
        if (c == '~' && !a->code.open && a->code.indent > 3) code = false;
        if (code || invalid || c == '|' || c == '\t') {
            a->chars = a->last_letter = a->last_mark = a->anchor = 0;
            a->prose_start = i;
            a->pending_number = false;
            a->skip_line = true;
            a->rows = (struct answer_rows){0};
        } else if (answer_cycle(a, text, start, i, cp)) {
            return true;
        }
        if (c == '\n') {
            if (!a->skip_line && answer_row(&a->rows, text, a->line_start, start)) return true;
            a->line_start = i;
            a->skip_line = false;
        }
    }
    return false;
}
