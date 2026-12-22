/* Fuzz harness for Qwen native <tool_call><function=...><parameter=...>...</parameter></function></tool_call>
 * parser, streaming decode tracker, OpenAI streaming framing, and escape logic
 * matching src/p36_tool_text.h, src/server/server_06_json_escape.inc,
 * src/server/server_07_context_length_error_param.inc, and
 * src/server/server_08_qwen_tool_decode_tracker_upd.inc. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/p36_tool_text.h"

#define P36_TOOL_CALLS_START "<tool_call>"
#define P36_TOOL_CALLS_END "</tool_call>"
#define P36_INVOKE_START "<function="
#define P36_INVOKE_END "</function>"
#define P36_PARAM_START "<parameter="
#define P36_PARAM_END "</parameter>"
#define JSON_MAX_NESTING 256
#define TOOL_FUZZ_MAX_BYTES (256u * 1024u)

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} buf;

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) abort();
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *r = realloc(p, n ? n : 1);
    if (!r) abort();
    return r;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static char *xstrndup(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    if (n) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static void buf_reserve(buf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1) abort();
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) {
            cap = need;
            break;
        }
        cap *= 2;
    }
    b->ptr = xrealloc(b->ptr, cap);
    b->cap = cap;
}

static void buf_append(buf *b, const void *p, size_t n) {
    buf_reserve(b, n);
    if (n) memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void buf_putc(buf *b, char c) {
    buf_append(b, &c, 1);
}

static void buf_puts(buf *b, const char *s) {
    buf_append(b, s, strlen(s));
}

static void buf_printf(buf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        abort();
    }
    buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static char *buf_take(buf *b) {
    if (!b->ptr) return xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static void buf_free(buf *b) {
    free(b->ptr);
    memset(b, 0, sizeof(*b));
}

static void json_ws(const char **p) {
    while (**p && isspace((unsigned char)**p)) (*p)++;
}

static bool json_lit(const char **p, const char *lit) {
    size_t n = strlen(lit);
    if (strncmp(*p, lit, n) != 0) return false;
    *p += n;
    return true;
}

static int json_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}

static void utf8_put(buf *b, uint32_t cp) {
    if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) cp = 0xfffd;
    if (cp <= 0x7f) {
        buf_putc(b, (char)cp);
    } else if (cp <= 0x7ff) {
        buf_putc(b, (char)(0xc0 | (cp >> 6)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        buf_putc(b, (char)(0xe0 | (cp >> 12)));
        buf_putc(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    } else {
        buf_putc(b, (char)(0xf0 | (cp >> 18)));
        buf_putc(b, (char)(0x80 | ((cp >> 12) & 0x3f)));
        buf_putc(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        buf_putc(b, (char)(0x80 | (cp & 0x3f)));
    }
}

static bool json_u16(const char **p, uint32_t *out) {
    if ((*p)[0] != '\\' || (*p)[1] != 'u') return false;
    uint32_t cp = 0;
    for (int i = 0; i < 4; i++) {
        int h = json_hex((*p)[2 + i]);
        if (h < 0) return false;
        cp = (cp << 4) | (uint32_t)h;
    }
    *p += 6;
    *out = cp;
    return true;
}

static bool json_string(const char **p, char **out) {
    *out = NULL;
    json_ws(p);
    if (**p != '"') return false;
    (*p)++;
    buf b = {0};
    while (**p && **p != '"') {
        unsigned char c = (unsigned char)*(*p)++;
        if (c != '\\') {
            buf_putc(&b, (char)c);
            continue;
        }
        if (!**p) goto fail;
        c = (unsigned char)*(*p)++;
        switch (c) {
        case '"': buf_putc(&b, '"'); break;
        case '\\': buf_putc(&b, '\\'); break;
        case '/': buf_putc(&b, '/'); break;
        case 'b': buf_putc(&b, '\b'); break;
        case 'f': buf_putc(&b, '\f'); break;
        case 'n': buf_putc(&b, '\n'); break;
        case 'r': buf_putc(&b, '\r'); break;
        case 't': buf_putc(&b, '\t'); break;
        case 'u': {
            *p -= 2;
            uint32_t cp = 0, lo = 0;
            if (!json_u16(p, &cp)) goto fail;
            if (cp >= 0xd800 && cp <= 0xdbff) {
                const char *low_start = *p;
                if (json_u16(p, &lo) && lo >= 0xdc00 && lo <= 0xdfff) {
                    cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                } else {
                    *p = low_start;
                    cp = 0xfffd;
                }
            }
            utf8_put(&b, cp);
            break;
        }
        default:
            goto fail;
        }
    }
    if (**p != '"') goto fail;
    (*p)++;
    *out = buf_take(&b);
    return true;
fail:
    buf_free(&b);
    return false;
}

static bool json_number(const char **p, double *out) {
    json_ws(p);
    char *end = NULL;
    double v = strtod(*p, &end);
    if (end == *p || !isfinite(v)) return false;
    *p = end;
    *out = v;
    return true;
}

static bool json_skip_value_depth(const char **p, int depth);

static bool json_skip_array_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        return true;
    }
    for (;;) {
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool json_skip_object_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        free(key);
        json_ws(p);
        if (**p != ':') return false;
        (*p)++;
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool json_skip_value_depth(const char **p, int depth) {
    json_ws(p);
    if (**p == '"') {
        char *s = NULL;
        bool ok = json_string(p, &s);
        free(s);
        return ok;
    }
    if (**p == '{') return json_skip_object_depth(p, depth);
    if (**p == '[') return json_skip_array_depth(p, depth);
    if (json_lit(p, "true") || json_lit(p, "false") || json_lit(p, "null")) return true;
    double v = 0.0;
    return json_number(p, &v);
}

static bool json_skip_value(const char **p) {
    return json_skip_value_depth(p, 0);
}

static bool json_string_replace(const char **p, char **dst) {
    char *s = NULL;
    if (!json_string(p, &s)) return false;
    free(*dst);
    *dst = s;
    return true;
}

static bool json_raw_value_replace(const char **p, char **dst) {
    json_ws(p);
    const char *start = *p;
    if (!json_skip_value(p)) return false;
    size_t n = (size_t)(*p - start);
    char *s = xstrndup(start, n);
    free(*dst);
    *dst = s;
    return true;
}

static void json_escape_fragment_n(buf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            buf_putc(b, '\\');
            buf_putc(b, (char)c);
        } else if (c == '\n') {
            buf_puts(b, "\\n");
        } else if (c == '\r') {
            buf_puts(b, "\\r");
        } else if (c == '\t') {
            buf_puts(b, "\\t");
        } else if (c < 0x20) {
            buf_printf(b, "\\u%04x", (unsigned)c);
        } else {
            buf_putc(b, (char)c);
        }
    }
}

static void json_escape(buf *b, const char *s) {
    buf_putc(b, '"');
    json_escape_fragment_n(b, s, strlen(s));
    buf_putc(b, '"');
}

static char *json_minify_raw_value(const char *json) {
    const char *p = json ? json : "null";
    json_ws(&p);
    const char *start = p;
    if (!json_skip_value(&p)) return xstrdup(json ? json : "null");
    const char *end = p;

    buf b = {0};
    bool in_string = false;
    bool escape = false;
    for (const char *s = start; s < end; s++) {
        unsigned char c = (unsigned char)*s;
        if (in_string) {
            buf_putc(&b, (char)c);
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
            buf_putc(&b, (char)c);
        } else if (!isspace(c)) {
            buf_putc(&b, (char)c);
        }
    }
    return buf_take(&b);
}

static bool json_raw_value_is_complete(const char *json) {
    const char *p = json ? json : "";
    json_ws(&p);
    if (!json_skip_value(&p)) return false;
    json_ws(&p);
    return *p == '\0';
}

typedef struct {
    char *id;
    char *name;
    char *arguments;
} tool_call;

typedef struct {
    tool_call *v;
    int len;
    int cap;
    char *raw_tool_text;
} tool_calls;

typedef struct {
    const char *name;
    const char *const *prop;
    const bool *is_string;
    int len;
} tool_schema_order;

typedef struct {
    const tool_schema_order *v;
    int len;
} tool_schema_orders;

static void tool_call_free(tool_call *tc) {
    free(tc->id);
    free(tc->name);
    free(tc->arguments);
    memset(tc, 0, sizeof(*tc));
}

static void tool_calls_free(tool_calls *calls) {
    for (int i = 0; i < calls->len; i++) tool_call_free(&calls->v[i]);
    free(calls->raw_tool_text);
    free(calls->v);
    memset(calls, 0, sizeof(*calls));
}

static void tool_calls_push(tool_calls *calls, tool_call tc) {
    if (calls->len == calls->cap) {
        calls->cap = calls->cap ? calls->cap * 2 : 4;
        calls->v = xrealloc(calls->v, (size_t)calls->cap * sizeof(calls->v[0]));
    }
    calls->v[calls->len++] = tc;
}

static bool tool_schema_param_is_string(const tool_schema_orders *orders,
                                        const char *fn_name,
                                        const char *param_name) {
    if (!orders || !fn_name || !param_name) return false;
    for (int oi = 0; oi < orders->len; oi++) {
        const tool_schema_order *order = &orders->v[oi];
        if (!order->name || strcmp(order->name, fn_name) != 0 || !order->is_string) continue;
        for (int i = 0; i < order->len; i++) {
            if (order->prop[i] && strcmp(order->prop[i], param_name) == 0)
                return order->is_string[i];
        }
    }
    return false;
}

static bool parse_function_call(const char **p, tool_call *tc) {
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        if (!strcmp(key, "name")) {
            if (!json_string_replace(p, &tc->name)) {
                free(key);
                return false;
            }
        } else if (!strcmp(key, "arguments") || !strcmp(key, "args")) {
            json_ws(p);
            if (**p == '"') {
                if (!json_string_replace(p, &tc->arguments)) {
                    free(key);
                    return false;
                }
            } else if (!json_raw_value_replace(p, &tc->arguments)) {
                free(key);
                return false;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            return false;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

static bool parse_json_tool_call(const char **p, tool_call *tc) {
    if (!parse_function_call(p, tc)) {
        tool_call_free(tc);
        return false;
    }
    if (!tc->name || !tc->name[0]) {
        tool_call_free(tc);
        return false;
    }
    if (!tc->arguments || !tc->arguments[0]) {
        free(tc->arguments);
        tc->arguments = xstrdup("{}");
    } else {
        char *minified = json_minify_raw_value(tc->arguments);
        free(tc->arguments);
        tc->arguments = minified;
    }
    return true;
}

static bool raw_full_lit(const char *raw, size_t raw_len, size_t pos, const char *lit) {
    size_t n = strlen(lit);
    return pos <= raw_len && raw_len - pos >= n && !memcmp(raw + pos, lit, n);
}

static bool raw_partial_lit(const char *raw, size_t raw_len, size_t pos, const char *lit) {
    size_t n = strlen(lit);
    if (pos > raw_len || raw_len - pos >= n) return false;
    return !memcmp(raw + pos, lit, raw_len - pos);
}

static bool raw_partial_any(const char *raw, size_t raw_len, size_t pos,
                            const char *a, const char *b) {
    return raw_partial_lit(raw, raw_len, pos, a) || raw_partial_lit(raw, raw_len, pos, b);
}

static const char *find_lit_bounded(const char *s, size_t n, const char *lit) {
    size_t m = strlen(lit);
    if (m == 0) return s;
    if (n < m) return NULL;
    for (size_t i = 0; i <= n - m; i++) {
        if (!memcmp(s + i, lit, m)) return s + i;
    }
    return NULL;
}

static size_t raw_skip_ascii_ws(const char *raw, size_t raw_len, size_t pos) {
    while (pos < raw_len && isspace((unsigned char)raw[pos])) pos++;
    return pos;
}

static const char *find_any_tool_start(const char *s) {
    return s ? strstr(s, P36_TOOL_CALLS_START) : NULL;
}

static const char *find_any_tool_end(const char *s) {
    return s ? strstr(s, P36_TOOL_CALLS_END) : NULL;
}

static size_t trim_tool_separator_ws(const char *raw, size_t start, size_t limit) {
    while (limit > start && isspace((unsigned char)raw[limit - 1])) limit--;
    return limit;
}

static char *qwen_tool_tag_value(const char *tag, const char *prefix) {
    size_t prefix_len = strlen(prefix);
    size_t tag_len = strlen(tag);
    if (tag_len <= prefix_len || strncmp(tag, prefix, prefix_len) != 0 ||
        tag[tag_len - 1] != '>') return NULL;
    size_t len = tag_len - prefix_len - 1;
    while (len && isspace((unsigned char)tag[prefix_len + len - 1])) len--;
    return len ? xstrndup(tag + prefix_len, len) : NULL;
}

static bool qwen_tool_read_tag(const char *raw, size_t raw_len, size_t pos,
                               char **tag_out, size_t *after_out) {
    if (!raw || pos >= raw_len) return false;
    const char *tag_end = memchr(raw + pos, '>', raw_len - pos);
    if (!tag_end) return false;
    *tag_out = xstrndup(raw + pos, (size_t)(tag_end - (raw + pos) + 1));
    *after_out = (size_t)(tag_end - raw) + 1;
    return true;
}

static const char *find_tool_structural_text(const char *s, const char *needle, bool last) {
    const char *found = NULL;
    if (!s) return NULL;
    while (*s) {
        if (!strncmp(s, needle, strlen(needle))) {
            found = s;
            if (!last) return found;
        }
        if (!strncmp(s, P36_PARAM_START, strlen(P36_PARAM_START))) {
            const char *tag = strchr(s, '>');
            const char *end = tag ? strstr(tag + 1, P36_PARAM_END) : NULL;
            if (!end) {
                s++;
                continue;
            }
            s = end + strlen(P36_PARAM_END);
        } else if (!strncmp(s, P36_TOOL_CALLS_START, strlen(P36_TOOL_CALLS_START))) {
            const char *p = s + strlen(P36_TOOL_CALLS_START);
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == '{' && json_skip_value(&p)) s = p;
            else s++;
        } else {
            s++;
        }
    }
    return found;
}

static void split_reasoning_content(const char *text, size_t n,
                                    char **content_out, char **reasoning_out) {
    char *s = xstrndup(text ? text : "", n);
    char *body = s;
    if (!strncmp(body, "<think>", 7)) body += 7;

    char *think_end = (char *)find_tool_structural_text(body, "</think>", false);
    if (think_end) {
        *think_end = '\0';
        *reasoning_out = xstrdup(body);
        const char *c = think_end + 8;
        while (*c == '\n') c++;
        *content_out = xstrdup(c);
    } else {
        *reasoning_out = NULL;
        *content_out = xstrdup(s);
    }
    free(s);
}

static void unterminated_reasoning(const char *text,
                                   char **content_out, char **reasoning_out) {
    const char *body = text ? text : "";
    if (!strncmp(body, "<think>", 7)) body += 7;
    *reasoning_out = xstrdup(body);
    *content_out = xstrdup("");
}

static void unterminated_reasoning_before_tool(const char *text, size_t prefix_len,
                                               char **content_out, char **reasoning_out) {
    const char *body = text ? text : "";
    size_t body_len = strlen(body);
    if (prefix_len > body_len) prefix_len = body_len;
    if (prefix_len >= 7 && !strncmp(body, "<think>", 7)) {
        body += 7;
        prefix_len -= 7;
    }
    *reasoning_out = xstrndup(body, prefix_len);
    *content_out = xstrdup("");
}

static void qwen_tool_append_json_value(buf *out, const char *value, size_t len,
                                        bool force_string) {
    if (len && value[0] == '\n') {
        value++;
        len--;
    }
    if (len && value[len - 1] == '\n') len--;
    char *raw = xstrndup(value, len);
    p36_tool_text_unescape(raw, P36_PARAM_END);
    if (!force_string && json_raw_value_is_complete(raw)) {
        char *minified = json_minify_raw_value(raw);
        buf_puts(out, minified);
        free(minified);
    } else {
        json_escape(out, raw);
    }
    free(raw);
}

static bool parse_generated_message_with_orders(const char *text, bool thinking,
                                                const tool_schema_orders *orders,
                                                char **content_out,
                                                char **reasoning_out,
                                                tool_calls *calls) {
    text = text ? text : "";
    size_t raw_len = strlen(text);
    const char *tool_search = text;
    bool recovered_unclosed_tool = false;
    if (thinking) {
        const char *think_end = find_tool_structural_text(text, "</think>", true);
        if (!think_end) {
            const char *candidate = find_any_tool_start(text);
            if (!candidate || !find_any_tool_end(candidate)) {
                unterminated_reasoning(text, content_out, reasoning_out);
                return true;
            }
            tool_search = candidate;
            recovered_unclosed_tool = true;
        } else {
            tool_search = think_end + strlen("</think>");
        }
    }
    const char *start = strstr(tool_search, P36_TOOL_CALLS_START);
    if (!start) {
        split_reasoning_content(text, raw_len, content_out, reasoning_out);
        return true;
    }

    size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(start - text));
    size_t pos = (size_t)(start - text);
    size_t raw_end = pos;
    while (pos < raw_len && raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_START)) {
        pos += strlen(P36_TOOL_CALLS_START);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (pos < raw_len && text[pos] == '{') {
            const char *p = text + pos;
            tool_call tc = {0};
            if (!parse_json_tool_call(&p, &tc)) return false;
            pos = raw_skip_ascii_ws(text, raw_len, (size_t)(p - text));
            if (!raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_END)) {
                tool_call_free(&tc);
                return false;
            }
            pos += strlen(P36_TOOL_CALLS_END);
            raw_end = pos;
            tool_calls_push(calls, tc);
            pos = raw_skip_ascii_ws(text, raw_len, pos);
            continue;
        }
        if (!raw_full_lit(text, raw_len, pos, P36_INVOKE_START)) return false;

        char *tag = NULL;
        size_t after = 0;
        if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) return false;
        tool_call tc = {0};
        tc.name = qwen_tool_tag_value(tag, P36_INVOKE_START);
        free(tag);
        if (!tc.name) return false;
        pos = after;

        buf args = {0};
        buf_putc(&args, '{');
        bool wrote = false;
        for (;;) {
            pos = raw_skip_ascii_ws(text, raw_len, pos);
            if (raw_full_lit(text, raw_len, pos, P36_INVOKE_END)) break;
            if (!raw_full_lit(text, raw_len, pos, P36_PARAM_START)) goto bad_call;
            tag = NULL;
            if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) goto bad_call;
            char *name = qwen_tool_tag_value(tag, P36_PARAM_START);
            free(tag);
            if (!name) goto bad_call;
            const char *end = find_lit_bounded(text + after, raw_len - after, P36_PARAM_END);
            if (!end) {
                free(name);
                goto bad_call;
            }
            if (wrote) buf_putc(&args, ',');
            json_escape(&args, name);
            buf_putc(&args, ':');
            qwen_tool_append_json_value(&args, text + after,
                                        (size_t)(end - (text + after)),
                                        tool_schema_param_is_string(orders, tc.name, name));
            free(name);
            wrote = true;
            pos = (size_t)(end - text) + strlen(P36_PARAM_END);
        }
        buf_putc(&args, '}');
        tc.arguments = buf_take(&args);
        pos += strlen(P36_INVOKE_END);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (!raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_END)) goto bad_call;
        pos += strlen(P36_TOOL_CALLS_END);
        raw_end = pos;
        tool_calls_push(calls, tc);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        continue;

bad_call:
        buf_free(&args);
        tool_call_free(&tc);
        return false;
    }

    if (calls->len == 0) return false;
    if (pos < raw_len) return false;
    calls->raw_tool_text = xstrndup(start, raw_end - (size_t)(start - text));
    if (recovered_unclosed_tool) {
        unterminated_reasoning_before_tool(text, content_len, content_out, reasoning_out);
    } else {
        split_reasoning_content(text, content_len, content_out, reasoning_out);
    }
    return true;
}

static bool recover_truncated_tool_with_orders(const char *text, bool thinking,
                                               const tool_schema_orders *orders,
                                               char **content_out, char **reasoning_out,
                                               tool_calls *calls, bool *tail_was_partial) {
    const char *think_end = thinking ? find_tool_structural_text(text, "</think>", true) : NULL;
    if (thinking && !think_end) return false;
    const char *first = find_any_tool_start(think_end ? think_end + 8 : text);
    if (!first) return false;

    size_t best_end = 0;
    for (const char *e = find_any_tool_end(first); e; e = find_any_tool_end(e + 1)) {
        size_t end = (size_t)(e - text) + strlen(P36_TOOL_CALLS_END);
        char *sub = xstrndup(first, end - (size_t)(first - text));
        tool_calls tmp = {0};
        char *c = NULL, *r = NULL;
        bool ok = parse_generated_message_with_orders(sub, false, orders, &c, &r, &tmp) && tmp.len > 0;
        free(sub);
        free(c);
        free(r);
        if (ok) {
            best_end = end;
            tool_calls_free(calls);
            *calls = tmp;
        } else {
            tool_calls_free(&tmp);
        }
    }
    if (!best_end && find_any_tool_end(first)) return false;

    const char *tail = text + best_end;
    if (best_end) {
        while (*tail && isspace((unsigned char)*tail)) tail++;
        if (!*tail) {
            tool_calls_free(calls);
            return false;
        }
    }
    *tail_was_partial = !best_end || find_any_tool_start(tail) != NULL;
    size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(first - text));
    split_reasoning_content(text, content_len, content_out, reasoning_out);
    return true;
}

static bool toolfix_valid_json(const char *s) {
    return json_raw_value_is_complete(s) && s && *s;
}

static void toolfix_put_ctl(buf *o, unsigned char d) {
    if (d == '\n') buf_puts(o, "\\n");
    else if (d == '\r') buf_puts(o, "\\r");
    else if (d == '\t') buf_puts(o, "\\t");
    else buf_printf(o, "\\u%04x", (unsigned)d);
}

static char *toolfix_repair_json(const char *s) {
    if (!s) return NULL;
    buf o = {0};
    const char *p = s;
    bool bad = false;
    while (*p && !bad) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            buf_putc(&o, '"');
            p++;
            while (*p && *p != '"') {
                unsigned char d = (unsigned char)*p;
                if (d == '\\' && p[1]) {
                    buf_putc(&o, '\\');
                    buf_putc(&o, p[1]);
                    p += 2;
                    continue;
                }
                if (d < 0x20) toolfix_put_ctl(&o, d);
                else buf_putc(&o, (char)d);
                p++;
            }
            if (!*p) {
                bad = true;
                break;
            }
            buf_putc(&o, '"');
            p++;
        } else if (c == '\'') {
            buf_putc(&o, '"');
            p++;
            while (*p && *p != '\'') {
                unsigned char d = (unsigned char)*p;
                if (d == '\\' && p[1]) {
                    char e = p[1];
                    p += 2;
                    if (e == '\'') buf_putc(&o, '\'');
                    else if (e == '"') buf_puts(&o, "\\\"");
                    else if (e == '\\' || e == 'n' || e == 'r' || e == 't' ||
                             e == 'b' || e == 'f' || e == '/') {
                        buf_putc(&o, '\\');
                        buf_putc(&o, e);
                    } else if (e == 'u') buf_puts(&o, "\\u");
                    else if (e == 'x' && isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1])) {
                        buf_puts(&o, "\\u00");
                        buf_putc(&o, p[0]);
                        buf_putc(&o, p[1]);
                        p += 2;
                    } else {
                        buf_puts(&o, "\\\\");
                        buf_putc(&o, e);
                    }
                    continue;
                }
                if (d == '"') buf_puts(&o, "\\\"");
                else if (d < 0x20) toolfix_put_ctl(&o, d);
                else buf_putc(&o, (char)d);
                p++;
            }
            if (!*p) {
                bad = true;
                break;
            }
            buf_putc(&o, '"');
            p++;
        } else if (isalpha(c) || c == '_') {
            const char *q = p;
            while (isalnum((unsigned char)*q) || *q == '_') q++;
            size_t n = (size_t)(q - p);
            if (n == 4 && !strncmp(p, "True", 4)) buf_puts(&o, "true");
            else if (n == 5 && !strncmp(p, "False", 5)) buf_puts(&o, "false");
            else if (n == 4 && !strncmp(p, "None", 4)) buf_puts(&o, "null");
            else buf_append(&o, p, n);
            p = q;
        } else if (c == ',') {
            const char *q = p + 1;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q != '}' && *q != ']') buf_putc(&o, ',');
            p++;
        } else {
            buf_putc(&o, (char)c);
            p++;
        }
    }
    char *out = bad ? NULL : buf_take(&o);
    if (bad) buf_free(&o);
    if (out && !toolfix_valid_json(out)) {
        free(out);
        out = NULL;
    }
    return out;
}

static bool toolfix_name_ok(const char *s, size_t n) {
    if (!n) return false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '_' || c == '.' || c == ':' || c == '-')) return false;
    }
    return true;
}

static char *toolfix_read_name(const char *text, size_t len, size_t pos, size_t *after) {
    size_t i = pos;
    while (i < len && text[i] != '>' && text[i] != '<' && text[i] != '\n') i++;
    if (i >= len || text[i] != '>') return NULL;
    size_t e = i;
    while (e > pos && isspace((unsigned char)text[e - 1])) e--;
    if (!toolfix_name_ok(text + pos, e - pos)) return NULL;
    *after = i + 1;
    return xstrndup(text + pos, e - pos);
}

static void toolfix_append_value(buf *out, const char *value, size_t len,
                                 bool force_string, bool *argfix) {
    if (len && value[0] == '\n') { value++; len--; }
    if (len && value[len - 1] == '\n') len--;
    char *raw = xstrndup(value, len);
    p36_tool_text_unescape(raw, P36_PARAM_END);
    if (!force_string && json_raw_value_is_complete(raw)) {
        char *minified = json_minify_raw_value(raw);
        buf_puts(out, minified);
        free(minified);
        free(raw);
        return;
    }
    if (!force_string) {
        const char *t = raw;
        while (*t && isspace((unsigned char)*t)) t++;
        size_t tl = strlen(t);
        while (tl && isspace((unsigned char)t[tl - 1])) tl--;
        bool lit = (tl == 4 && (!strncmp(t, "True", 4) || !strncmp(t, "None", 4))) ||
                   (tl == 5 && !strncmp(t, "False", 5));
        if (lit || *t == '{' || *t == '[') {
            char *fixed = toolfix_repair_json(raw);
            if (fixed) {
                char *minified = json_minify_raw_value(fixed);
                buf_puts(out, minified);
                free(minified);
                free(fixed);
                free(raw);
                *argfix = true;
                return;
            }
        }
    }
    json_escape(out, raw);
    free(raw);
}

static bool toolfix_parse_function(const char *text, size_t len, size_t pos,
                                   const tool_schema_orders *orders,
                                   tool_call *tc, size_t *end, bool *argfix) {
    size_t after = 0;
    char *name = toolfix_read_name(text, len, pos + strlen(P36_INVOKE_START), &after);
    if (!name) return false;
    tc->name = name;
    pos = after;
    buf args = {0};
    buf_putc(&args, '{');
    bool wrote = false;
    for (;;) {
        pos = raw_skip_ascii_ws(text, len, pos);
        if (raw_full_lit(text, len, pos, P36_INVOKE_END)) {
            pos += strlen(P36_INVOKE_END);
            break;
        }
        if (raw_full_lit(text, len, pos, P36_TOOL_CALLS_END) || pos >= len) {
            if (!wrote) goto bad;
            break;
        }
        if (!raw_full_lit(text, len, pos, P36_PARAM_START)) goto bad;
        char *pname = toolfix_read_name(text, len, pos + strlen(P36_PARAM_START), &after);
        if (!pname) goto bad;
        const char *pend = find_lit_bounded(text + after, len - after, P36_PARAM_END);
        if (!pend) {
            free(pname);
            goto bad;
        }
        if (wrote) buf_putc(&args, ',');
        json_escape(&args, pname);
        buf_putc(&args, ':');
        toolfix_append_value(&args, text + after, (size_t)(pend - (text + after)),
                             tool_schema_param_is_string(orders, name, pname), argfix);
        free(pname);
        wrote = true;
        pos = (size_t)(pend - text) + strlen(P36_PARAM_END);
    }
    buf_putc(&args, '}');
    tc->arguments = buf_take(&args);
    *end = pos;
    return true;
bad:
    buf_free(&args);
    return false;
}

static bool toolfix_parse_json_body(const char *text, size_t len, size_t pos,
                                    tool_call *tc, size_t *end, bool *argfix) {
    const char *close = find_lit_bounded(text + pos, len - pos, P36_TOOL_CALLS_END);
    if (!close) return false;
    char *body = xstrndup(text + pos, (size_t)(close - (text + pos)));
    char *fixed = NULL;
    const char *src = body;
    if (!toolfix_valid_json(body)) {
        fixed = toolfix_repair_json(body);
        if (!fixed) {
            free(body);
            return false;
        }
        src = fixed;
        *argfix = true;
    }
    const char *p = src;
    bool ok = parse_json_tool_call(&p, tc);
    free(body);
    free(fixed);
    if (!ok) return false;
    *end = (size_t)(close - text) + strlen(P36_TOOL_CALLS_END);
    return true;
}

static int toolfix_recover_blocks(const char *body, const tool_schema_orders *orders,
                                  tool_calls *calls, buf *residue, buf *fixed_flags) {
    size_t len = strlen(body);
    size_t pos = 0;
    while (pos < len) {
        const char *tc_at = find_lit_bounded(body + pos, len - pos, P36_TOOL_CALLS_START);
        const char *fn_at = find_lit_bounded(body + pos, len - pos, P36_INVOKE_START);
        const char *at = tc_at && fn_at ? (tc_at < fn_at ? tc_at : fn_at) : (tc_at ? tc_at : fn_at);
        if (!at) break;
        size_t apos = (size_t)(at - body);
        buf_append(residue, body + pos, apos - pos);
        tool_call tc = {0};
        size_t end = 0;
        bool argfix = false, ok = false;
        if (at == tc_at) {
            size_t q = raw_skip_ascii_ws(body, len, apos + strlen(P36_TOOL_CALLS_START));
            if (raw_full_lit(body, len, q, P36_INVOKE_START)) {
                ok = toolfix_parse_function(body, len, q, orders, &tc, &end, &argfix);
                if (ok) {
                    end = raw_skip_ascii_ws(body, len, end);
                    if (raw_full_lit(body, len, end, P36_TOOL_CALLS_END)) end += strlen(P36_TOOL_CALLS_END);
                }
            } else if (q < len && body[q] == '{') {
                ok = toolfix_parse_json_body(body, len, q, &tc, &end, &argfix);
            }
        } else {
            ok = toolfix_parse_function(body, len, apos, orders, &tc, &end, &argfix);
        }
        if (ok && tc.name && tc.name[0]) {
            if (!tc.arguments || !tc.arguments[0]) {
                free(tc.arguments);
                tc.arguments = xstrdup("{}");
            }
            tool_calls_push(calls, tc);
            buf_putc(fixed_flags, argfix ? 1 : 0);
            pos = end;
        } else {
            tool_call_free(&tc);
            buf_putc(residue, '<');
            pos = apos + 1;
        }
    }
    if (pos < len) buf_append(residue, body + pos, len - pos);
    return calls->len;
}

typedef enum {
    QWEN_TOOL_DECODE_OUTSIDE,
    QWEN_TOOL_DECODE_STRUCTURAL,
    QWEN_TOOL_DECODE_PAYLOAD,
} qwen_tool_decode_state;

typedef enum {
    QWEN_TOOL_TRACK_SEARCH,
    QWEN_TOOL_TRACK_STRUCTURAL,
    QWEN_TOOL_TRACK_PAYLOAD,
    QWEN_TOOL_TRACK_DONE,
} qwen_tool_track_mode;

typedef struct {
    const char *tool_calls_start;
    const char *tool_calls_end;
    const char *invoke_start;
    const char *invoke_end;
    const char *param_start;
    const char *param_end;
} qwen_tool_syntax;

static const qwen_tool_syntax qwen_tool_syntaxes[] = {
    {
        P36_TOOL_CALLS_START, P36_TOOL_CALLS_END,
        P36_INVOKE_START, P36_INVOKE_END,
        P36_PARAM_START, P36_PARAM_END,
    },
};

typedef struct {
    qwen_tool_track_mode mode;
    qwen_tool_decode_state decode;
    const qwen_tool_syntax *syn;
    size_t pos;
} qwen_tool_decode_tracker;

static void qwen_tool_decode_tracker_init(qwen_tool_decode_tracker *dt) {
    memset(dt, 0, sizeof(*dt));
    dt->mode = QWEN_TOOL_TRACK_SEARCH;
    dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
}

static size_t qwen_tool_max_tool_start_len(void) {
    size_t max = 0;
    for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++) {
        size_t n = strlen(qwen_tool_syntaxes[i].tool_calls_start);
        if (n > max) max = n;
    }
    return max;
}

static bool qwen_tool_find_tool_start(const char *raw, size_t raw_len,
                                      size_t *pos_out,
                                      const qwen_tool_syntax **syn_out) {
    const char *best = NULL;
    const qwen_tool_syntax *best_syn = NULL;
    for (size_t i = 0; i < sizeof(qwen_tool_syntaxes) / sizeof(qwen_tool_syntaxes[0]); i++) {
        const char *p = find_lit_bounded(raw, raw_len, qwen_tool_syntaxes[i].tool_calls_start);
        if (p && (!best || p < best)) {
            best = p;
            best_syn = &qwen_tool_syntaxes[i];
        }
    }
    if (!best) return false;
    *pos_out = (size_t)(best - raw) + strlen(best_syn->tool_calls_start);
    *syn_out = best_syn;
    return true;
}

static bool qwen_tool_find_tool_start_from(const char *raw, size_t raw_len,
                                           size_t start,
                                           size_t *pos_out,
                                           const qwen_tool_syntax **syn_out) {
    if (start > raw_len) return false;
    size_t rel = 0;
    if (!qwen_tool_find_tool_start(raw + start, raw_len - start, &rel, syn_out)) return false;
    *pos_out = start + rel;
    return true;
}

static void qwen_tool_decode_tracker_update(qwen_tool_decode_tracker *dt,
                                            const char *raw, size_t raw_len) {
    if (!dt || !raw) return;

    for (;;) {
        if (dt->mode == QWEN_TOOL_TRACK_DONE) {
            size_t next = 0;
            const qwen_tool_syntax *syn = NULL;
            if (!qwen_tool_find_tool_start_from(raw, raw_len, dt->pos, &next, &syn)) return;
            dt->syn = syn;
            dt->pos = next;
            dt->mode = QWEN_TOOL_TRACK_STRUCTURAL;
            dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
            continue;
        }

        if (dt->mode == QWEN_TOOL_TRACK_SEARCH) {
            size_t pos = 0;
            const qwen_tool_syntax *syn = NULL;
            if (!qwen_tool_find_tool_start_from(raw, raw_len, dt->pos, &pos, &syn)) {
                size_t hold = qwen_tool_max_tool_start_len();
                dt->pos = raw_len > hold ? raw_len - hold : 0;
                dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
                return;
            }
            dt->syn = syn;
            dt->pos = pos;
            dt->mode = QWEN_TOOL_TRACK_STRUCTURAL;
            dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
        }

        if (dt->mode == QWEN_TOOL_TRACK_PAYLOAD) {
            while (dt->pos < raw_len) {
                if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->param_end)) {
                    dt->pos += strlen(dt->syn->param_end);
                    dt->mode = QWEN_TOOL_TRACK_STRUCTURAL;
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    goto structural;
                }
                if (raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_end)) {
                    dt->decode = raw_len - dt->pos >= 2 ?
                        QWEN_TOOL_DECODE_STRUCTURAL : QWEN_TOOL_DECODE_PAYLOAD;
                    return;
                }
                dt->pos++;
            }
            dt->decode = QWEN_TOOL_DECODE_PAYLOAD;
            return;
        }

structural:
        while (dt->mode == QWEN_TOOL_TRACK_STRUCTURAL) {
            while (dt->pos < raw_len && isspace((unsigned char)raw[dt->pos])) dt->pos++;
            if (dt->pos >= raw_len) {
                dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                return;
            }

            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->tool_calls_end)) {
                dt->mode = QWEN_TOOL_TRACK_DONE;
                dt->pos += strlen(dt->syn->tool_calls_end);
                dt->decode = QWEN_TOOL_DECODE_OUTSIDE;
                if (dt->pos >= raw_len) return;
                break;
            }
            if (raw[dt->pos] == '{') {
                const char *end = find_lit_bounded(raw + dt->pos, raw_len - dt->pos,
                                                   dt->syn->tool_calls_end);
                if (!end) {
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    return;
                }
                dt->pos = (size_t)(end - raw);
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->invoke_end)) {
                dt->pos += strlen(dt->syn->invoke_end);
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->invoke_start)) {
                const char *tag_end = memchr(raw + dt->pos, '>', raw_len - dt->pos);
                if (!tag_end) {
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    return;
                }
                dt->pos = (size_t)(tag_end - raw) + 1;
                continue;
            }
            if (raw_full_lit(raw, raw_len, dt->pos, dt->syn->param_start)) {
                const char *tag_end = memchr(raw + dt->pos, '>', raw_len - dt->pos);
                if (!tag_end) {
                    dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                    return;
                }
                dt->pos = (size_t)(tag_end - raw) + 1;
                dt->mode = QWEN_TOOL_TRACK_PAYLOAD;
                dt->decode = QWEN_TOOL_DECODE_PAYLOAD;
                break;
            }

            if (raw_partial_lit(raw, raw_len, dt->pos, dt->syn->tool_calls_end) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->invoke_start) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->invoke_end) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_start) ||
                raw_partial_lit(raw, raw_len, dt->pos, dt->syn->param_end)) {
                dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
                return;
            }

            dt->decode = QWEN_TOOL_DECODE_STRUCTURAL;
            return;
        }
    }
}

typedef enum {
    OPENAI_TOOL_BETWEEN_CALLS = 0,
    OPENAI_TOOL_BETWEEN_INVOKES,
    OPENAI_TOOL_BETWEEN_PARAMS,
    OPENAI_TOOL_PARAM_VALUE,
    OPENAI_TOOL_DONE,
    OPENAI_TOOL_ERROR,
} openai_tool_stream_state;

typedef struct {
    bool active;
    bool emitted_any;
    bool args_open;
    bool first_param;
    int index;
    openai_tool_stream_state state;
    size_t parse_pos;
    const char *tool_calls_end;
    const char *invoke_start;
    const char *invoke_end;
    const char *param_start;
    const char *param_end;
    char *fn_name;
    char *param_name;
    buf emitted;
} openai_tool_stream;

static void openai_tool_stream_free(openai_tool_stream *ts) {
    free(ts->fn_name);
    free(ts->param_name);
    buf_free(&ts->emitted);
    memset(ts, 0, sizeof(*ts));
}

static bool openai_tool_stream_init(openai_tool_stream *ts, const char *raw,
                                    size_t raw_len, size_t pos) {
    openai_tool_stream_free(ts);
    ts->active = true;
    ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
    ts->parse_pos = pos;
    if (raw_full_lit(raw, raw_len, pos, P36_TOOL_CALLS_START)) {
        ts->parse_pos += strlen(P36_TOOL_CALLS_START);
        ts->tool_calls_end = P36_TOOL_CALLS_END;
        ts->invoke_start = P36_INVOKE_START;
        ts->invoke_end = P36_INVOKE_END;
        ts->param_start = P36_PARAM_START;
        ts->param_end = P36_PARAM_END;
        return true;
    }
    ts->active = false;
    ts->state = OPENAI_TOOL_ERROR;
    return false;
}

static void openai_tool_stream_fail(openai_tool_stream *ts) {
    ts->active = false;
    ts->state = OPENAI_TOOL_ERROR;
}

static void openai_tool_stream_update(openai_tool_stream *ts,
                                      const tool_schema_orders *orders,
                                      const char *raw, size_t raw_len) {
    while (ts->active && ts->parse_pos < raw_len) {
        if (ts->state == OPENAI_TOOL_BETWEEN_CALLS) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos]))
                ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return;
            if (raw_partial_lit(raw, raw_len, ts->parse_pos, P36_TOOL_CALLS_START)) return;
            if (!raw_full_lit(raw, raw_len, ts->parse_pos, P36_TOOL_CALLS_START)) {
                openai_tool_stream_fail(ts);
                return;
            }
            ts->parse_pos += strlen(P36_TOOL_CALLS_START);
            ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
            continue;
        }

        if (ts->state == OPENAI_TOOL_BETWEEN_INVOKES) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos]))
                ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->tool_calls_end)) {
                ts->parse_pos += strlen(ts->tool_calls_end);
                ts->state = OPENAI_TOOL_BETWEEN_CALLS;
                continue;
            }
            if (raw[ts->parse_pos] == '{') {
                const char *end = find_lit_bounded(raw + ts->parse_pos,
                                                   raw_len - ts->parse_pos,
                                                   ts->tool_calls_end);
                if (!end) return;
                char *json_body = xstrndup(raw + ts->parse_pos,
                                           (size_t)(end - (raw + ts->parse_pos)));
                const char *p = json_body;
                tool_call tc = {0};
                bool valid = parse_json_tool_call(&p, &tc);
                if (valid) {
                    json_ws(&p);
                    if (*p != '\0') valid = false;
                }
                free(json_body);
                if (!valid) {
                    tool_call_free(&tc);
                    openai_tool_stream_fail(ts);
                    return;
                }
                buf_puts(&ts->emitted, tc.arguments);
                tool_call_free(&tc);
                ts->emitted_any = true;
                ts->index++;
                ts->parse_pos = (size_t)(end - raw) + strlen(ts->tool_calls_end);
                ts->state = OPENAI_TOOL_BETWEEN_CALLS;
                continue;
            }
            if (raw_partial_any(raw, raw_len, ts->parse_pos, ts->tool_calls_end, ts->invoke_start))
                return;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->invoke_start)) {
                const char *tag_end = memchr(raw + ts->parse_pos, '>', raw_len - ts->parse_pos);
                if (!tag_end) return;
                char *tag = xstrndup(raw + ts->parse_pos,
                                     (size_t)(tag_end - (raw + ts->parse_pos) + 1));
                char *name = qwen_tool_tag_value(tag, ts->invoke_start);
                free(tag);
                if (!name) {
                    openai_tool_stream_fail(ts);
                    return;
                }
                buf_putc(&ts->emitted, '{');
                free(ts->fn_name);
                ts->fn_name = name;
                ts->emitted_any = true;
                ts->args_open = true;
                ts->first_param = true;
                ts->parse_pos = (size_t)(tag_end - raw) + 1;
                ts->state = OPENAI_TOOL_BETWEEN_PARAMS;
                continue;
            }
            openai_tool_stream_fail(ts);
            return;
        }

        if (ts->state == OPENAI_TOOL_BETWEEN_PARAMS) {
            while (ts->parse_pos < raw_len && isspace((unsigned char)raw[ts->parse_pos]))
                ts->parse_pos++;
            if (ts->parse_pos >= raw_len) return;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->invoke_end)) {
                if (ts->args_open) buf_putc(&ts->emitted, '}');
                ts->args_open = false;
                ts->parse_pos += strlen(ts->invoke_end);
                ts->index++;
                ts->state = OPENAI_TOOL_BETWEEN_INVOKES;
                continue;
            }
            if (raw_partial_any(raw, raw_len, ts->parse_pos, ts->invoke_end, ts->param_start))
                return;
            if (raw_full_lit(raw, raw_len, ts->parse_pos, ts->param_start)) {
                const char *tag_end = memchr(raw + ts->parse_pos, '>', raw_len - ts->parse_pos);
                if (!tag_end) return;
                char *tag = xstrndup(raw + ts->parse_pos,
                                     (size_t)(tag_end - (raw + ts->parse_pos) + 1));
                char *name = qwen_tool_tag_value(tag, ts->param_start);
                free(tag);
                if (!name) {
                    openai_tool_stream_fail(ts);
                    return;
                }
                free(ts->param_name);
                ts->param_name = name;
                ts->parse_pos = (size_t)(tag_end - raw) + 1;
                ts->state = OPENAI_TOOL_PARAM_VALUE;
                continue;
            }
            openai_tool_stream_fail(ts);
            return;
        }

        if (ts->state == OPENAI_TOOL_PARAM_VALUE) {
            const char *end = find_lit_bounded(raw + ts->parse_pos,
                                               raw_len - ts->parse_pos,
                                               ts->param_end);
            if (!end) return;
            size_t value_end = (size_t)(end - raw);
            const char *value = raw + ts->parse_pos;
            size_t len = value_end - ts->parse_pos;
            if (len && value[0] == '\n') { value++; len--; }
            if (len && value[len - 1] == '\n') len--;
            char *plain = xstrndup(value, len);
            p36_tool_text_unescape(plain, P36_PARAM_END);
            bool force_string = tool_schema_param_is_string(orders, ts->fn_name, ts->param_name);
            bool json_value = !force_string && json_raw_value_is_complete(plain);
            if (ts->first_param) ts->first_param = false;
            else buf_putc(&ts->emitted, ',');
            json_escape(&ts->emitted, ts->param_name ? ts->param_name : "");
            buf_putc(&ts->emitted, ':');
            if (json_value) {
                char *minified = json_minify_raw_value(plain);
                buf_puts(&ts->emitted, minified);
                free(minified);
            } else {
                json_escape(&ts->emitted, plain);
            }
            free(plain);
            free(ts->param_name);
            ts->param_name = NULL;
            ts->parse_pos = value_end + strlen(ts->param_end);
            ts->state = OPENAI_TOOL_BETWEEN_PARAMS;
            continue;
        }
        return;
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > TOOL_FUZZ_MAX_BYTES) return 0;

    static const char *const f_props[] = { "code", "count" };
    static const bool f_is_str[] = { true, false };
    static const tool_schema_order order_items[] = {
        { "run", f_props, f_is_str, 2 },
    };
    const tool_schema_orders orders = { order_items, 1 };

    /* 1. Tracker one-shot and incremental streaming */
    qwen_tool_decode_tracker dt_one;
    qwen_tool_decode_tracker_init(&dt_one);
    qwen_tool_decode_tracker_update(&dt_one, (const char *)data, size);
    assert(dt_one.pos <= size);

    qwen_tool_decode_tracker dt_inc;
    qwen_tool_decode_tracker_init(&dt_inc);
    size_t step = 0;
    while (step < size) {
        size_t adv = 1u + (step % 7u);
        step = step + adv > size ? size : step + adv;
        qwen_tool_decode_tracker_update(&dt_inc, (const char *)data, step);
        assert(dt_inc.pos <= step);
    }
    assert(dt_inc.mode == dt_one.mode);
    assert(dt_inc.decode == dt_one.decode);
    assert(dt_inc.pos == dt_one.pos);

    /* 2. OpenAI streaming parser if <tool_call> is present */
    size_t tc_pos = 0;
    const qwen_tool_syntax *syn = NULL;
    if (qwen_tool_find_tool_start((const char *)data, size, &tc_pos, &syn)) {
        size_t start_off = tc_pos - strlen(syn->tool_calls_start);
        openai_tool_stream ts = {0};
        if (openai_tool_stream_init(&ts, (const char *)data, size, start_off)) {
            size_t s = start_off + 1;
            while (s <= size) {
                openai_tool_stream_update(&ts, &orders, (const char *)data, s);
                if (s == size) break;
                size_t adv = 1u + (s % 5u);
                s = s + adv > size ? size : s + adv;
            }
            openai_tool_stream_free(&ts);
        }
    }

    /* 3. NUL-terminated parser, recovery, repair, and p36_tool_text helpers */
    char *txt = xmalloc(size + 1);
    if (size) memcpy(txt, data, size);
    txt[size] = '\0';

    (void)p36_tool_text_needs_escape(txt, P36_PARAM_END);
    (void)p36_tool_text_partial_escape((const char *)data, size, P36_PARAM_END);
    char *unesc = xstrdup(txt);
    p36_tool_text_unescape(unesc, P36_PARAM_END);
    free(unesc);

    for (int thinking = 0; thinking <= 1; thinking++) {
        char *c = NULL, *r = NULL;
        tool_calls calls = {0};
        (void)parse_generated_message_with_orders(txt, thinking != 0, &orders,
                                                  &c, &r, &calls);
        free(c);
        free(r);
        tool_calls_free(&calls);

        bool partial = false;
        c = NULL;
        r = NULL;
        (void)recover_truncated_tool_with_orders(txt, thinking != 0, &orders,
                                                 &c, &r, &calls, &partial);
        free(c);
        free(r);
        tool_calls_free(&calls);
    }

    tool_calls repaired = {0};
    buf residue = {0}, flags = {0};
    (void)toolfix_recover_blocks(txt, &orders, &repaired, &residue, &flags);
    tool_calls_free(&repaired);
    buf_free(&residue);
    buf_free(&flags);

    free(txt);
    return 0;
}

#ifdef FUZZ_STANDALONE
static int run_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 1;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return 1;
    }
    rewind(fp);
    uint8_t *buf_in = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf_in) {
        fclose(fp);
        return 1;
    }
    if (len > 0 && fread(buf_in, 1, (size_t)len, fp) != (size_t)len) {
        free(buf_in);
        fclose(fp);
        return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf_in ? buf_in : (const uint8_t *)"", (size_t)len);
    free(buf_in);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) return 1;
        }
        return 0;
    }

    static const char *const f_props[] = { "code", "count" };
    static const bool f_is_str[] = { true, false };
    static const tool_schema_order order_items[] = {
        { "run", f_props, f_is_str, 2 },
    };
    const tool_schema_orders orders = { order_items, 1 };

    /* 1. Valid XML tool call with schema-forced string vs JSON numeric param */
    const char *xml_ok =
        "<think>checking</think>\n\n"
        "<tool_call>\n"
        "<function=run>\n"
        "<parameter=code>\n"
        "123\n"
        "</parameter>\n"
        "<parameter=count>3</parameter>\n"
        "</function>\n"
        "</tool_call>";
    {
        char *c = NULL, *r = NULL;
        tool_calls calls = {0};
        assert(parse_generated_message_with_orders(xml_ok, true, &orders, &c, &r, &calls));
        assert(calls.len == 1);
        assert(strcmp(calls.v[0].name, "run") == 0);
        assert(strcmp(calls.v[0].arguments, "{\"code\":\"123\",\"count\":3}") == 0);
        assert(r && strcmp(r, "checking") == 0);
        free(c);
        free(r);
        tool_calls_free(&calls);
    }

    /* 2. Escaped closing parameter tag round-trip via p36_tool_text.h */
    const char *xml_esc =
        "<tool_call><function=run><parameter=code>a &lt;/parameter> b &amp;lt;/parameter></parameter></function></tool_call>";
    {
        char *c = NULL, *r = NULL;
        tool_calls calls = {0};
        assert(parse_generated_message_with_orders(xml_esc, false, &orders, &c, &r, &calls));
        assert(calls.len == 1);
        assert(strstr(calls.v[0].arguments, "</parameter>") != NULL);
        assert(strstr(calls.v[0].arguments, "&lt;/parameter>") != NULL);
        free(c);
        free(r);
        tool_calls_free(&calls);
        assert(p36_tool_text_partial_escape("&amp;lt;/para", 13, P36_PARAM_END));
        assert(!p36_tool_text_partial_escape("&amp;lt;/other", 14, P36_PARAM_END));
    }

    /* 3. Unclosed <think> recovering complete tool call, and truncated multi-call recovery */
    const char *unclosed_think =
        "<think>still thinking\n"
        "<tool_call><function=ping><parameter=x>true</parameter></function></tool_call>";
    {
        char *c = NULL, *r = NULL;
        tool_calls calls = {0};
        assert(parse_generated_message_with_orders(unclosed_think, true, NULL, &c, &r, &calls));
        assert(calls.len == 1);
        assert(r && strcmp(r, "still thinking") == 0);
        free(c);
        free(r);
        tool_calls_free(&calls);
    }

    const char *trunc =
        "ok\n<tool_call><function=a><parameter=k>1</parameter></function></tool_call>\n"
        "<tool_call><function=b><parameter=k>cut";
    {
        char *c = NULL, *r = NULL;
        tool_calls calls = {0};
        bool partial = false;
        assert(recover_truncated_tool_with_orders(trunc, false, NULL, &c, &r, &calls, &partial));
        assert(calls.len == 1 && partial);
        free(c);
        free(r);
        tool_calls_free(&calls);
    }

    /* 4. Dialect repair (Python literals + single quotes + missing </function>) */
    const char *repaired_in =
        "note <tool_call><function=f><parameter=arg>{'ok': True, 'none': None,}</parameter></tool_call>";
    {
        tool_calls calls = {0};
        buf res = {0}, flags = {0};
        int n = toolfix_recover_blocks(repaired_in, NULL, &calls, &res, &flags);
        assert(n == 1 && calls.len == 1);
        assert(strcmp(calls.v[0].arguments, "{\"arg\":{\"ok\":true,\"none\":null}}") == 0);
        tool_calls_free(&calls);
        buf_free(&res);
        buf_free(&flags);
    }

    /* 5. Deeply nested JSON inside tool call + general adversarial fuzz inputs */
    char deep[700];
    memcpy(deep, "<tool_call>{\"name\":\"f\",\"arguments\":", 35);
    memset(deep + 35, '[', 300);
    memset(deep + 335, ']', 300);
    memcpy(deep + 635, "}</tool_call>", 13);
    deep[648] = '\0';

    static const char *const seeds[] = {
        "",
        "plain text with <tool_ca",
        "<tool_call>",
        "<tool_call><function=><parameter=x>1</parameter></function></tool_call>",
        "<tool_call><function=f><parameter=>1</parameter></function></tool_call>",
        "<tool_call><function=f><parameter=a>1</parameter><parameter=b>[1,2]</parameter></function></tool_call><tool_call>{\"name\":\"g\",\"arguments\":{\"ok\":false}}</tool_call>",
        "<think>fake <parameter=a></think> inside</parameter> real</think><tool_call><function=f></function></tool_call>",
        "</tool_call><function=bare><parameter=x>1</parameter></function>",
    };
    for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
        LLVMFuzzerTestOneInput((const uint8_t *)seeds[i], strlen(seeds[i]));
    }
    LLVMFuzzerTestOneInput((const uint8_t *)deep, strlen(deep));

    const uint8_t nul_case[] = {
        '<','t','o','o','l','_','c','a','l','l','>',
        '<','f','u','n','c','t','i','o','n','=','f','>',
        '<','p','a','r','a','m','e','t','e','r','=','x','>',
        'a', 0, 'b',
        '<','/','p','a','r','a','m','e','t','e','r','>',
        '<','/','f','u','n','c','t','i','o','n','>',
        '<','/','t','o','o','l','_','c','a','l','l','>'
    };
    LLVMFuzzerTestOneInput(nul_case, sizeof(nul_case));

    puts("fuzz_tool_call_xml: smoke ok");
    return 0;
}
#endif
