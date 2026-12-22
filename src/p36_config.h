/* p36_config.h - Pure-C99 minimal TOML subset config/profile loader for p36-server.
 *
 * Header-only with zero GPU or engine-link dependencies so both p36-server and
 * standalone CPU unit tests (tests/test_config_toml.c) share one copy.
 *
 * Supported TOML subset:
 *   - Comments (# ...) and blank lines
 *   - Flat section headers: [default] and [profile.<name>]
 *   - Scalar key = value entries: quoted strings ("..." with basic escapes,
 *     '...' literal strings), integers, floats, booleans (true/false)
 *
 * Strictly rejected with file:line errors:
 *   - Nested tables ([a.b], [profile.a.b], dotted keys a.b = 1)
 *   - Arrays of tables ([[...]]), inline arrays ([...]), inline tables ({...})
 *   - Multiline strings (""" or ''')
 *   - Duplicate sections or duplicate keys in the same section
 *   - Unknown sections, unknown keys, type mismatches, out-of-range values
 *   - Files > 64 KiB, lines > 1024 bytes, > 32 sections
 *
 * Precedence: CLI flags > env vars > [profile.<name>] > [default] > built-in defaults. */
#ifndef P36_CONFIG_H
#define P36_CONFIG_H

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define P36_CONFIG_MAX_FILE_BYTES (64u * 1024u)
#define P36_CONFIG_MAX_LINE_BYTES 1024u
#define P36_CONFIG_MAX_SECTIONS   32u
#define P36_CONFIG_CONTEXT_MAX    1048576
#define P36_CONFIG_DEFAULT_CTX    32768
#define P36_CONFIG_DEFAULT_PORT   8000
#define P36_CONFIG_DEFAULT_GUARD_MIB 256
#define P36_CONFIG_GUARD_MIB_MAX  (1024u * 1024u)

typedef struct {
    bool has_model;                char *model;
    bool has_host;                 char *host;
    bool has_port;                 int port;
    bool has_ctx;                  bool ctx_auto; int ctx_size;
    bool has_cache_type_k;         char *cache_type_k;
    bool has_cache_type_v;         char *cache_type_v;
    bool has_prefill_chunk;        uint32_t prefill_chunk;
    bool has_batched_session;      int batched_session;
    bool has_mtp_draft;            int mtp_draft;
    bool has_mtp_margin;           float mtp_margin;
    bool has_vision;               char *vision;
    bool has_mtp;                  char *mtp;
    bool has_chat_template;        char *chat_template;
    bool has_kv_disk_dir;          char *kv_disk_dir;
    bool has_kv_disk_space_mb;     uint64_t kv_disk_space_mb;
    bool has_kv_system_checkpoint; bool kv_system_checkpoint;
    bool has_mem_guard_mib;        int mem_guard_mib;
    bool has_ram_kv_pool_mib;     int ram_kv_pool_mib;
    bool has_exit_on_device_loss;  bool exit_on_device_loss;
    bool has_cors;                 bool cors;
    bool has_cors_origin;          char *cors_origin;
    bool has_api_key_file;         char *api_key_file;
    bool has_metrics;              bool metrics;
    bool has_slots;                bool slots;
    bool has_warm_weights;         bool warm_weights;
    bool has_ssd_streaming;        bool ssd_streaming;
    bool has_threads;              int threads;
    bool has_temp;                 float temp;
    bool has_top_k;                int top_k;
    bool has_top_p;                float top_p;
    bool has_min_p;                float min_p;
    bool has_repeat_penalty;       float repeat_penalty;
    bool has_alias;                char *alias;
    bool has_models_dir;           char *models_dir;
    bool has_vision_dir;           char *vision_dir;
    bool has_trace;                char *trace;
    bool has_auto;                 bool auto_plan;
} p36_config_data;

typedef enum {
    P36_CK_MODEL = 0,
    P36_CK_HOST,
    P36_CK_PORT,
    P36_CK_CTX,
    P36_CK_CACHE_TYPE_K,
    P36_CK_CACHE_TYPE_V,
    P36_CK_PREFILL_CHUNK,
    P36_CK_BATCHED_SESSION,
    P36_CK_MTP_DRAFT,
    P36_CK_MTP_MARGIN,
    P36_CK_VISION,
    P36_CK_MTP,
    P36_CK_CHAT_TEMPLATE,
    P36_CK_KV_DISK_DIR,
    P36_CK_KV_DISK_SPACE_MB,
    P36_CK_KV_SYSTEM_CHECKPOINT,
    P36_CK_MEM_GUARD_MIB,
    P36_CK_RAM_KV_POOL_MIB,
    P36_CK_EXIT_ON_DEVICE_LOSS,
    P36_CK_CORS,
    P36_CK_CORS_ORIGIN,
    P36_CK_API_KEY_FILE,
    P36_CK_METRICS,
    P36_CK_SLOTS,
    P36_CK_WARM_WEIGHTS,
    P36_CK_SSD_STREAMING,
    P36_CK_THREADS,
    P36_CK_TEMP,
    P36_CK_TOP_K,
    P36_CK_TOP_P,
    P36_CK_MIN_P,
    P36_CK_REPEAT_PENALTY,
    P36_CK_ALIAS,
    P36_CK_MODELS_DIR,
    P36_CK_VISION_DIR,
    P36_CK_TRACE,
    P36_CK_AUTO,
    P36_CK_COUNT
} p36_cfg_key_id;

typedef enum {
    P36_TV_STR = 0,
    P36_TV_INT,
    P36_TV_FLOAT,
    P36_TV_BOOL
} p36_toml_val_kind;

typedef struct {
    p36_toml_val_kind kind;
    char *str;
    long long i64;
    double f64;
    bool b;
} p36_toml_val;

typedef struct {
    char name[128];
    bool is_default;
    uint64_t seen_mask;
    p36_config_data data;
} p36_config_section;

static inline void p36_cfg_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || errlen == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static inline char *p36_cfg_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1u);
    if (p) memcpy(p, s, n + 1u);
    return p;
}

static inline bool p36_cfg_strieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static inline void p36_config_free(p36_config_data *d) {
    if (!d) return;
    free(d->model);
    free(d->host);
    free(d->cache_type_k);
    free(d->cache_type_v);
    free(d->vision);
    free(d->mtp);
    free(d->chat_template);
    free(d->kv_disk_dir);
    free(d->cors_origin);
    free(d->api_key_file);
    free(d->alias);
    free(d->models_dir);
    free(d->vision_dir);
    free(d->trace);
    memset(d, 0, sizeof(*d));
}

static inline void p36_cfg_replace_str(bool *has, char **dst, char *src) {
    free(*dst);
    *dst = src;
    *has = (src != NULL);
}

static inline void p36_cfg_utf8_put(char *buf, size_t *pos, size_t cap, uint32_t cp) {
    if (cp > 0x10ffffu || (cp >= 0xd800u && cp <= 0xdfffu)) cp = 0xfffdu;
    char tmp[4];
    size_t n = 0;
    if (cp <= 0x7fu) {
        tmp[n++] = (char)cp;
    } else if (cp <= 0x7ffu) {
        tmp[n++] = (char)(0xc0u | (cp >> 6));
        tmp[n++] = (char)(0x80u | (cp & 0x3fu));
    } else if (cp <= 0xffffu) {
        tmp[n++] = (char)(0xe0u | (cp >> 12));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3fu));
    } else {
        tmp[n++] = (char)(0xf0u | (cp >> 18));
        tmp[n++] = (char)(0x80u | ((cp >> 12) & 0x3fu));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3fu));
    }
    if (*pos + n < cap) {
        memcpy(buf + *pos, tmp, n);
        *pos += n;
    }
}

static inline int p36_cfg_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static inline bool p36_cfg_parse_u16_hex(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = p36_cfg_hex(p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return true;
}

static inline char *p36_cfg_dirname(const char *config_path) {
    const char *slash = strrchr(config_path, '/');
    if (!slash) return p36_cfg_strdup(".");
    if (slash == config_path) return p36_cfg_strdup("/");
    size_t len = (size_t)(slash - config_path);
    char *dir = (char *)malloc(len + 1u);
    if (!dir) return NULL;
    memcpy(dir, config_path, len);
    dir[len] = '\0';
    return dir;
}

static inline char *p36_cfg_join_path(const char *base, const char *rel) {
    size_t blen = strlen(base);
    while (blen > 1 && base[blen - 1] == '/') blen--;
    while (rel[0] == '.' && rel[1] == '/') rel += 2;
    size_t rlen = strlen(rel);
    bool need_slash = !(blen == 1 && base[0] == '/') && rlen > 0;
    size_t total = blen + (need_slash ? 1u : 0u) + rlen;
    char *out = (char *)malloc(total + 1u);
    if (!out) return NULL;
    memcpy(out, base, blen);
    size_t pos = blen;
    if (need_slash) out[pos++] = '/';
    if (rlen > 0) memcpy(out + pos, rel, rlen);
    out[pos + rlen] = '\0';
    return out;
}

static inline char *p36_cfg_resolve_path(const char *toml_dir, const char *raw) {
    if (!raw) return NULL;
    if (raw[0] == '/') return p36_cfg_strdup(raw);
    if (raw[0] == '~' && (raw[1] == '/' || raw[1] == '\0')) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            if (raw[1] == '\0') return p36_cfg_strdup(home);
            return p36_cfg_join_path(home, raw + 2);
        }
        return p36_cfg_strdup(raw);
    }
    if (!toml_dir || strcmp(toml_dir, ".") == 0) {
        const char *r = raw;
        if (r[0] == '.' && r[1] == '/') r += 2;
        return p36_cfg_strdup(r);
    }
    return p36_cfg_join_path(toml_dir, raw);
}

static inline bool p36_cfg_is_chat_template_keyword(const char *s) {
    return p36_cfg_strieq(s, "off") || p36_cfg_strieq(s, "none") ||
           p36_cfg_strieq(s, "false") || p36_cfg_strieq(s, "0") ||
           p36_cfg_strieq(s, "default");
}

static inline bool p36_cfg_valid_kv_type(const char *s) {
    return !strcmp(s, "f16") || !strcmp(s, "q8_0") || !strcmp(s, "q8_o") ||
           !strcmp(s, "q4_0") || !strcmp(s, "q4_o") ||
           !strcmp(s, "sealkv4") || !strcmp(s, "sealkv2");
}

static inline bool p36_cfg_is_ident_char(unsigned char c) {
    return isalnum(c) || c == '_' || c == '-';
}

static inline bool p36_cfg_parse_number(const char *tok, p36_toml_val *out) {
    if (!tok || !tok[0]) return false;
    char clean[P36_CONFIG_MAX_LINE_BYTES + 1u];
    size_t ci = 0;
    const char *p = tok;

    if (*p == '+' || *p == '-') {
        clean[ci++] = *p++;
    }
    if (!isdigit((unsigned char)*p)) return false;
    if (p[0] == '0' && isdigit((unsigned char)p[1])) return false;

    bool is_float = false;
    while (*p && *p != '.' && *p != 'e' && *p != 'E') {
        if (isdigit((unsigned char)*p)) {
            clean[ci++] = *p++;
        } else if (*p == '_') {
            if (!isdigit((unsigned char)p[1])) return false;
            p++;
        } else {
            return false;
        }
    }
    if (*p == '.') {
        is_float = true;
        clean[ci++] = *p++;
        if (!isdigit((unsigned char)*p)) return false;
        while (*p && *p != 'e' && *p != 'E') {
            if (isdigit((unsigned char)*p)) {
                clean[ci++] = *p++;
            } else if (*p == '_') {
                if (!isdigit((unsigned char)p[1])) return false;
                p++;
            } else {
                return false;
            }
        }
    }
    if (*p == 'e' || *p == 'E') {
        is_float = true;
        clean[ci++] = *p++;
        if (*p == '+' || *p == '-') clean[ci++] = *p++;
        if (!isdigit((unsigned char)*p)) return false;
        while (*p) {
            if (isdigit((unsigned char)*p)) {
                clean[ci++] = *p++;
            } else if (*p == '_') {
                if (!isdigit((unsigned char)p[1])) return false;
                p++;
            } else {
                return false;
            }
        }
    }
    clean[ci] = '\0';

    if (!is_float) {
        char *end = NULL;
        errno = 0;
        long long v = strtoll(clean, &end, 10);
        if (errno == ERANGE || end == clean || *end != '\0') return false;
        out->kind = P36_TV_INT;
        out->i64 = v;
        return true;
    } else {
        char *end = NULL;
        errno = 0;
        double d = strtod(clean, &end);
        if (errno == ERANGE || end == clean || *end != '\0' || !isfinite(d)) return false;
        out->kind = P36_TV_FLOAT;
        out->f64 = d;
        return true;
    }
}

static inline bool p36_cfg_parse_value(const char *path, int line_no, const char **pp,
                                       const char *key, p36_toml_val *out,
                                       char *err, size_t errlen) {
    const char *p = *pp;
    memset(out, 0, sizeof(*out));

    if (*p == '"') {
        if (p[1] == '"' && p[2] == '"') {
            p36_cfg_err(err, errlen, "%s:%d: multiline strings are not supported", path, line_no);
            return false;
        }
        p++;
        char tmp[P36_CONFIG_MAX_LINE_BYTES * 4u + 1u];
        size_t len = 0;
        while (*p && *p != '"') {
            unsigned char c = (unsigned char)*p++;
            if (c != '\\') {
                if (c < 0x20u && c != '\t') {
                    p36_cfg_err(err, errlen, "%s:%d: unescaped control character in string", path, line_no);
                    return false;
                }
                if (len + 1u >= sizeof(tmp)) {
                    p36_cfg_err(err, errlen, "%s:%d: decoded string too long", path, line_no);
                    return false;
                }
                tmp[len++] = (char)c;
                continue;
            }
            if (!*p) {
                p36_cfg_err(err, errlen, "%s:%d: unterminated escape in string", path, line_no);
                return false;
            }
            char e = *p++;
            switch (e) {
            case '"': tmp[len++] = '"'; break;
            case '\\': tmp[len++] = '\\'; break;
            case 'b': tmp[len++] = '\b'; break;
            case 'f': tmp[len++] = '\f'; break;
            case 'n': tmp[len++] = '\n'; break;
            case 'r': tmp[len++] = '\r'; break;
            case 't': tmp[len++] = '\t'; break;
            case 'u': {
                uint32_t cp = 0;
                if (!p36_cfg_parse_u16_hex(p, &cp)) {
                    p36_cfg_err(err, errlen, "%s:%d: invalid \\uXXXX escape", path, line_no);
                    return false;
                }
                p += 4;
                if (cp >= 0xd800u && cp <= 0xdbffu && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    if (p36_cfg_parse_u16_hex(p + 2, &lo) && lo >= 0xdc00u && lo <= 0xdfffu) {
                        p += 6;
                        cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                    }
                }
                p36_cfg_utf8_put(tmp, &len, sizeof(tmp), cp);
                break;
            }
            default:
                p36_cfg_err(err, errlen, "%s:%d: invalid escape sequence '\\%c'", path, line_no, e);
                return false;
            }
        }
        if (*p != '"') {
            p36_cfg_err(err, errlen, "%s:%d: unterminated string for key '%s'", path, line_no, key);
            return false;
        }
        p++;
        tmp[len] = '\0';
        out->kind = P36_TV_STR;
        out->str = p36_cfg_strdup(tmp);
        if (!out->str) {
            p36_cfg_err(err, errlen, "%s:%d: out of memory", path, line_no);
            return false;
        }
    } else if (*p == '\'') {
        if (p[1] == '\'' && p[2] == '\'') {
            p36_cfg_err(err, errlen, "%s:%d: multiline strings are not supported", path, line_no);
            return false;
        }
        p++;
        const char *start = p;
        while (*p && *p != '\'') {
            unsigned char c = (unsigned char)*p++;
            if (c < 0x20u && c != '\t') {
                p36_cfg_err(err, errlen, "%s:%d: unescaped control character in string", path, line_no);
                return false;
            }
        }
        if (*p != '\'') {
            p36_cfg_err(err, errlen, "%s:%d: unterminated literal string for key '%s'", path, line_no, key);
            return false;
        }
        size_t len = (size_t)(p - start);
        p++;
        out->kind = P36_TV_STR;
        out->str = (char *)malloc(len + 1u);
        if (!out->str) {
            p36_cfg_err(err, errlen, "%s:%d: out of memory", path, line_no);
            return false;
        }
        memcpy(out->str, start, len);
        out->str[len] = '\0';
    } else if (*p == '[' || *p == '{') {
        p36_cfg_err(err, errlen, "%s:%d: arrays and inline tables are not supported (key '%s')",
                    path, line_no, key);
        return false;
    } else {
        const char *start = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '#') p++;
        size_t len = (size_t)(p - start);
        char tok[P36_CONFIG_MAX_LINE_BYTES + 1u];
        memcpy(tok, start, len);
        tok[len] = '\0';
        if (!strcmp(tok, "true")) {
            out->kind = P36_TV_BOOL;
            out->b = true;
        } else if (!strcmp(tok, "false")) {
            out->kind = P36_TV_BOOL;
            out->b = false;
        } else if (!p36_cfg_parse_number(tok, out)) {
            p36_cfg_err(err, errlen, "%s:%d: invalid value '%s' for key '%s'", path, line_no, tok, key);
            return false;
        }
    }

    while (*p == ' ' || *p == '\t') p++;
    if (*p != '\0' && *p != '#') {
        free(out->str);
        out->str = NULL;
        p36_cfg_err(err, errlen, "%s:%d: unexpected trailing characters after value for '%s'",
                    path, line_no, key);
        return false;
    }
    *pp = p;
    return true;
}

static inline bool p36_cfg_lookup_key(const char *key, p36_cfg_key_id *id_out) {
    static const struct {
        const char *name;
        p36_cfg_key_id id;
    } map[] = {
        {"model", P36_CK_MODEL},
        {"host", P36_CK_HOST},
        {"port", P36_CK_PORT},
        {"ctx", P36_CK_CTX},
        {"cache_type_k", P36_CK_CACHE_TYPE_K},
        {"cache_type_v", P36_CK_CACHE_TYPE_V},
        {"prefill_chunk", P36_CK_PREFILL_CHUNK},
        {"batched_session", P36_CK_BATCHED_SESSION},
        {"mtp_draft", P36_CK_MTP_DRAFT},
        {"mtp_margin", P36_CK_MTP_MARGIN},
        {"vision", P36_CK_VISION},
        {"mmproj", P36_CK_VISION},
        {"mtp", P36_CK_MTP},
        {"chat_template", P36_CK_CHAT_TEMPLATE},
        {"kv_disk_dir", P36_CK_KV_DISK_DIR},
        {"kv_disk_space_mb", P36_CK_KV_DISK_SPACE_MB},
        {"kv_system_checkpoint", P36_CK_KV_SYSTEM_CHECKPOINT},
        {"mem_guard_mib", P36_CK_MEM_GUARD_MIB},
        {"ram_kv_pool_mib", P36_CK_RAM_KV_POOL_MIB},
        {"exit_on_device_loss", P36_CK_EXIT_ON_DEVICE_LOSS},
        {"cors", P36_CK_CORS},
        {"cors_origin", P36_CK_CORS_ORIGIN},
        {"api_key_file", P36_CK_API_KEY_FILE},
        {"metrics", P36_CK_METRICS},
        {"slots", P36_CK_SLOTS},
        {"warm_weights", P36_CK_WARM_WEIGHTS},
        {"ssd_streaming", P36_CK_SSD_STREAMING},
        {"threads", P36_CK_THREADS},
        {"temp", P36_CK_TEMP},
        {"top_k", P36_CK_TOP_K},
        {"top_p", P36_CK_TOP_P},
        {"min_p", P36_CK_MIN_P},
        {"repeat_penalty", P36_CK_REPEAT_PENALTY},
        {"alias", P36_CK_ALIAS},
        {"models_dir", P36_CK_MODELS_DIR},
        {"vision_dir", P36_CK_VISION_DIR},
        {"trace", P36_CK_TRACE},
        {"auto", P36_CK_AUTO},
    };
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++) {
        if (!strcmp(key, map[i].name)) {
            *id_out = map[i].id;
            return true;
        }
    }
    return false;
}

static inline bool p36_cfg_expect_int(const char *path, int line_no, const char *key,
                                      const p36_toml_val *v, long long minv, long long maxv,
                                      long long *out, char *err, size_t errlen) {
    if (v->kind != P36_TV_INT) {
        p36_cfg_err(err, errlen, "%s:%d: key '%s' expects an integer", path, line_no, key);
        return false;
    }
    if (v->i64 < minv || v->i64 > maxv) {
        p36_cfg_err(err, errlen, "%s:%d: value %lld for '%s' out of range [%lld, %lld]",
                    path, line_no, v->i64, key, minv, maxv);
        return false;
    }
    *out = v->i64;
    return true;
}

static inline bool p36_cfg_expect_float(const char *path, int line_no, const char *key,
                                        const p36_toml_val *v, double minv, double maxv,
                                        float *out, char *err, size_t errlen) {
    double d = 0.0;
    if (v->kind == P36_TV_FLOAT) d = v->f64;
    else if (v->kind == P36_TV_INT) d = (double)v->i64;
    else {
        p36_cfg_err(err, errlen, "%s:%d: key '%s' expects a number", path, line_no, key);
        return false;
    }
    if (!isfinite(d) || d < minv || d > maxv) {
        p36_cfg_err(err, errlen, "%s:%d: value %g for '%s' out of range [%g, %g]",
                    path, line_no, d, key, minv, maxv);
        return false;
    }
    *out = (float)d;
    return true;
}

static inline bool p36_cfg_expect_bool(const char *path, int line_no, const char *key,
                                       const p36_toml_val *v, bool *out,
                                       char *err, size_t errlen) {
    if (v->kind != P36_TV_BOOL) {
        p36_cfg_err(err, errlen, "%s:%d: key '%s' expects a boolean (true or false)",
                    path, line_no, key);
        return false;
    }
    *out = v->b;
    return true;
}

static inline bool p36_cfg_expect_str(const char *path, int line_no, const char *key,
                                      const p36_toml_val *v, char *err, size_t errlen) {
    if (v->kind != P36_TV_STR) {
        p36_cfg_err(err, errlen, "%s:%d: key '%s' expects a string", path, line_no, key);
        return false;
    }
    if (!v->str || !v->str[0]) {
        p36_cfg_err(err, errlen, "%s:%d: key '%s' must not be empty", path, line_no, key);
        return false;
    }
    return true;
}

static inline bool p36_cfg_store_entry(const char *path, int line_no, const char *toml_dir,
                                       p36_config_section *sec, const char *key,
                                       p36_toml_val *val, char *err, size_t errlen) {
    p36_cfg_key_id id = P36_CK_MODEL;
    if (!p36_cfg_lookup_key(key, &id)) {
        p36_cfg_err(err, errlen, "%s:%d: unknown key '%s'", path, line_no, key);
        return false;
    }
    uint64_t bit = (uint64_t)1 << (unsigned)id;
    if (sec->seen_mask & bit) {
        p36_cfg_err(err, errlen, "%s:%d: duplicate key '%s' in section '[%s%s]'",
                    path, line_no, key, sec->is_default ? "" : "profile.", sec->name);
        return false;
    }
    sec->seen_mask |= bit;

    p36_config_data *d = &sec->data;
    long long iv = 0;
    float fv = 0.0f;
    bool bv = false;

    switch (id) {
    case P36_CK_MODEL:
    case P36_CK_VISION:
    case P36_CK_MTP:
    case P36_CK_CHAT_TEMPLATE:
    case P36_CK_KV_DISK_DIR:
    case P36_CK_API_KEY_FILE:
    case P36_CK_MODELS_DIR:
    case P36_CK_VISION_DIR:
    case P36_CK_TRACE: {
        if (!p36_cfg_expect_str(path, line_no, key, val, err, errlen)) return false;
        char *resolved = (id == P36_CK_CHAT_TEMPLATE && p36_cfg_is_chat_template_keyword(val->str))
                             ? p36_cfg_strdup(val->str)
                             : p36_cfg_resolve_path(toml_dir, val->str);
        if (!resolved) {
            p36_cfg_err(err, errlen, "%s:%d: out of memory", path, line_no);
            return false;
        }
        if (id == P36_CK_MODEL) p36_cfg_replace_str(&d->has_model, &d->model, resolved);
        else if (id == P36_CK_VISION) p36_cfg_replace_str(&d->has_vision, &d->vision, resolved);
        else if (id == P36_CK_MTP) p36_cfg_replace_str(&d->has_mtp, &d->mtp, resolved);
        else if (id == P36_CK_CHAT_TEMPLATE) p36_cfg_replace_str(&d->has_chat_template, &d->chat_template, resolved);
        else if (id == P36_CK_KV_DISK_DIR) p36_cfg_replace_str(&d->has_kv_disk_dir, &d->kv_disk_dir, resolved);
        else if (id == P36_CK_API_KEY_FILE) p36_cfg_replace_str(&d->has_api_key_file, &d->api_key_file, resolved);
        else if (id == P36_CK_MODELS_DIR) p36_cfg_replace_str(&d->has_models_dir, &d->models_dir, resolved);
        else if (id == P36_CK_VISION_DIR) p36_cfg_replace_str(&d->has_vision_dir, &d->vision_dir, resolved);
        else p36_cfg_replace_str(&d->has_trace, &d->trace, resolved);
        return true;
    }
    case P36_CK_HOST:
    case P36_CK_CORS_ORIGIN:
    case P36_CK_ALIAS: {
        if (!p36_cfg_expect_str(path, line_no, key, val, err, errlen)) return false;
        char *copy = p36_cfg_strdup(val->str);
        if (!copy) {
            p36_cfg_err(err, errlen, "%s:%d: out of memory", path, line_no);
            return false;
        }
        if (id == P36_CK_HOST) p36_cfg_replace_str(&d->has_host, &d->host, copy);
        else if (id == P36_CK_CORS_ORIGIN) p36_cfg_replace_str(&d->has_cors_origin, &d->cors_origin, copy);
        else p36_cfg_replace_str(&d->has_alias, &d->alias, copy);
        return true;
    }
    case P36_CK_CACHE_TYPE_K:
    case P36_CK_CACHE_TYPE_V: {
        if (!p36_cfg_expect_str(path, line_no, key, val, err, errlen)) return false;
        if (!p36_cfg_valid_kv_type(val->str)) {
            p36_cfg_err(err, errlen,
                        "%s:%d: invalid value '%s' for '%s' (expected f16, q8_0, q4_0, sealkv4, or sealkv2)",
                        path, line_no, val->str, key);
            return false;
        }
        char *copy = p36_cfg_strdup(val->str);
        if (!copy) {
            p36_cfg_err(err, errlen, "%s:%d: out of memory", path, line_no);
            return false;
        }
        if (id == P36_CK_CACHE_TYPE_K) p36_cfg_replace_str(&d->has_cache_type_k, &d->cache_type_k, copy);
        else p36_cfg_replace_str(&d->has_cache_type_v, &d->cache_type_v, copy);
        return true;
    }
    case P36_CK_CTX:
        if (val->kind == P36_TV_STR) {
            if (!strcmp(val->str, "auto")) {
                d->has_ctx = true;
                d->ctx_auto = true;
                d->ctx_size = 0;
                return true;
            }
            p36_cfg_err(err, errlen, "%s:%d: invalid value '%s' for 'ctx' (expected positive integer or \"auto\")",
                        path, line_no, val->str);
            return false;
        }
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, P36_CONFIG_CONTEXT_MAX, &iv, err, errlen))
            return false;
        d->has_ctx = true;
        d->ctx_auto = false;
        d->ctx_size = (int)iv;
        return true;
    case P36_CK_PORT:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, 65535, &iv, err, errlen)) return false;
        d->has_port = true;
        d->port = (int)iv;
        return true;
    case P36_CK_PREFILL_CHUNK:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, INT_MAX, &iv, err, errlen)) return false;
        d->has_prefill_chunk = true;
        d->prefill_chunk = (uint32_t)iv;
        return true;
    case P36_CK_BATCHED_SESSION:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, INT_MAX, &iv, err, errlen)) return false;
        d->has_batched_session = true;
        d->batched_session = (int)iv;
        return true;
    case P36_CK_MTP_DRAFT:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, INT_MAX, &iv, err, errlen)) return false;
        d->has_mtp_draft = true;
        d->mtp_draft = (int)iv;
        return true;
    case P36_CK_MTP_MARGIN:
        if (!p36_cfg_expect_float(path, line_no, key, val, 0.0, 1000.0, &fv, err, errlen)) return false;
        d->has_mtp_margin = true;
        d->mtp_margin = fv;
        return true;
    case P36_CK_KV_DISK_SPACE_MB:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, INT_MAX, &iv, err, errlen)) return false;
        d->has_kv_disk_space_mb = true;
        d->kv_disk_space_mb = (uint64_t)iv;
        return true;
    case P36_CK_KV_SYSTEM_CHECKPOINT:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_kv_system_checkpoint = true;
        d->kv_system_checkpoint = bv;
        return true;
    case P36_CK_MEM_GUARD_MIB:
        if (!p36_cfg_expect_int(path, line_no, key, val, 0, INT_MAX, &iv, err, errlen)) return false;
        d->has_mem_guard_mib = true;
        d->mem_guard_mib = (int)iv;
        return true;
    case P36_CK_RAM_KV_POOL_MIB:
        if (!p36_cfg_expect_int(path, line_no, key, val, 0, INT_MAX, &iv, err, errlen)) return false;
        d->has_ram_kv_pool_mib = true;
        d->ram_kv_pool_mib = (int)iv;
        return true;
    case P36_CK_EXIT_ON_DEVICE_LOSS:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_exit_on_device_loss = true;
        d->exit_on_device_loss = bv;
        return true;
    case P36_CK_CORS:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_cors = true;
        d->cors = bv;
        return true;
    case P36_CK_METRICS:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_metrics = true;
        d->metrics = bv;
        return true;
    case P36_CK_SLOTS:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_slots = true;
        d->slots = bv;
        return true;
    case P36_CK_WARM_WEIGHTS:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_warm_weights = true;
        d->warm_weights = bv;
        return true;
    case P36_CK_SSD_STREAMING:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_ssd_streaming = true;
        d->ssd_streaming = bv;
        return true;
    case P36_CK_AUTO:
        if (!p36_cfg_expect_bool(path, line_no, key, val, &bv, err, errlen)) return false;
        d->has_auto = true;
        d->auto_plan = bv;
        return true;
    case P36_CK_THREADS:
        if (!p36_cfg_expect_int(path, line_no, key, val, 1, INT_MAX, &iv, err, errlen)) return false;
        d->has_threads = true;
        d->threads = (int)iv;
        return true;
    case P36_CK_TEMP:
        if (!p36_cfg_expect_float(path, line_no, key, val, 0.0, 100.0, &fv, err, errlen)) return false;
        d->has_temp = true;
        d->temp = fv;
        return true;
    case P36_CK_TOP_K:
        if (!p36_cfg_expect_int(path, line_no, key, val, 0, INT_MAX, &iv, err, errlen)) return false;
        d->has_top_k = true;
        d->top_k = (int)iv;
        return true;
    case P36_CK_TOP_P:
        if (!p36_cfg_expect_float(path, line_no, key, val, 0.0, 1.0, &fv, err, errlen)) return false;
        d->has_top_p = true;
        d->top_p = fv;
        return true;
    case P36_CK_MIN_P:
        if (!p36_cfg_expect_float(path, line_no, key, val, 0.0, 1.0, &fv, err, errlen)) return false;
        d->has_min_p = true;
        d->min_p = fv;
        return true;
    case P36_CK_REPEAT_PENALTY:
        if (!p36_cfg_expect_float(path, line_no, key, val, 0.5, 2.0, &fv, err, errlen)) return false;
        d->has_repeat_penalty = true;
        d->repeat_penalty = fv;
        return true;
    default:
        return false;
    }
}

static inline void p36_cfg_apply_layer(p36_config_data *dst, const p36_config_data *src) {
    if (!src) return;
    if (src->has_model) p36_cfg_replace_str(&dst->has_model, &dst->model, p36_cfg_strdup(src->model));
    if (src->has_host) p36_cfg_replace_str(&dst->has_host, &dst->host, p36_cfg_strdup(src->host));
    if (src->has_port) { dst->has_port = true; dst->port = src->port; }
    if (src->has_ctx) {
        dst->has_ctx = true;
        dst->ctx_auto = src->ctx_auto;
        dst->ctx_size = src->ctx_size;
    }
    if (src->has_cache_type_k) p36_cfg_replace_str(&dst->has_cache_type_k, &dst->cache_type_k, p36_cfg_strdup(src->cache_type_k));
    if (src->has_cache_type_v) p36_cfg_replace_str(&dst->has_cache_type_v, &dst->cache_type_v, p36_cfg_strdup(src->cache_type_v));
    if (src->has_prefill_chunk) { dst->has_prefill_chunk = true; dst->prefill_chunk = src->prefill_chunk; }
    if (src->has_batched_session) { dst->has_batched_session = true; dst->batched_session = src->batched_session; }
    if (src->has_mtp_draft) { dst->has_mtp_draft = true; dst->mtp_draft = src->mtp_draft; }
    if (src->has_mtp_margin) { dst->has_mtp_margin = true; dst->mtp_margin = src->mtp_margin; }
    if (src->has_vision) p36_cfg_replace_str(&dst->has_vision, &dst->vision, p36_cfg_strdup(src->vision));
    if (src->has_mtp) p36_cfg_replace_str(&dst->has_mtp, &dst->mtp, p36_cfg_strdup(src->mtp));
    if (src->has_chat_template) p36_cfg_replace_str(&dst->has_chat_template, &dst->chat_template, p36_cfg_strdup(src->chat_template));
    if (src->has_kv_disk_dir) p36_cfg_replace_str(&dst->has_kv_disk_dir, &dst->kv_disk_dir, p36_cfg_strdup(src->kv_disk_dir));
    if (src->has_kv_disk_space_mb) { dst->has_kv_disk_space_mb = true; dst->kv_disk_space_mb = src->kv_disk_space_mb; }
    if (src->has_kv_system_checkpoint) {
        dst->has_kv_system_checkpoint = true;
        dst->kv_system_checkpoint = src->kv_system_checkpoint;
    }
    if (src->has_mem_guard_mib) { dst->has_mem_guard_mib = true; dst->mem_guard_mib = src->mem_guard_mib; }
    if (src->has_ram_kv_pool_mib) { dst->has_ram_kv_pool_mib = true; dst->ram_kv_pool_mib = src->ram_kv_pool_mib; }
    if (src->has_exit_on_device_loss) {
        dst->has_exit_on_device_loss = true;
        dst->exit_on_device_loss = src->exit_on_device_loss;
    }
    if (src->has_cors) { dst->has_cors = true; dst->cors = src->cors; }
    if (src->has_cors_origin) {
        p36_cfg_replace_str(&dst->has_cors_origin, &dst->cors_origin, p36_cfg_strdup(src->cors_origin));
        dst->has_cors = true;
        dst->cors = true;
    }
    if (src->has_api_key_file) p36_cfg_replace_str(&dst->has_api_key_file, &dst->api_key_file, p36_cfg_strdup(src->api_key_file));
    if (src->has_metrics) { dst->has_metrics = true; dst->metrics = src->metrics; }
    if (src->has_slots) { dst->has_slots = true; dst->slots = src->slots; }
    if (src->has_warm_weights) { dst->has_warm_weights = true; dst->warm_weights = src->warm_weights; }
    if (src->has_ssd_streaming) { dst->has_ssd_streaming = true; dst->ssd_streaming = src->ssd_streaming; }
    if (src->has_threads) { dst->has_threads = true; dst->threads = src->threads; }
    if (src->has_temp) { dst->has_temp = true; dst->temp = src->temp; }
    if (src->has_top_k) { dst->has_top_k = true; dst->top_k = src->top_k; }
    if (src->has_top_p) { dst->has_top_p = true; dst->top_p = src->top_p; }
    if (src->has_min_p) { dst->has_min_p = true; dst->min_p = src->min_p; }
    if (src->has_repeat_penalty) { dst->has_repeat_penalty = true; dst->repeat_penalty = src->repeat_penalty; }
    if (src->has_alias) p36_cfg_replace_str(&dst->has_alias, &dst->alias, p36_cfg_strdup(src->alias));
    if (src->has_models_dir) p36_cfg_replace_str(&dst->has_models_dir, &dst->models_dir, p36_cfg_strdup(src->models_dir));
    if (src->has_vision_dir) p36_cfg_replace_str(&dst->has_vision_dir, &dst->vision_dir, p36_cfg_strdup(src->vision_dir));
    if (src->has_trace) p36_cfg_replace_str(&dst->has_trace, &dst->trace, p36_cfg_strdup(src->trace));
    if (src->has_auto) { dst->has_auto = true; dst->auto_plan = src->auto_plan; }
}

static inline bool p36_config_load_file(const char *path, const char *profile_name,
                                        p36_config_data *out, char *err, size_t errlen) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!path || !path[0]) {
        p36_cfg_err(err, errlen, "empty --config path");
        return false;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        p36_cfg_err(err, errlen, "cannot open config file '%s': %s", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fileno(fp), &st) == 0 && S_ISDIR(st.st_mode)) {
        fclose(fp);
        p36_cfg_err(err, errlen, "cannot open config file '%s': Is a directory", path);
        return false;
    }

    char *buf = (char *)malloc(P36_CONFIG_MAX_FILE_BYTES + 2u);
    if (!buf) {
        fclose(fp);
        p36_cfg_err(err, errlen, "out of memory reading '%s'", path);
        return false;
    }
    size_t total = 0;
    while (total <= P36_CONFIG_MAX_FILE_BYTES) {
        size_t n = fread(buf + total, 1, P36_CONFIG_MAX_FILE_BYTES + 1u - total, fp);
        total += n;
        if (n == 0) break;
    }
    bool read_err = ferror(fp) != 0;
    fclose(fp);
    if (read_err) {
        free(buf);
        p36_cfg_err(err, errlen, "error reading config file '%s': %s", path, strerror(errno));
        return false;
    }
    if (total > P36_CONFIG_MAX_FILE_BYTES) {
        free(buf);
        p36_cfg_err(err, errlen, "%s:1: config file exceeds %u byte limit",
                    path, P36_CONFIG_MAX_FILE_BYTES);
        return false;
    }
    buf[total] = '\0';

    /* Reject embedded NUL bytes with line number. */
    const void *nul = memchr(buf, '\0', total);
    if (nul) {
        int line_no = 1;
        for (const char *c = buf; c < (const char *)nul; c++) {
            if (*c == '\n') line_no++;
        }
        free(buf);
        p36_cfg_err(err, errlen, "%s:%d: unexpected NUL byte", path, line_no);
        return false;
    }

    char *toml_dir = p36_cfg_dirname(path);
    p36_config_section *sections = (p36_config_section *)calloc(
        P36_CONFIG_MAX_SECTIONS, sizeof(*sections));
    if (!toml_dir || !sections) {
        free(toml_dir);
        free(sections);
        free(buf);
        p36_cfg_err(err, errlen, "out of memory parsing '%s'", path);
        return false;
    }

    size_t n_sections = 0;
    int default_idx = -1;
    p36_config_section *cur_sec = NULL;
    bool ok = true;
    int line_no = 1;
    const char *cursor = buf;
    const char *buf_end = buf + total;

    while (cursor < buf_end) {
        const char *eol = (const char *)memchr(cursor, '\n', (size_t)(buf_end - cursor));
        size_t raw_len = eol ? (size_t)(eol - cursor) : (size_t)(buf_end - cursor);
        size_t len = raw_len;
        if (len > 0 && cursor[len - 1] == '\r') len--;
        if (len > P36_CONFIG_MAX_LINE_BYTES) {
            p36_cfg_err(err, errlen, "%s:%d: line exceeds %u byte limit",
                        path, line_no, P36_CONFIG_MAX_LINE_BYTES);
            ok = false;
            break;
        }

        char line[P36_CONFIG_MAX_LINE_BYTES + 1u];
        memcpy(line, cursor, len);
        line[len] = '\0';

        const char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') {
            goto next_line;
        }

        if (*p == '[') {
            if (p[1] == '[') {
                p36_cfg_err(err, errlen, "%s:%d: arrays of tables ('[[...]]') are not supported",
                            path, line_no);
                ok = false;
                break;
            }
            const char *close = strchr(p + 1, ']');
            if (!close) {
                p36_cfg_err(err, errlen, "%s:%d: unterminated section header", path, line_no);
                ok = false;
                break;
            }
            const char *after = close + 1;
            while (*after == ' ' || *after == '\t') after++;
            if (*after != '\0' && *after != '#') {
                p36_cfg_err(err, errlen, "%s:%d: unexpected trailing characters after section header",
                            path, line_no);
                ok = false;
                break;
            }
            const char *s0 = p + 1;
            const char *s1 = close;
            while (s0 < s1 && (*s0 == ' ' || *s0 == '\t')) s0++;
            while (s1 > s0 && (s1[-1] == ' ' || s1[-1] == '\t')) s1--;
            size_t slen = (size_t)(s1 - s0);
            if (slen == 0) {
                p36_cfg_err(err, errlen, "%s:%d: empty section header", path, line_no);
                ok = false;
                break;
            }
            if (slen >= sizeof(sections[0].name) + 8u) {
                p36_cfg_err(err, errlen, "%s:%d: section name too long", path, line_no);
                ok = false;
                break;
            }
            char sec_hdr[144];
            memcpy(sec_hdr, s0, slen);
            sec_hdr[slen] = '\0';

            if (!strcmp(sec_hdr, "default")) {
                if (default_idx >= 0) {
                    p36_cfg_err(err, errlen, "%s:%d: duplicate section '[default]'", path, line_no);
                    ok = false;
                    break;
                }
                if (n_sections >= P36_CONFIG_MAX_SECTIONS) {
                    p36_cfg_err(err, errlen, "%s:%d: too many sections (max %u)",
                                path, line_no, P36_CONFIG_MAX_SECTIONS);
                    ok = false;
                    break;
                }
                default_idx = (int)n_sections;
                cur_sec = &sections[n_sections++];
                cur_sec->is_default = true;
                snprintf(cur_sec->name, sizeof(cur_sec->name), "default");
            } else if (!strncmp(sec_hdr, "profile.", 8)) {
                const char *pname = sec_hdr + 8;
                if (!pname[0]) {
                    p36_cfg_err(err, errlen, "%s:%d: empty profile name in '[%s]'",
                                path, line_no, sec_hdr);
                    ok = false;
                    break;
                }
                if (strchr(pname, '.')) {
                    p36_cfg_err(err, errlen, "%s:%d: nested tables are not supported ('[%s]')",
                                path, line_no, sec_hdr);
                    ok = false;
                    break;
                }
                for (const char *q = pname; *q; q++) {
                    if (!p36_cfg_is_ident_char((unsigned char)*q)) {
                        p36_cfg_err(err, errlen, "%s:%d: invalid profile name '%s'",
                                    path, line_no, pname);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                size_t plen = strlen(pname);
                if (plen >= sizeof(sections[0].name)) {
                    p36_cfg_err(err, errlen, "%s:%d: profile name '%s' too long",
                                path, line_no, pname);
                    ok = false;
                    break;
                }
                for (size_t si = 0; si < n_sections; si++) {
                    if (!sections[si].is_default && !strcmp(sections[si].name, pname)) {
                        p36_cfg_err(err, errlen, "%s:%d: duplicate section '[profile.%s]'",
                                    path, line_no, pname);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                if (n_sections >= P36_CONFIG_MAX_SECTIONS) {
                    p36_cfg_err(err, errlen, "%s:%d: too many sections (max %u)",
                                path, line_no, P36_CONFIG_MAX_SECTIONS);
                    ok = false;
                    break;
                }
                cur_sec = &sections[n_sections++];
                cur_sec->is_default = false;
                memcpy(cur_sec->name, pname, plen + 1u);
            } else {
                if (strchr(sec_hdr, '.')) {
                    p36_cfg_err(err, errlen, "%s:%d: nested tables are not supported ('[%s]')",
                                path, line_no, sec_hdr);
                } else {
                    p36_cfg_err(err, errlen,
                                "%s:%d: unknown section '[%s]' (expected [default] or [profile.<name>])",
                                path, line_no, sec_hdr);
                }
                ok = false;
                break;
            }
            goto next_line;
        }

        if (!cur_sec) {
            p36_cfg_err(err, errlen,
                        "%s:%d: key outside section (expected [default] or [profile.<name>])",
                        path, line_no);
            ok = false;
            break;
        }

        {
            const char *k0 = p;
            while (p36_cfg_is_ident_char((unsigned char)*p)) p++;
            size_t klen = (size_t)(p - k0);
            if (klen == 0) {
                p36_cfg_err(err, errlen, "%s:%d: expected key name", path, line_no);
                ok = false;
                break;
            }
            if (klen >= 64u) {
                p36_cfg_err(err, errlen, "%s:%d: key name too long", path, line_no);
                ok = false;
                break;
            }
            char key[64];
            memcpy(key, k0, klen);
            key[klen] = '\0';

            while (*p == ' ' || *p == '\t') p++;
            if (*p == '.') {
                p36_cfg_err(err, errlen, "%s:%d: nested/dotted keys are not supported", path, line_no);
                ok = false;
                break;
            }
            if (*p != '=') {
                p36_cfg_err(err, errlen, "%s:%d: expected '=' after key '%s'", path, line_no, key);
                ok = false;
                break;
            }
            p++;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '\0' || *p == '#') {
                p36_cfg_err(err, errlen, "%s:%d: missing value for key '%s'", path, line_no, key);
                ok = false;
                break;
            }

            p36_toml_val val;
            if (!p36_cfg_parse_value(path, line_no, &p, key, &val, err, errlen)) {
                ok = false;
                break;
            }
            bool stored = p36_cfg_store_entry(path, line_no, toml_dir, cur_sec, key, &val, err, errlen);
            free(val.str);
            if (!stored) {
                ok = false;
                break;
            }
        }

    next_line:
        if (!eol) break;
        cursor = eol + 1;
        line_no++;
    }

    int profile_idx = -1;
    if (ok && profile_name != NULL) {
        if (!profile_name[0]) {
            p36_cfg_err(err, errlen, "%s:1: empty --profile name", path);
            ok = false;
        } else {
            for (size_t si = 0; si < n_sections; si++) {
                if (!sections[si].is_default && !strcmp(sections[si].name, profile_name)) {
                    profile_idx = (int)si;
                    break;
                }
            }
            if (profile_idx < 0) {
                p36_cfg_err(err, errlen, "%s:1: profile '%s' not found", path, profile_name);
                ok = false;
            }
        }
    }

    if (ok) {
        if (default_idx >= 0) p36_cfg_apply_layer(out, &sections[default_idx].data);
        if (profile_idx >= 0) p36_cfg_apply_layer(out, &sections[profile_idx].data);
    }

    for (size_t si = 0; si < n_sections; si++) {
        p36_config_free(&sections[si].data);
    }
    free(sections);
    free(toml_dir);
    free(buf);
    if (!ok) p36_config_free(out);
    return ok;
}

/* ---- Environment-variable precedence helpers (shared by p36-server & tests) ---- */

static inline bool p36_config_env_mem_guard_mib(int *out_mib) {
    const char *env = getenv("P36_MEM_GUARD_MIB");
    if (!env || !env[0] || !isdigit((unsigned char)env[0])) return false;
    uint64_t v = 0;
    for (const char *p = env; *p; p++) {
        if (!isdigit((unsigned char)*p)) return false;
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (uint64_t)P36_CONFIG_GUARD_MIB_MAX ||
            v * 10ULL + d > (uint64_t)P36_CONFIG_GUARD_MIB_MAX) {
            return false;
        }
        v = v * 10ULL + d;
    }
    if (out_mib) *out_mib = (int)v;
    return true;
}

static inline bool p36_config_env_pos_int(const char *name, long long maxv, long long *out) {
    const char *env = getenv(name);
    if (!env || !env[0]) return false;
    char *end = NULL;
    errno = 0;
    long long v = strtoll(env, &end, 10);
    if (errno == ERANGE || end == env || *end != '\0' || v <= 0 || v > maxv) return false;
    if (out) *out = v;
    return true;
}

static inline bool p36_config_env_threads(int *out_threads) {
    long long v = 0;
    if (!p36_config_env_pos_int("P36_THREADS", INT_MAX, &v)) return false;
    if (out_threads) *out_threads = (int)v;
    return true;
}

static inline bool p36_config_env_prefill_chunk(bool is_cpu, uint32_t *out_chunk) {
    long long v = 0;
    const char *name = is_cpu ? "P36_CPU_PREFILL_CHUNK" : "P36_VK_PREFILL_CHUNK";
    if (!p36_config_env_pos_int(name, INT_MAX, &v)) return false;
    if (out_chunk) *out_chunk = (uint32_t)v;
    return true;
}

static inline bool p36_config_env_chat_template(const char **out_path) {
    const char *env = getenv("P36_CHAT_TEMPLATE");
    if (!env || !env[0]) return false;
    if (out_path) *out_path = env;
    return true;
}

/* Resolve full precedence (CLI > env > TOML > defaults) into a standalone p36_config_data. */
static inline void p36_config_resolve(p36_config_data *out, const p36_config_data *cli,
                                      const p36_config_data *toml, bool is_cpu) {
    p36_config_free(out);
    /* Built-in defaults */
    out->has_host = true;
    out->host = p36_cfg_strdup("127.0.0.1");
    out->has_port = true;
    out->port = P36_CONFIG_DEFAULT_PORT;
    out->has_ctx = true;
    out->ctx_auto = false;
    out->ctx_size = P36_CONFIG_DEFAULT_CTX;
    out->has_mtp_draft = true;
    out->mtp_draft = 1;
    out->has_mtp_margin = true;
    out->mtp_margin = 3.0f;
    out->has_mem_guard_mib = true;
    out->mem_guard_mib = P36_CONFIG_DEFAULT_GUARD_MIB;
    out->has_slots = true;
    out->slots = true;
    out->has_auto = true;
    out->auto_plan = false;

    /* Layer 1: TOML (profile merged over [default]) */
    p36_cfg_apply_layer(out, toml);

    /* Layer 2: Environment variables override TOML and defaults */
    {
        int mg = 0;
        if (p36_config_env_mem_guard_mib(&mg)) {
            out->has_mem_guard_mib = true;
            out->mem_guard_mib = mg;
        }
        int th = 0;
        if (p36_config_env_threads(&th)) {
            out->has_threads = true;
            out->threads = th;
        }
        uint32_t pc = 0;
        if (p36_config_env_prefill_chunk(is_cpu, &pc)) {
            out->has_prefill_chunk = true;
            out->prefill_chunk = pc;
        }
        const char *ct = NULL;
        if (p36_config_env_chat_template(&ct)) {
            p36_cfg_replace_str(&out->has_chat_template, &out->chat_template, p36_cfg_strdup(ct));
        }
    }

    /* Layer 3: Explicit CLI flags override env, TOML, and defaults */
    p36_cfg_apply_layer(out, cli);
}

#endif
