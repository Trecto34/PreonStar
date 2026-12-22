/* Fuzz harness for BCQ bcq.json manifest parsing and validation matching
 * bcq_jcur / bcq_parse_manifest / p36_bcq_engine_load in src/core/core_bcq.inc
 * and p36_bcq_ple_expected_size in src/core/p36_bcq_ple_check.h. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BCQ_MAX_LAYER 64u
#define BCQ_QWEN4_N_LAYER 40u
#define BCQ_QWEN4_N_VOCAB 248320u
#define BCQ_INKLING2_N_LAYER 24u
#define BCQ_INKLING2_N_VOCAB 200058u
#define BCQ_JSON_MAX_DEPTH 256
#define BCQ_FUZZ_MAX_BYTES (1u << 20)

typedef struct {
    const char *p;
    const char *end;
} bcq_jcur;

static void bcq_j_ws(bcq_jcur *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static bool bcq_j_eat(bcq_jcur *c, char ch) {
    bcq_j_ws(c);
    if (c->p < c->end && *c->p == ch) {
        c->p++;
        return true;
    }
    return false;
}

static bool bcq_j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char ch = (unsigned char)p[i];
        uint32_t d;
        if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = 10u + (uint32_t)(ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10u + (uint32_t)(ch - 'A');
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

static bool bcq_utf8_append(char **buf, size_t *len, size_t *cap, uint32_t cp) {
    if (*len + 5 > *cap) {
        size_t ncap = (*cap ? *cap * 2 : 256);
        while (*len + 5 > ncap) ncap *= 2;
        char *nb = realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    char *o = *buf + *len;
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    *len = (size_t)(o - *buf);
    return true;
}

static bool bcq_j_str_buf(bcq_jcur *c, char **buf, size_t *cap, size_t *out_len) {
    bcq_j_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') {
            if (len + 1 > *cap) {
                size_t ncap = (*cap ? *cap * 2 : 256);
                while (len + 1 > ncap) ncap *= 2;
                char *nb = realloc(*buf, ncap);
                if (!nb) return false;
                *buf = nb;
                *cap = ncap;
            }
            (*buf)[len] = '\0';
            if (out_len) *out_len = len;
            return true;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            unsigned char e = (unsigned char)*c->p++;
            uint32_t cp = 0;
            bool is_u = false;
            switch (e) {
            case '"':  ch = '"';  break;
            case '\\': ch = '\\'; break;
            case '/':  ch = '/';  break;
            case 'b':  ch = '\b'; break;
            case 'f':  ch = '\f'; break;
            case 'n':  ch = '\n'; break;
            case 'r':  ch = '\r'; break;
            case 't':  ch = '\t'; break;
            case 'u': {
                if (c->end - c->p < 4 || !bcq_j_hex4(c->p, &cp)) return false;
                c->p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                    uint32_t lo = 0;
                    if (bcq_j_hex4(c->p + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        c->p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                is_u = true;
                break;
            }
            default: return false;
            }
            if (is_u) {
                if (!bcq_utf8_append(buf, &len, cap, cp)) return false;
                continue;
            }
        }
        if (len + 2 > *cap) {
            size_t ncap = (*cap ? *cap * 2 : 256);
            while (len + 2 > ncap) ncap *= 2;
            char *nb = realloc(*buf, ncap);
            if (!nb) return false;
            *buf = nb;
            *cap = ncap;
        }
        (*buf)[len++] = (char)ch;
    }
    return false;
}

static bool bcq_j_str_fixed(bcq_jcur *c, char *out, size_t out_sz) {
    char *tmp = NULL;
    size_t cap = 0, len = 0;
    if (!bcq_j_str_buf(c, &tmp, &cap, &len)) {
        free(tmp);
        return false;
    }
    if (len >= out_sz) {
        free(tmp);
        return false;
    }
    memcpy(out, tmp, len + 1);
    free(tmp);
    return true;
}

static bool bcq_j_i64(bcq_jcur *c, int64_t *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    long long v = strtoll(c->p, &endp, 10);
    if (endp == c->p || endp > c->end) return false;
    c->p = endp;
    *out = (int64_t)v;
    return true;
}

static bool bcq_j_f64(bcq_jcur *c, double *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    double v = strtod(c->p, &endp);
    if (endp == c->p || endp > c->end) return false;
    c->p = endp;
    *out = v;
    return true;
}

static bool bcq_j_bool(bcq_jcur *c, bool *out) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = true;
        return true;
    }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = false;
        return true;
    }
    return false;
}

static bool bcq_j_null(bcq_jcur *c) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) {
        c->p += 4;
        return true;
    }
    return false;
}

static bool bcq_j_skip_depth(bcq_jcur *c, int depth) {
    if (depth >= BCQ_JSON_MAX_DEPTH) return false;
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            char x = *c->p++;
            if (x == '"') return true;
            if (x == '\\') {
                if (c->p >= c->end) return false;
                c->p++;
            }
        }
        return false;
    }
    if (ch == '{') {
        c->p++;
        if (bcq_j_eat(c, '}')) return true;
        for (;;) {
            if (!bcq_j_skip_depth(c, depth + 1) ||
                !bcq_j_eat(c, ':') ||
                !bcq_j_skip_depth(c, depth + 1)) {
                return false;
            }
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        if (bcq_j_eat(c, ']')) return true;
        for (;;) {
            if (!bcq_j_skip_depth(c, depth + 1)) return false;
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, ']');
        }
    }
    if (ch == 't') {
        if (c->end - c->p < 4 || memcmp(c->p, "true", 4) != 0) return false;
        c->p += 4;
        return true;
    }
    if (ch == 'f') {
        if (c->end - c->p < 5 || memcmp(c->p, "false", 5) != 0) return false;
        c->p += 5;
        return true;
    }
    if (ch == 'n') {
        if (c->end - c->p < 4 || memcmp(c->p, "null", 4) != 0) return false;
        c->p += 4;
        return true;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        char *endp = NULL;
        (void)strtod(c->p, &endp);
        if (endp == c->p || endp > c->end) return false;
        c->p = endp;
        return true;
    }
    return false;
}

typedef struct {
    char name[128];
    char file[64];
    char key[160];
    char codec[16];
    char dtype[16];
    char signs_key[64];
    uint32_t codec_id;
    uint32_t hi_off_w;
    uint32_t sc_off_w;
    uint32_t lpr;
    uint64_t nbytes;
    uint64_t shape[4];
    uint32_t ndim;
    bool rotate;
    bool host_only;
    bool has_negative_int;
    bool shape_overflow;
} bcq_tmeta;

typedef struct {
    uint32_t layer;
    char experts_file[64];
    char gu_signs_key[64];
    char dn_signs_key[64];
    bool gu_rot;
    bool dn_rot;
    uint64_t blob_bytes;
    bool has_negative_int;
    bool has_override;
} bcq_lmeta;

typedef struct {
    int64_t format_version;
    char arch[64];
    char layout[32];
    int64_t scale_group_size;
    int64_t rot_block_size;
    uint32_t n_layers;

    double nf4[16];
    double cb_gu_pv2[16][2];
    double cb_gu_pv25[32][2];
    double cb_dn_pv2[16][2];
    double cb_dn_pv25[32][2];
    double cb_gu_pv3[64][2];
    double cb_dn_pv3[64][2];
    bool has_cb;

    bool has_ple;
    char ple_file[64];
    char ple_codec[16];
    uint64_t ple_rows;
    uint32_t ple_dim;
    uint32_t ple_row_bytes;
    uint64_t ple_size_bytes;
    uint64_t ple_offset;

    bool has_fh;
    uint32_t fh_n_clusters;
    uint32_t fh_cluster_size;
    char fh_centroids_key[64];
    char fh_perm_key[64];

    bool has_hb;
    uint32_t hb_n_hot;
    char hb_cold[64];
    char hb_perm_key[64];

    bcq_tmeta *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;

    bcq_lmeta layers[BCQ_MAX_LAYER];
    uint32_t n_layer_entries;
    uint64_t json_bytes;

    bool has_negative_int;
    bool has_layer_override;
    bool has_bad_layer_index;
} bcq_manifest;

static bool bcq_parse_f64_1d(bcq_jcur *c, double *out, uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_f64(c, &out[i])) return false;
    }
    return bcq_j_eat(c, ']');
}

static bool bcq_parse_f64_2d(bcq_jcur *c, double out[][2], uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_eat(c, '[') || !bcq_j_f64(c, &out[i][0]) ||
            !bcq_j_eat(c, ',') || !bcq_j_f64(c, &out[i][1]) || !bcq_j_eat(c, ']'))
            return false;
    }
    return bcq_j_eat(c, ']');
}

static void bcq_manifest_free(bcq_manifest *mf) {
    if (!mf) return;
    free(mf->tensors);
    mf->tensors = NULL;
    mf->n_tensors = 0;
    mf->cap_tensors = 0;
}

static bool bcq_parse_i64_u32(bcq_jcur *c, uint32_t *out, bool *neg_flag) {
    int64_t iv = 0;
    if (!bcq_j_i64(c, &iv)) return false;
    if (iv < 0 || iv > (int64_t)UINT32_MAX) {
        if (neg_flag) *neg_flag = true;
        *out = 0;
        return true;
    }
    *out = (uint32_t)iv;
    return true;
}

static bool bcq_parse_i64_u64(bcq_jcur *c, uint64_t *out, bool *neg_flag) {
    int64_t iv = 0;
    if (!bcq_j_i64(c, &iv)) return false;
    if (iv < 0) {
        if (neg_flag) *neg_flag = true;
        *out = 0;
        return true;
    }
    *out = (uint64_t)iv;
    return true;
}

static bool bcq_parse_manifest_mem(bcq_manifest *mf, const char *jtxt, size_t jlen) {
    memset(mf, 0, sizeof(*mf));
    if (!jtxt) return false;
    mf->json_bytes = (uint64_t)jlen;

    bcq_jcur c = { jtxt, jtxt + jlen };
    char *kbuf = NULL, *fbuf = NULL, *sbuf = NULL;
    size_t kcap = 0, klen = 0, fcap = 0, flen = 0, scap = 0, slen = 0;
    bool ok = bcq_j_eat(&c, '{');
    if (ok && !bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) {
                ok = false;
                break;
            }
            if (strcmp(kbuf, "format_version") == 0) {
                ok = bcq_j_i64(&c, &mf->format_version);
            } else if (strcmp(kbuf, "arch") == 0) {
                ok = bcq_j_str_fixed(&c, mf->arch, sizeof(mf->arch));
            } else if (strcmp(kbuf, "layout") == 0) {
                ok = bcq_j_str_fixed(&c, mf->layout, sizeof(mf->layout));
            } else if (strcmp(kbuf, "scale_group_size") == 0) {
                ok = bcq_j_i64(&c, &mf->scale_group_size);
            } else if (strcmp(kbuf, "rot_block_size") == 0) {
                ok = bcq_j_i64(&c, &mf->rot_block_size);
            } else if (strcmp(kbuf, "n_layers") == 0) {
                ok = bcq_parse_i64_u32(&c, &mf->n_layers, &mf->has_negative_int);
            } else if (strcmp(kbuf, "codebooks") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                            ok = false;
                            break;
                        }
                        if (strcmp(fbuf, "nf4") == 0) ok = bcq_parse_f64_1d(&c, mf->nf4, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv2, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv25, 32);
                        else if (strcmp(fbuf, "cb_down_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv2, 16);
                        else if (strcmp(fbuf, "cb_down_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv25, 32);
                        else if (strcmp(fbuf, "cb_gate_up_pv3") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv3, 64);
                        else if (strcmp(fbuf, "cb_down_pv3") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv3, 64);
                        else ok = bcq_j_skip_depth(&c, 0);
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
                mf->has_cb = ok;
            } else if (strcmp(kbuf, "ple_ngram") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_ple = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                                ok = false;
                                break;
                            }
                            if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, mf->ple_file, sizeof(mf->ple_file));
                            else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, mf->ple_codec, sizeof(mf->ple_codec));
                            else if (strcmp(fbuf, "rows") == 0) ok = bcq_parse_i64_u64(&c, &mf->ple_rows, &mf->has_negative_int);
                            else if (strcmp(fbuf, "dim") == 0) ok = bcq_parse_i64_u32(&c, &mf->ple_dim, &mf->has_negative_int);
                            else if (strcmp(fbuf, "row_bytes") == 0) ok = bcq_parse_i64_u32(&c, &mf->ple_row_bytes, &mf->has_negative_int);
                            else if (strcmp(fbuf, "offset") == 0) ok = bcq_parse_i64_u64(&c, &mf->ple_offset, &mf->has_negative_int);
                            else if (strcmp(fbuf, "size_bytes") == 0) ok = bcq_parse_i64_u64(&c, &mf->ple_size_bytes, &mf->has_negative_int);
                            else ok = bcq_j_skip_depth(&c, 0);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_ple = ok && mf->ple_file[0] != '\0';
                }
            } else if (strcmp(kbuf, "flashhead") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_fh = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                                ok = false;
                                break;
                            }
                            if (strcmp(fbuf, "n_clusters") == 0) ok = bcq_parse_i64_u32(&c, &mf->fh_n_clusters, &mf->has_negative_int);
                            else if (strcmp(fbuf, "cluster_size") == 0) ok = bcq_parse_i64_u32(&c, &mf->fh_cluster_size, &mf->has_negative_int);
                            else if (strcmp(fbuf, "centroids_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_centroids_key, sizeof(mf->fh_centroids_key));
                            else if (strcmp(fbuf, "perm_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_perm_key, sizeof(mf->fh_perm_key));
                            else ok = bcq_j_skip_depth(&c, 0);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_fh = ok && mf->fh_n_clusters > 0 && mf->fh_cluster_size > 0 &&
                                 mf->fh_centroids_key[0] != '\0' && mf->fh_perm_key[0] != '\0';
                }
            } else if (strcmp(kbuf, "head_bucket") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                            ok = false;
                            break;
                        }
                        if (strcmp(fbuf, "n_hot") == 0) ok = bcq_parse_i64_u32(&c, &mf->hb_n_hot, &mf->has_negative_int);
                        else if (strcmp(fbuf, "cold") == 0) ok = bcq_j_str_fixed(&c, mf->hb_cold, sizeof(mf->hb_cold));
                        else if (strcmp(fbuf, "perm_key") == 0) ok = bcq_j_str_fixed(&c, mf->hb_perm_key, sizeof(mf->hb_perm_key));
                        else ok = bcq_j_skip_depth(&c, 0);
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
                mf->has_hb = ok && mf->hb_n_hot > 0 && mf->hb_n_hot < BCQ_QWEN4_N_VOCAB &&
                             mf->hb_cold[0] != '\0' && mf->hb_perm_key[0] != '\0';
            } else if (strcmp(kbuf, "tensors") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        bcq_tmeta tm;
                        memset(&tm, 0, sizeof(tm));
                        if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':') || !bcq_j_eat(&c, '{')) {
                            ok = false;
                            break;
                        }
                        if (slen >= sizeof(tm.name)) {
                            ok = false;
                            break;
                        }
                        memcpy(tm.name, sbuf, slen + 1);
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                                    ok = false;
                                    break;
                                }
                                if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, tm.file, sizeof(tm.file));
                                else if (strcmp(fbuf, "key") == 0) ok = bcq_j_str_fixed(&c, tm.key, sizeof(tm.key));
                                else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, tm.codec, sizeof(tm.codec));
                                else if (strcmp(fbuf, "dtype") == 0) ok = bcq_j_str_fixed(&c, tm.dtype, sizeof(tm.dtype));
                                else if (strcmp(fbuf, "signs_key") == 0) {
                                    if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, tm.signs_key, sizeof(tm.signs_key));
                                } else if (strcmp(fbuf, "codec_id") == 0) ok = bcq_parse_i64_u32(&c, &tm.codec_id, &tm.has_negative_int);
                                else if (strcmp(fbuf, "hi_off_words") == 0) ok = bcq_parse_i64_u32(&c, &tm.hi_off_w, &tm.has_negative_int);
                                else if (strcmp(fbuf, "sc_off_words") == 0) ok = bcq_parse_i64_u32(&c, &tm.sc_off_w, &tm.has_negative_int);
                                else if (strcmp(fbuf, "lpr") == 0) ok = bcq_parse_i64_u32(&c, &tm.lpr, &tm.has_negative_int);
                                else if (strcmp(fbuf, "nbytes") == 0) ok = bcq_parse_i64_u64(&c, &tm.nbytes, &tm.has_negative_int);
                                else if (strcmp(fbuf, "rotate") == 0) ok = bcq_j_bool(&c, &tm.rotate);
                                else if (strcmp(fbuf, "host_only") == 0) ok = bcq_j_bool(&c, &tm.host_only);
                                else if (strcmp(fbuf, "shape") == 0) {
                                    ok = bcq_j_eat(&c, '[');
                                    if (ok && !bcq_j_eat(&c, ']')) {
                                        for (;;) {
                                            uint64_t dv = 0;
                                            if (!bcq_parse_i64_u64(&c, &dv, &tm.has_negative_int)) {
                                                ok = false;
                                                break;
                                            }
                                            if (tm.ndim < 4) tm.shape[tm.ndim++] = dv;
                                            else tm.shape_overflow = true;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, ']');
                                            break;
                                        }
                                    }
                                } else ok = bcq_j_skip_depth(&c, 0);
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (mf->n_tensors == mf->cap_tensors) {
                            uint32_t ncap = mf->cap_tensors ? mf->cap_tensors * 2u : 64u;
                            bcq_tmeta *nt = realloc(mf->tensors, (size_t)ncap * sizeof(*mf->tensors));
                            if (!nt) {
                                ok = false;
                                break;
                            }
                            mf->tensors = nt;
                            mf->cap_tensors = ncap;
                        }
                        mf->tensors[mf->n_tensors++] = tm;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
            } else if (strcmp(kbuf, "layers") == 0) {
                ok = bcq_j_eat(&c, '[');
                if (ok && !bcq_j_eat(&c, ']')) {
                    for (;;) {
                        bcq_lmeta lm;
                        memset(&lm, 0, sizeof(lm));
                        if (!bcq_j_eat(&c, '{')) {
                            ok = false;
                            break;
                        }
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                                    ok = false;
                                    break;
                                }
                                if (strcmp(fbuf, "layer") == 0) ok = bcq_parse_i64_u32(&c, &lm.layer, &lm.has_negative_int);
                                else if (strcmp(fbuf, "experts_file") == 0) ok = bcq_j_str_fixed(&c, lm.experts_file, sizeof(lm.experts_file));
                                else if (strcmp(fbuf, "blob_bytes") == 0) ok = bcq_parse_i64_u64(&c, &lm.blob_bytes, &lm.has_negative_int);
                                else if (strcmp(fbuf, "gate_up") == 0 || strcmp(fbuf, "down") == 0) {
                                    bool is_gu = (fbuf[0] == 'g');
                                    ok = bcq_j_eat(&c, '{');
                                    if (ok && !bcq_j_eat(&c, '}')) {
                                        for (;;) {
                                            if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':')) {
                                                ok = false;
                                                break;
                                            }
                                            if (strcmp(sbuf, "rotate") == 0) ok = bcq_j_bool(&c, is_gu ? &lm.gu_rot : &lm.dn_rot);
                                            else if (strcmp(sbuf, "signs_key") == 0) {
                                                if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, is_gu ? lm.gu_signs_key : lm.dn_signs_key, 64);
                                            } else ok = bcq_j_skip_depth(&c, 0);
                                            if (!ok) break;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, '}');
                                            break;
                                        }
                                    }
                                } else if (strcmp(fbuf, "codebook_overrides") == 0 || strcmp(fbuf, "nf4_levels") == 0) {
                                    if (!bcq_j_null(&c)) {
                                        lm.has_override = true;
                                        mf->has_layer_override = true;
                                        ok = bcq_j_skip_depth(&c, 0);
                                    }
                                } else {
                                    ok = bcq_j_skip_depth(&c, 0);
                                }
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (lm.has_negative_int) mf->has_negative_int = true;
                        if (lm.layer < BCQ_MAX_LAYER) {
                            mf->layers[lm.layer] = lm;
                            mf->n_layer_entries++;
                        } else {
                            mf->has_bad_layer_index = true;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, ']');
                        break;
                    }
                }
            } else {
                ok = bcq_j_skip_depth(&c, 0);
            }
            if (!ok) break;
            if (bcq_j_eat(&c, ',')) continue;
            ok = bcq_j_eat(&c, '}');
            break;
        }
    }
    if (ok) {
        bcq_j_ws(&c);
        if (c.p != c.end) ok = false;
    }
    free(kbuf);
    free(fbuf);
    free(sbuf);
    if (!ok) bcq_manifest_free(mf);
    return ok;
}

static const bcq_tmeta *bcq_mf_find(const bcq_manifest *mf, const char *name) {
    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        if (strcmp(mf->tensors[i].name, name) == 0) return &mf->tensors[i];
    }
    return NULL;
}

static bool bcq_validate_manifest(const bcq_manifest *mf) {
    if (!mf) return false;
    if (mf->has_negative_int || mf->has_layer_override || mf->has_bad_layer_index) return false;
    if (mf->format_version != 1) return false;
    if (strcmp(mf->layout, "XCOAL") != 0 ||
        mf->scale_group_size != 128 ||
        mf->rot_block_size != 32) {
        return false;
    }

    uint32_t exp_layers = 0;
    uint32_t n_vocab = 0;
    if (strcmp(mf->arch, "qwen4_moe") == 0) {
        exp_layers = BCQ_QWEN4_N_LAYER;
        n_vocab = BCQ_QWEN4_N_VOCAB;
    } else if (strcmp(mf->arch, "inkling2_loop") == 0) {
        exp_layers = BCQ_INKLING2_N_LAYER;
        n_vocab = BCQ_INKLING2_N_VOCAB;
    } else {
        return false;
    }
    if (mf->n_layers != exp_layers || !mf->has_cb) return false;

    if (mf->has_ple) {
        if (mf->ple_rows == 0 || mf->ple_dim == 0 || mf->ple_row_bytes == 0) return false;
        if (mf->ple_rows > UINT64_MAX / (uint64_t)mf->ple_row_bytes) return false;
        uint64_t want = mf->ple_size_bytes ? mf->ple_size_bytes
                                           : mf->ple_rows * (uint64_t)mf->ple_row_bytes;
        if (mf->ple_offset > UINT64_MAX - want) return false;
    }
    if (mf->has_fh) {
        if ((uint64_t)mf->fh_n_clusters > UINT64_MAX / (uint64_t)mf->fh_cluster_size) return false;
    }
    if (mf->has_hb) {
        if (mf->hb_n_hot == 0 || mf->hb_n_hot >= n_vocab) return false;
    }

    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        const bcq_tmeta *tm = &mf->tensors[i];
        if (tm->has_negative_int || tm->shape_overflow) return false;
        if (!tm->name[0] || !tm->file[0] || !tm->key[0] || !tm->codec[0]) return false;
        if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) {
            if (tm->ndim == 0) return false;
            continue;
        }
        if (tm->codec_id != 6u && tm->codec_id != 7u && tm->codec_id != 8u) return false;
        if (tm->ndim != 2 || tm->shape[0] == 0 || tm->shape[1] == 0) return false;
        if ((tm->shape[1] % (uint64_t)mf->rot_block_size) != 0) return false;
        if (tm->shape[0] > UINT64_MAX / tm->shape[1]) return false;
        if ((uint64_t)tm->hi_off_w * 4u > tm->nbytes ||
            (uint64_t)tm->sc_off_w * 4u > tm->nbytes) {
            return false;
        }
        if (tm->rotate && !tm->signs_key[0]) return false;
    }
    for (uint32_t l = 0; l < BCQ_MAX_LAYER; l++) {
        if (mf->layers[l].experts_file[0] && l >= mf->n_layers) return false;
    }
    return true;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > BCQ_FUZZ_MAX_BYTES) return 0;
    char *jtxt = malloc(size + 1);
    if (!jtxt) return 0;
    if (size > 0) memcpy(jtxt, data, size);
    jtxt[size] = '\0';

    bcq_manifest mf;
    if (bcq_parse_manifest_mem(&mf, jtxt, size)) {
        (void)bcq_validate_manifest(&mf);
        (void)bcq_mf_find(&mf, "model.embed_tokens.weight");
        (void)bcq_mf_find(&mf, "lm_head.weight");
        bcq_manifest_free(&mf);
    }
    free(jtxt);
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
    uint8_t *buf = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf) {
        fclose(fp);
        return 1;
    }
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf ? buf : (const uint8_t *)"", (size_t)len);
    free(buf);
    return 0;
}

static bool parse_and_validate_str(const char *json) {
    bcq_manifest mf;
    if (!bcq_parse_manifest_mem(&mf, json, strlen(json))) return false;
    bool ok = bcq_validate_manifest(&mf);
    bcq_manifest_free(&mf);
    return ok;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) return 1;
        }
        return 0;
    }

    /* Empty, truncated, non-object, trailing garbage */
    assert(!parse_and_validate_str(""));
    assert(!parse_and_validate_str("[]"));
    assert(!parse_and_validate_str("{"));
    assert(!parse_and_validate_str("{} trailing"));

    /* Valid Qwen4 MoE manifest */
    const char *valid_qwen4 =
        "{"
        "\"format_version\":1,"
        "\"arch\":\"qwen4_moe\","
        "\"layout\":\"XCOAL\","
        "\"scale_group_size\":128,"
        "\"rot_block_size\":32,"
        "\"n_layers\":40,"
        "\"codebooks\":{\"nf4\":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},"
        "\"ple_ngram\":{\"file\":\"ple_ngram.bin\",\"codec\":\"q4\",\"rows\":248320,\"dim\":64,\"row_bytes\":36,\"offset\":192,\"size_bytes\":8939520},"
        "\"flashhead\":{\"n_clusters\":1024,\"cluster_size\":64,\"centroids_key\":\"fh.c\",\"perm_key\":\"fh.p\"},"
        "\"head_bucket\":{\"n_hot\":16384,\"cold\":\"lm_head.cold\",\"perm_key\":\"hb.p\"},"
        "\"tensors\":{"
        "  \"model.embed_tokens.weight\":{\"file\":\"head.safetensors\",\"key\":\"emb\",\"codec\":\"bf16_u16\",\"shape\":[248320,2048]},"
        "  \"lm_head.weight\":{\"file\":\"head.safetensors\",\"key\":\"lm_hot\",\"codec\":\"q8r\",\"codec_id\":8,\"hi_off_words\":0,\"sc_off_words\":512,\"lpr\":1,\"nbytes\":33554432,\"rotate\":true,\"signs_key\":\"lm_signs\",\"shape\":[16384,2048]}"
        "},"
        "\"layers\":[{\"layer\":0,\"experts_file\":\"experts_0.bin\",\"blob_bytes\":1024,\"gate_up\":{\"rotate\":true,\"signs_key\":\"g0\"},\"down\":{\"rotate\":false,\"signs_key\":null},\"codebook_overrides\":null,\"nf4_levels\":null}]"
        "}";
    assert(parse_and_validate_str(valid_qwen4));

    /* Valid Inkling2 manifest */
    const char *valid_ink =
        "{"
        "\"format_version\":1,\"arch\":\"inkling2_loop\",\"layout\":\"XCOAL\","
        "\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":24,"
        "\"codebooks\":{\"nf4\":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},"
        "\"tensors\":{\"t0\":{\"file\":\"trunk.safetensors\",\"key\":\"t0\",\"codec\":\"nf4b\",\"codec_id\":6,\"nbytes\":4096,\"shape\":[64,128]}}"
        "}";
    assert(parse_and_validate_str(valid_ink));

    /* Missing keys, bad version, bad layout/arch, bad codec, odd dims, negative offsets, overflow */
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\"}"));
    assert(!parse_and_validate_str("{\"format_version\":2,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{}}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"tensors\":{\"x\":{\"file\":\"a\",\"key\":\"b\",\"codec\":\"bad\",\"codec_id\":99,\"shape\":[64,128]}}}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"tensors\":{\"x\":{\"file\":\"a\",\"key\":\"b\",\"codec\":\"q8r\",\"codec_id\":8,\"shape\":[64,127]}}}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"tensors\":{\"x\":{\"file\":\"a\",\"key\":\"b\",\"codec\":\"q8r\",\"codec_id\":8,\"hi_off_words\":-4,\"nbytes\":1024,\"shape\":[64,128]}}}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"ple_ngram\":{\"file\":\"p\",\"rows\":10000000000000000,\"dim\":64,\"row_bytes\":4096,\"offset\":-1}}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"layers\":[{\"layer\":0,\"codebook_overrides\":{\"x\":1}}]}"));
    assert(!parse_and_validate_str("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"layout\":\"XCOAL\",\"scale_group_size\":128,\"rot_block_size\":32,\"n_layers\":40,\"codebooks\":{},\"layers\":[{\"layer\":99,\"experts_file\":\"x\"}]}"));

    /* Deeply nested JSON inside unknown field + bad unicode escape + surrogate pair */
    char deep[640];
    memcpy(deep, "{\"extra\":", 9);
    memset(deep + 9, '[', 300);
    memset(deep + 309, ']', 300);
    deep[609] = '}';
    deep[610] = '\0';
    LLVMFuzzerTestOneInput((const uint8_t *)deep, strlen(deep));

    const char *esc_bad = "{\"arch\":\"\\uD83D\\uDE00\\uZZZZ\"}";
    LLVMFuzzerTestOneInput((const uint8_t *)esc_bad, strlen(esc_bad));

    const uint8_t nul_case[] = {'{', '"', 'a', 'r', 'c', 'h', '"', ':', '"', 'x', 0, 'y', '"', '}'};
    LLVMFuzzerTestOneInput(nul_case, sizeof(nul_case));

    puts("fuzz_bcq_manifest: smoke ok");
    return 0;
}
#endif
