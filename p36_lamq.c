/* LookAtMyQuant container loader; see p36_lamq.h for the layout contract. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "p36_lamq.h"
#include "p36_lamq_model.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------ helpers */

static bool lamq_fail(char *err, size_t errlen, const char *fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return false;
}

static void *lamq_map_fd(const char *path, uint64_t *size, int *out_fd,
                         char *err, size_t errlen) {
    if (out_fd) *out_fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        lamq_fail(err, errlen, "open %s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        lamq_fail(err, errlen, "stat %s: %s", path, strerror(errno));
        close(fd);
        return NULL;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        lamq_fail(err, errlen, "mmap %s: %s", path, strerror(errno));
        return NULL;
    }
    if (out_fd) *out_fd = fd;
    else close(fd);
    *size = (uint64_t)st.st_size;
    return p;
}

static void *lamq_map(const char *path, uint64_t *size, char *err, size_t errlen) {
    return lamq_map_fd(path, size, NULL, err, errlen);
}

static char *lamq_read_text(const char *path, char *err, size_t errlen) {
    uint64_t n;
    char *p = lamq_map(path, &n, err, errlen);
    if (!p) return NULL;
    char *s = malloc((size_t)n + 1);
    if (!s) {
        munmap(p, (size_t)n);
        lamq_fail(err, errlen, "out of memory reading %s", path);
        return NULL;
    }
    memcpy(s, p, (size_t)n);
    s[n] = 0;
    munmap(p, (size_t)n);
    return s;
}

const char *p36_lamq_fmt_name(uint32_t fmt) {
    switch (fmt) {
    case P36_LAMQ_FMT_RTR1: return "rtr1";
    case P36_LAMQ_FMT_RTR2: return "rtr2";
    case P36_LAMQ_FMT_RTR3: return "rtr3";
    case P36_LAMQ_FMT_RTR4: return "rtr4";
    case P36_LAMQ_FMT_LM4: return "lm4";
    case P36_LAMQ_FMT_LM5: return "lm5";
    case P36_LAMQ_FMT_LM6: return "lm6";
    case P36_LAMQ_FMT_LM8: return "lm8";
    case P36_LAMQ_FMT_NVFP4R: return "nvfp4r";
    case P36_LAMQ_FMT_FP16: return "fp16";
    case P36_LAMQ_FMT_MEAN: return "mean";
    case P36_LAMQ_FMT_ZERO: return "zero";
    default: return "?";
    }
}

uint32_t p36_lamq_fmt_from_name(const char *name) {
    if (!name) return P36_LAMQ_FMT_UNKNOWN;
    if (!strcmp(name, "rtr1")) return P36_LAMQ_FMT_RTR1;
    if (!strcmp(name, "rtr2")) return P36_LAMQ_FMT_RTR2;
    if (!strcmp(name, "rtr3")) return P36_LAMQ_FMT_RTR3;
    if (!strcmp(name, "rtr4")) return P36_LAMQ_FMT_RTR4;
    if (!strcmp(name, "lm4")) return P36_LAMQ_FMT_LM4;
    if (!strcmp(name, "lm5")) return P36_LAMQ_FMT_LM5;
    if (!strcmp(name, "lm6")) return P36_LAMQ_FMT_LM6;
    if (!strcmp(name, "lm8")) return P36_LAMQ_FMT_LM8;
    if (!strcmp(name, "nvfp4r")) return P36_LAMQ_FMT_NVFP4R;
    if (!strcmp(name, "fp16")) return P36_LAMQ_FMT_FP16;
    if (!strcmp(name, "mean")) return P36_LAMQ_FMT_MEAN;
    if (!strcmp(name, "zero")) return P36_LAMQ_FMT_ZERO;
    return P36_LAMQ_FMT_UNKNOWN;
}

uint32_t p36_lamq_fmt_bits(uint32_t fmt) {
    switch (fmt) {
    case P36_LAMQ_FMT_RTR1: return 1;
    case P36_LAMQ_FMT_RTR2: return 2;
    case P36_LAMQ_FMT_RTR3: return 3;
    case P36_LAMQ_FMT_RTR4: case P36_LAMQ_FMT_LM4: return 4;
    case P36_LAMQ_FMT_LM5: return 5;
    case P36_LAMQ_FMT_LM6: return 6;
    case P36_LAMQ_FMT_LM8: return 8;
    case P36_LAMQ_FMT_NVFP4R: return 4;
    case P36_LAMQ_FMT_FP16: return 16;
    default: return 0;
    }
}

uint32_t p36_lamq_dtype_size(uint32_t dtype) {
    switch (dtype) {
    case P36_LAMQ_DT_U8: case P36_LAMQ_DT_I8: return 1;
    case P36_LAMQ_DT_F16: case P36_LAMQ_DT_BF16: return 2;
    case P36_LAMQ_DT_F32: case P36_LAMQ_DT_I32: return 4;
    case P36_LAMQ_DT_I64: return 8;
    default: return 0;
    }
}

const char *p36_lamq_dtype_name(uint32_t dtype) {
    switch (dtype) {
    case P36_LAMQ_DT_U8: return "U8";
    case P36_LAMQ_DT_I8: return "I8";
    case P36_LAMQ_DT_F16: return "F16";
    case P36_LAMQ_DT_BF16: return "BF16";
    case P36_LAMQ_DT_F32: return "F32";
    case P36_LAMQ_DT_I32: return "I32";
    case P36_LAMQ_DT_I64: return "I64";
    default: return "?";
    }
}

uint64_t p36_lamq_code_bytes(uint32_t fmt, uint32_t rows, uint32_t cols) {
    if (fmt == P36_LAMQ_FMT_FP16) return (uint64_t)rows * cols * 2;
    uint32_t bits = p36_lamq_fmt_bits(fmt);
    if (!bits) return 0;
    uint64_t words = ((uint64_t)cols * bits + 31) / 32;
    return words * 4 * rows;
}

static float lamq_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, b;
    if (!e) {
        if (!m) b = sign;
        else {
            uint32_t ex = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; ex--; }
            b = sign | (ex << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) {
        b = sign | 0x7f800000u | (m << 13);
    } else {
        b = sign | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &b, 4);
    return f;
}

/* --------------------------------------------------------------- JSON (min) */

enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };

typedef struct jv {
    uint8_t kind;
    uint8_t b;
    double num;
    char *str;
    struct jv **item;
    char **key;
    uint32_t n, cap;
} jv;

static void jv_free(jv *v) {
    if (!v) return;
    for (uint32_t i = 0; i < v->n; i++) {
        if (v->item) jv_free(v->item[i]);
        if (v->key) free(v->key[i]);
    }
    free(v->item);
    free(v->key);
    free(v->str);
    free(v);
}

static jv *jv_new(uint8_t kind) {
    jv *v = calloc(1, sizeof(*v));
    if (v) v->kind = kind;
    return v;
}

static bool jv_push(jv *v, char *key, jv *item) {
    if (v->n == v->cap) {
        uint32_t cap = v->cap ? v->cap * 2 : 8;
        jv **ni = realloc(v->item, cap * sizeof(*ni));
        if (!ni) return false;
        v->item = ni;
        if (v->kind == J_OBJ) {
            char **nk = realloc(v->key, cap * sizeof(*nk));
            if (!nk) return false;
            v->key = nk;
        }
        v->cap = cap;
    }
    if (v->kind == J_OBJ) v->key[v->n] = key;
    v->item[v->n++] = item;
    return true;
}

typedef struct { const char *p, *end; int depth; } jp;

static void jp_ws(jp *s) {
    while (s->p < s->end && (*s->p == ' ' || *s->p == '\t' || *s->p == '\n' || *s->p == '\r')) s->p++;
}

static char *jp_string(jp *s) {
    if (s->p >= s->end || *s->p != '"') return NULL;
    s->p++;
    size_t cap = 32, n = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    while (s->p < s->end && *s->p != '"') {
        unsigned char c = (unsigned char)*s->p++;
        if (c == '\\' && s->p < s->end) {
            c = (unsigned char)*s->p++;
            switch (c) {
            case 'n': c = '\n'; break;
            case 't': c = '\t'; break;
            case 'r': c = '\r'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'u': {
                unsigned v = 0;
                for (int i = 0; i < 4 && s->p < s->end; i++) {
                    char h = *s->p++;
                    v <<= 4;
                    v |= h >= '0' && h <= '9' ? (unsigned)(h - '0')
                       : h >= 'a' && h <= 'f' ? (unsigned)(h - 'a' + 10)
                       : h >= 'A' && h <= 'F' ? (unsigned)(h - 'A' + 10) : 0;
                }
                c = v < 0x80 ? (unsigned char)v : '?';
                break;
            }
            default: break;
            }
        }
        if (n + 1 >= cap) {
            cap *= 2;
            char *no = realloc(out, cap);
            if (!no) { free(out); return NULL; }
            out = no;
        }
        out[n++] = (char)c;
    }
    if (s->p >= s->end || *s->p != '"') { free(out); return NULL; }
    s->p++;
    out[n] = 0;
    return out;
}

static jv *jp_value(jp *s);

static jv *jp_object(jp *s) {
    jv *v = jv_new(J_OBJ);
    if (!v) return NULL;
    s->p++;
    jp_ws(s);
    if (s->p < s->end && *s->p == '}') { s->p++; return v; }
    for (;;) {
        jp_ws(s);
        char *k = jp_string(s);
        if (!k) { jv_free(v); return NULL; }
        jp_ws(s);
        if (s->p >= s->end || *s->p != ':') { free(k); jv_free(v); return NULL; }
        s->p++;
        jv *item = jp_value(s);
        if (!item || !jv_push(v, k, item)) { free(k); jv_free(item); jv_free(v); return NULL; }
        jp_ws(s);
        if (s->p < s->end && *s->p == ',') { s->p++; continue; }
        if (s->p < s->end && *s->p == '}') { s->p++; return v; }
        jv_free(v);
        return NULL;
    }
}

static jv *jp_array(jp *s) {
    jv *v = jv_new(J_ARR);
    if (!v) return NULL;
    s->p++;
    jp_ws(s);
    if (s->p < s->end && *s->p == ']') { s->p++; return v; }
    for (;;) {
        jv *item = jp_value(s);
        if (!item || !jv_push(v, NULL, item)) { jv_free(item); jv_free(v); return NULL; }
        jp_ws(s);
        if (s->p < s->end && *s->p == ',') { s->p++; continue; }
        if (s->p < s->end && *s->p == ']') { s->p++; return v; }
        jv_free(v);
        return NULL;
    }
}

static jv *jp_value(jp *s) {
    if (++s->depth > 64) return NULL;
    jp_ws(s);
    jv *v = NULL;
    if (s->p >= s->end) goto out;
    if (*s->p == '{') v = jp_object(s);
    else if (*s->p == '[') v = jp_array(s);
    else if (*s->p == '"') {
        v = jv_new(J_STR);
        if (v) v->str = jp_string(s);
        if (v && !v->str) { jv_free(v); v = NULL; }
    } else if (s->end - s->p >= 4 && !memcmp(s->p, "true", 4)) {
        s->p += 4;
        v = jv_new(J_BOOL);
        if (v) v->b = 1;
    } else if (s->end - s->p >= 5 && !memcmp(s->p, "false", 5)) {
        s->p += 5;
        v = jv_new(J_BOOL);
    } else if (s->end - s->p >= 4 && !memcmp(s->p, "null", 4)) {
        s->p += 4;
        v = jv_new(J_NULL);
    } else {
        char *end = NULL;
        double d = strtod(s->p, &end);
        if (end == s->p || end > s->end) goto out;
        s->p = end;
        v = jv_new(J_NUM);
        if (v) v->num = d;
    }
out:
    s->depth--;
    return v;
}

static jv *json_parse(const char *text, size_t len) {
    jp s = { text, text + len, 0 };
    jv *v = jp_value(&s);
    if (!v) return NULL;
    jp_ws(&s);
    if (s.p != s.end) { jv_free(v); return NULL; }
    return v;
}

static jv *jget(const jv *v, const char *key) {
    if (!v || v->kind != J_OBJ) return NULL;
    for (uint32_t i = 0; i < v->n; i++)
        if (!strcmp(v->key[i], key)) return v->item[i];
    return NULL;
}

static jv *jat(const jv *v, uint32_t i) {
    return v && v->kind == J_ARR && i < v->n ? v->item[i] : NULL;
}

static const char *jstr(const jv *v) { return v && v->kind == J_STR ? v->str : NULL; }
static long long jint(const jv *v) { return v && v->kind == J_NUM ? (long long)v->num : 0; }
static double jreal(const jv *v) { return v && v->kind == J_NUM ? v->num : 0.0; }

/* ------------------------------------------------------------ safetensors */

static uint32_t dtype_from_name(const char *s) {
    if (!s) return P36_LAMQ_DT_UNKNOWN;
    if (!strcmp(s, "U8")) return P36_LAMQ_DT_U8;
    if (!strcmp(s, "I8")) return P36_LAMQ_DT_I8;
    if (!strcmp(s, "F16")) return P36_LAMQ_DT_F16;
    if (!strcmp(s, "BF16")) return P36_LAMQ_DT_BF16;
    if (!strcmp(s, "F32")) return P36_LAMQ_DT_F32;
    if (!strcmp(s, "I32")) return P36_LAMQ_DT_I32;
    if (!strcmp(s, "I64")) return P36_LAMQ_DT_I64;
    return P36_LAMQ_DT_UNKNOWN;
}

/* Parses one safetensors header into `out`; entries beyond `cap` are rejected. */
static bool st_parse(p36_lamq_tensor *out, uint32_t cap, uint32_t *count,
                     const uint8_t *base, uint64_t size, const char *path,
                     char *err, size_t errlen) {
    if (size < 9) return lamq_fail(err, errlen, "%s: short safetensors file", path);
    uint64_t hlen;
    memcpy(&hlen, base, 8);
    if (hlen > size - 8) return lamq_fail(err, errlen, "%s: bad header length", path);
    jv *h = json_parse((const char *)(base + 8), (size_t)hlen);
    if (!h || h->kind != J_OBJ) {
        jv_free(h);
        return lamq_fail(err, errlen, "%s: malformed header", path);
    }
    uint64_t data0 = 8 + hlen, n = 0;
    for (uint32_t i = 0; i < h->n; i++) {
        const char *name = h->key[i];
        if (!strcmp(name, "__metadata__")) continue;
        jv *e = h->item[i];
        uint32_t dtype = dtype_from_name(jstr(jget(e, "dtype")));
        jv *shape = jget(e, "shape"), *off = jget(e, "data_offsets");
        if (dtype == P36_LAMQ_DT_UNKNOWN || !shape || shape->kind != J_ARR ||
            !off || off->kind != J_ARR || off->n != 2) {
            jv_free(h);
            return lamq_fail(err, errlen, "%s: bad tensor %s", path, name);
        }
        if (n >= cap) { jv_free(h); return lamq_fail(err, errlen, "%s: too many tensors", path); }
        uint64_t a = (uint64_t)jint(jat(off, 0)), b = (uint64_t)jint(jat(off, 1));
        if (a > b || data0 + b > size) { jv_free(h); return lamq_fail(err, errlen, "%s: %s out of range", path, name); }
        p36_lamq_tensor *t = &out[n];
        memset(t, 0, sizeof(*t));
        t->name = strdup(name);
        if (!t->name) { jv_free(h); return lamq_fail(err, errlen, "out of memory"); }
        t->data = base + data0 + a;
        t->nbytes = b - a;
        t->dtype = (uint8_t)dtype;
        t->ndim = (uint8_t)shape->n;
        for (uint32_t k = 0; k < shape->n && k < 4; k++) t->shape[k] = (uint32_t)jint(jat(shape, k));
        n++;
    }
    jv_free(h);
    *count = (uint32_t)n;
    return true;
}

const p36_lamq_tensor *p36_lamq_tensor_find(const p36_lamq_layer *l, const char *name) {
    for (uint32_t i = 0; i < l->n_tensors; i++)
        if (!strcmp(l->tensor[i].name, name)) return &l->tensor[i];
    return NULL;
}

const p36_lamq_linear *p36_lamq_linear_find(const p36_lamq_layer *l, const char *sub) {
    for (uint32_t i = 0; i < l->n_linears; i++)
        if (!strcmp(l->linear[i].sub, sub)) return &l->linear[i];
    return NULL;
}

static const p36_lamq_tensor *st_find3(const p36_lamq_layer *l, const char *a, const char *b, const char *c,
                                       char *name, size_t cap) {
    snprintf(name, cap, "%s.%s.%s", a, b, c);
    return p36_lamq_tensor_find(l, name);
}

/* ------------------------------------------------------------------ linear */

static bool layer_build_linears(p36_lamq *m, p36_lamq_layer *l, const jv *meta,
                                char *err, size_t errlen) {
    const jv *linears = jget(meta, "linears");
    if (!linears || linears->kind != J_OBJ)
        return lamq_fail(err, errlen, "layer %d: missing linears", l->index);

    /* First pass: count f32 scratch for LoRA / row scales. */
    uint64_t scratch = 0;
    for (uint32_t i = 0; i < linears->n; i++) {
        const char *sub = linears->key[i];
        const jv *info = linears->item[i];
        const char *fs = jstr(jget(info, "fmt"));
        uint32_t fmt = p36_lamq_fmt_from_name(fs);
        jv *shape = jget(info, "shape");
        if (fmt == P36_LAMQ_FMT_UNKNOWN || !shape || shape->n != 2)
            return lamq_fail(err, errlen, "layer %d: bad linear %s", l->index, sub);
        uint32_t rows = (uint32_t)jint(jat(shape, 0)), cols = (uint32_t)jint(jat(shape, 1));
        uint32_t rank = (uint32_t)jint(jget(info, "lora_rank"));
        scratch += (uint64_t)rows * rank + (uint64_t)rank * cols + rows;
    }
    l->arena_floats = scratch;
    l->arena = calloc(scratch ? scratch : 1, sizeof(float));
    if (!l->arena) return lamq_fail(err, errlen, "out of memory");
    float *arena = l->arena;

    for (uint32_t i = 0; i < linears->n && l->n_linears < P36_LAMQ_MAX_LINEARS; i++) {
        const char *sub = linears->key[i];
        const jv *info = linears->item[i];
        const char *fs = jstr(jget(info, "fmt"));
        uint32_t fmt = p36_lamq_fmt_from_name(fs);
        jv *shape = jget(info, "shape");
        uint32_t rows = (uint32_t)jint(jat(shape, 0)), cols = (uint32_t)jint(jat(shape, 1));
        uint32_t rank = (uint32_t)jint(jget(info, "lora_rank"));
        char name[256];

        p36_lamq_linear *lin = &l->linear[l->n_linears++];
        memset(lin, 0, sizeof(*lin));
        /* The meta DOM is freed after this pass, so keep a private copy. */
        {
            char *copy = strdup(sub);
            if (!copy) return lamq_fail(err, errlen, "out of memory");
            lin->sub = copy;
        }
        lin->fmt = (uint8_t)fmt;
        lin->m = rows;
        lin->n = cols;
        lin->out_rot = (uint8_t)(jget(info, "out_rot") && jget(info, "out_rot")->b);

        const char *codes_key = fmt == P36_LAMQ_FMT_FP16 ? "dense" : "codes";
        const p36_lamq_tensor *t = st_find3(l, "lin", sub, codes_key, name, sizeof(name));
        if (!t) return lamq_fail(err, errlen, "layer %d: missing %s", l->index, name);
        lin->codes = t->data;
        uint64_t want = p36_lamq_code_bytes(fmt, rows, cols);
        if (t->nbytes < want)
            return lamq_fail(err, errlen, "layer %d: %s is %llu bytes, want %llu",
                             l->index, name, (unsigned long long)t->nbytes,
                             (unsigned long long)want);

        if (fmt != P36_LAMQ_FMT_FP16 && fmt != P36_LAMQ_FMT_NVFP4R) {
            t = st_find3(l, "lin", sub, "scales", name, sizeof(name));
            if (!t || t->nbytes < (uint64_t)rows * 2)
                return lamq_fail(err, errlen, "layer %d: missing scales for %s", l->index, sub);
            lin->scales = t->data;
        }
        t = st_find3(l, "lin", sub, "s_in", name, sizeof(name));
        if (t) lin->s_in = (const int8_t *)t->data;
        t = st_find3(l, "lin", sub, "s_out", name, sizeof(name));
        if (t) lin->s_out = (const int8_t *)t->data;
        if (fmt == P36_LAMQ_FMT_NVFP4R) {
            t = st_find3(l, "lin", sub, "block_scales", name, sizeof(name));
            lin->block_scales = t ? t->data : NULL;
            t = st_find3(l, "lin", sub, "outer", name, sizeof(name));
            lin->outer = t ? (const float *)t->data : NULL;
            t = st_find3(l, "lin", sub, "s_blk", name, sizeof(name));
            lin->s_blk = t ? (const int8_t *)t->data : NULL;
            if (!lin->block_scales || !lin->outer || !lin->s_blk)
                return lamq_fail(err, errlen, "layer %d: incomplete nvfp4r %s", l->index, sub);
        }

        /* LoRA and stage-4 row scale live in steering.safetensors. */
        char key[320];
        snprintf(key, sizeof(key), "lora.%d.%s.A", l->index, sub);
        const p36_lamq_tensor *a = p36_lamq_steering_find(m, key);
        snprintf(key, sizeof(key), "lora.%d.%s.B", l->index, sub);
        const p36_lamq_tensor *b = p36_lamq_steering_find(m, key);
        if (a || b) {
            if (!a || !b || a->ndim != 2 || b->ndim != 2 ||
                a->shape[0] != rank || a->shape[1] != cols ||
                b->shape[0] != rows || b->shape[1] != rank)
                return lamq_fail(err, errlen, "layer %d: bad LoRA for %s", l->index, sub);
            float *fa = arena;
            arena += (uint64_t)rank * cols;
            float *fb = arena;
            arena += (uint64_t)rows * rank;
            for (uint32_t k = 0; k < rank * cols; k++) fa[k] = lamq_f16_to_f32(((const uint16_t *)a->data)[k]);
            for (uint32_t k = 0; k < rows * rank; k++) fb[k] = lamq_f16_to_f32(((const uint16_t *)b->data)[k]);
            lin->lora_a = fa;
            lin->lora_b = fb;
            lin->lora_rank = (uint8_t)rank;
            lin->has_lora = 1;
        }

        snprintf(key, sizeof(key), "stage4_row_scale.%d.%s", l->index, sub);
        const p36_lamq_tensor *rs = p36_lamq_steering_find(m, key);
        if (rs) {
            if (rs->ndim != 1 || rs->shape[0] != rows)
                return lamq_fail(err, errlen, "layer %d: bad row scale for %s", l->index, sub);
            float *fr = arena;
            arena += rows;
            for (uint32_t k = 0; k < rows; k++) fr[k] = lamq_f16_to_f32(((const uint16_t *)rs->data)[k]);
            lin->row_scale = fr;
            lin->has_row_scale = 1;
        }
    }
    return true;
}

/* ---------------------------------------------------------------- experts */

typedef struct {
    uint32_t fmt;
    const uint8_t *codes;
    const uint8_t *scales;
    const uint8_t *s_in_bits;
    const uint8_t *s_out_bits;
} lamq_slab;

static bool slab_load(const p36_lamq_layer *l, const char *side, const char *fmtname,
                      lamq_slab *s, char *err, size_t errlen) {
    char name[256];
    memset(s, 0, sizeof(*s));
    s->fmt = p36_lamq_fmt_from_name(fmtname);
    if (s->fmt == P36_LAMQ_FMT_UNKNOWN)
        return lamq_fail(err, errlen, "layer %d: bad expert format %s", l->index, fmtname);
    snprintf(name, sizeof(name), "exp.%s.%s.codes", side, fmtname);
    const p36_lamq_tensor *t = p36_lamq_tensor_find(l, name);
    if (!t) return lamq_fail(err, errlen, "layer %d: missing %s", l->index, name);
    s->codes = t->data;
    snprintf(name, sizeof(name), "exp.%s.%s.scales", side, fmtname);
    t = p36_lamq_tensor_find(l, name);
    if (t) s->scales = t->data;
    snprintf(name, sizeof(name), "exp.%s.%s.s_in_bits", side, fmtname);
    t = p36_lamq_tensor_find(l, name);
    if (t) s->s_in_bits = t->data;
    snprintf(name, sizeof(name), "exp.%s.%s.s_out_bits", side, fmtname);
    t = p36_lamq_tensor_find(l, name);
    if (t) s->s_out_bits = t->data;
    return true;
}

static void unpack_signs(const uint8_t *bits, uint32_t n, int8_t *out) {
    for (uint32_t i = 0; i < n; i++)
        out[i] = ((bits[i >> 3] >> (i & 7)) & 1) ? 1 : -1;
}

static const lamq_slab *find_slab(const lamq_slab *s, uint32_t n, uint32_t fmt) {
    for (uint32_t i = 0; i < n; i++) if (s[i].fmt == fmt) return &s[i];
    return NULL;
}

/* Maps a (side,name) part to a byte offset inside the cold blob. */
static bool cold_part(const jv *entry, const char *side, const char *part,
                      uint32_t *off, uint32_t *nbytes) {
    const jv *parts = jget(entry, "parts");
    if (!parts || parts->kind != J_ARR) return false;
    uint32_t pos = 0;
    for (uint32_t i = 0; i < parts->n; i++) {
        const jv *p = jat(parts, i);
        uint32_t n = (uint32_t)jint(jget(p, "nbytes"));
        const char *ps = jstr(jget(p, "side")), *pn = jstr(jget(p, "name"));
        if (ps && pn && !strcmp(ps, side) && !strcmp(pn, part)) {
            *off = pos;
            *nbytes = n;
            return true;
        }
        pos += n;
    }
    return false;
}

static bool layer_build_experts(p36_lamq *m, p36_lamq_layer *l, const jv *meta,
                                char *err, size_t errlen) {
    const jv *e = jget(meta, "experts");
    if (!e) return lamq_fail(err, errlen, "layer %d: missing experts", l->index);
    uint32_t E = (uint32_t)jint(jget(e, "num_experts"));
    uint32_t H = (uint32_t)jint(jget(e, "hidden_size"));
    uint32_t I = (uint32_t)jint(jget(e, "intermediate_size"));
    if (E != P36_LAMQ_EXPERTS || H != m->hidden_size || I != m->moe_intermediate)
        return lamq_fail(err, errlen, "layer %d: expert dims %u/%u/%u", l->index, E, H, I);

    const p36_lamq_tensor *tgslot = p36_lamq_tensor_find(l, "exp.gu.hot_slot");
    const p36_lamq_tensor *tdslot = p36_lamq_tensor_find(l, "exp.dn.hot_slot");
    const p36_lamq_tensor *tgfmt = p36_lamq_tensor_find(l, "exp.gu.fmt");
    const p36_lamq_tensor *tdfmt = p36_lamq_tensor_find(l, "exp.dn.fmt");
    const p36_lamq_tensor *tgsin = p36_lamq_tensor_find(l, "exp.gu.s_in");
    if (!tgslot || !tdslot || !tgfmt || !tdfmt)
        return lamq_fail(err, errlen, "layer %d: missing expert slot/fmt tables", l->index);
    const int32_t *gslot = (const int32_t *)tgslot->data;
    const int32_t *dslot = (const int32_t *)tdslot->data;
    const uint8_t *gfmt = tgfmt->data;
    const uint8_t *dfmt = tdfmt->data;

    lamq_slab gslabs[8], dslabs[8];
    uint32_t ng = 0, nd = 0;
    const jv *gformats = jget(e, "gu_formats"), *dformats = jget(e, "dn_formats");
    for (uint32_t i = 0; gformats && i < gformats->n && ng < 8; i++)
        if (!slab_load(l, "gu", gformats->key[i], &gslabs[ng++], err, errlen)) return false;
    for (uint32_t i = 0; dformats && i < dformats->n && nd < 8; i++)
        if (!slab_load(l, "dn", dformats->key[i], &dslabs[nd++], err, errlen)) return false;

    /* Sign block: [H shared gu s_in][per expert gu_sout 2I, dn_sin I, dn_sout H]. */
    const uint32_t gu_rows = 2 * I, gu_cols = H, dn_rows = H, dn_cols = I;
    uint64_t signs_bytes = H + (uint64_t)E * (gu_rows + dn_cols + dn_rows);
    int8_t *signs = calloc((size_t)signs_bytes, 1);
    if (!signs) return lamq_fail(err, errlen, "out of memory for expert signs");
    const uint64_t base_gu_sin = 0;
    const uint64_t base_expert = H;
    const uint64_t per_expert = gu_rows + dn_cols + dn_rows;
    if (tgsin) {
        if (tgsin->nbytes < H) { free(signs); return lamq_fail(err, errlen, "layer %d: short gu s_in", l->index); }
        memcpy(signs, tgsin->data, H);
    } else {
        for (uint32_t i = 0; i < H; i++) signs[i] = 1;
    }

    const char *cold_file = jstr(jget(e, "cold_file"));
    if (!cold_file) { free(signs); return lamq_fail(err, errlen, "layer %d: no cold_file", l->index); }
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", m->dir, cold_file);
    uint64_t cold_bytes = 0;
    if (!l->cold) {
        l->cold = lamq_map_fd(path, &cold_bytes, &l->cold_fd, err, errlen);
        if (!l->cold) { free(signs); return false; }
        l->cold_bytes = cold_bytes;
    }
    const jv *cold_index = jget(e, "cold_index");

    uint32_t hot = 0;
    for (uint32_t id = 0; id < E; id++) {
        int gs = gslot[id], ds = dslot[id];
        p36_lamq_expert *x = &l->experts.expert[id];
        memset(x, 0, sizeof(*x));
        x->expert_id = id;
        x->gu.rows = gu_rows; x->gu.cols = gu_cols;
        x->dn.rows = dn_rows; x->dn.cols = dn_cols;
        x->gu.s_in = (uint32_t)(base_gu_sin);
        x->gu.s_out = (uint32_t)(base_expert + (uint64_t)id * per_expert);
        x->dn.s_in = (uint32_t)(base_expert + (uint64_t)id * per_expert + gu_rows);
        x->dn.s_out = (uint32_t)(base_expert + (uint64_t)id * per_expert + gu_rows + dn_cols);

        if (gs >= 0 || ds >= 0) {
            x->hot = (gs >= 0 ? 1u : 0u) | (ds >= 0 ? 2u : 0u);
            hot++;
            uint32_t gfmt_id = gfmt[id], dfmt_id = dfmt[id];
            const lamq_slab *gsl = find_slab(gslabs, ng, gfmt_id);
            const lamq_slab *dsl = find_slab(dslabs, nd, dfmt_id);
            if (!gsl || !dsl) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u unknown fmt", l->index, id); }
            x->gu.fmt = (uint8_t)gsl->fmt;
            x->dn.fmt = (uint8_t)dsl->fmt;
            x->gu.buffer_id = 0;
            x->dn.buffer_id = 0;
            /* Hot slabs are per-format arrays in the packed file: the descriptor
             * offset is the slab base plus the slot stride, or a kernel reading
             * buffer 0 would land at the head of the file instead of the row. */
            if (gs >= 0) {
                uint64_t base = (uint64_t)(gsl->codes - l->packed);
                uint64_t stride = p36_lamq_code_bytes(gsl->fmt, gu_rows, gu_cols);
                uint64_t scbase = gsl->scales ? (uint64_t)(gsl->scales - l->packed) : 0;
                if (!gsl->scales || base + (uint64_t)(gs + 1) * stride > l->packed_bytes ||
                    scbase + (uint64_t)(gs + 1) * gu_rows * 2 > l->packed_bytes) {
                    free(signs);
                    return lamq_fail(err, errlen, "layer %d: expert %u gu slab out of range", l->index, id);
                }
                x->gu.codes = (uint32_t)(base + (uint64_t)gs * stride);
                x->gu.scale = (uint32_t)(scbase + (uint64_t)gs * gu_rows * 2);
                if (gsl->s_out_bits)
                    unpack_signs(gsl->s_out_bits + (uint64_t)gs * (gu_rows / 8), gu_rows,
                                 signs + x->gu.s_out);
                else { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u no gu s_out", l->index, id); }
            }
            if (ds >= 0) {
                uint64_t base = (uint64_t)(dsl->codes - l->packed);
                uint64_t stride = p36_lamq_code_bytes(dsl->fmt, dn_rows, dn_cols);
                uint64_t scbase = dsl->scales ? (uint64_t)(dsl->scales - l->packed) : 0;
                if (!dsl->scales || base + (uint64_t)(ds + 1) * stride > l->packed_bytes ||
                    scbase + (uint64_t)(ds + 1) * dn_rows * 2 > l->packed_bytes) {
                    free(signs);
                    return lamq_fail(err, errlen, "layer %d: expert %u dn slab out of range", l->index, id);
                }
                x->dn.codes = (uint32_t)(base + (uint64_t)ds * stride);
                x->dn.scale = (uint32_t)(scbase + (uint64_t)ds * dn_rows * 2);
                if (!dsl->s_in_bits || !dsl->s_out_bits) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u missing dn signs", l->index, id); }
                unpack_signs(dsl->s_in_bits + (uint64_t)ds * (dn_cols / 8), dn_cols, signs + x->dn.s_in);
                unpack_signs(dsl->s_out_bits + (uint64_t)ds * (dn_rows / 8), dn_rows, signs + x->dn.s_out);
            }
        } else {
            if (!cold_index) { free(signs); return lamq_fail(err, errlen, "layer %d: no cold_index", l->index); }
            char idbuf[16];
            snprintf(idbuf, sizeof(idbuf), "%u", id);
            const jv *entry = jget(cold_index, idbuf);
            if (!entry) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u neither hot nor cold", l->index, id); }
            uint32_t gu_fmt = p36_lamq_fmt_from_name(jstr(jget(entry, "gu_fmt")));
            uint32_t dn_fmt = p36_lamq_fmt_from_name(jstr(jget(entry, "dn_fmt")));
            uint32_t eoff = (uint32_t)jint(jget(entry, "offset"));
            uint32_t enb = (uint32_t)jint(jget(entry, "nbytes"));
            if (!gu_fmt || !dn_fmt || (uint64_t)eoff + enb > l->cold_bytes) { free(signs); return lamq_fail(err, errlen, "layer %d: bad cold entry %u", l->index, id); }
            x->gu.fmt = gu_fmt;
            x->dn.fmt = dn_fmt;
            x->gu.buffer_id = 1;
            x->dn.buffer_id = 1;
            uint32_t po, pn;
            if (!cold_part(entry, "gu", "codes", &po, &pn) || pn < p36_lamq_code_bytes(gu_fmt, gu_rows, gu_cols)) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u gu codes", l->index, id); }
            x->gu.codes = eoff + po;
            if (!cold_part(entry, "gu", "scales", &po, &pn) || pn < gu_rows * 2) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u gu scales", l->index, id); }
            x->gu.scale = eoff + po;
            if (!cold_part(entry, "gu", "s_out_bits", &po, &pn) || pn < gu_rows / 8) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u gu s_out", l->index, id); }
            unpack_signs(l->cold + eoff + po, gu_rows, signs + x->gu.s_out);
            if (!cold_part(entry, "dn", "codes", &po, &pn) || pn < p36_lamq_code_bytes(dn_fmt, dn_rows, dn_cols)) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u dn codes", l->index, id); }
            x->dn.codes = eoff + po;
            if (!cold_part(entry, "dn", "scales", &po, &pn) || pn < dn_rows * 2) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u dn scales", l->index, id); }
            x->dn.scale = eoff + po;
            if (!cold_part(entry, "dn", "s_in_bits", &po, &pn) || pn < dn_cols / 8) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u dn s_in", l->index, id); }
            unpack_signs(l->cold + eoff + po, dn_cols, signs + x->dn.s_in);
            if (!cold_part(entry, "dn", "s_out_bits", &po, &pn) || pn < dn_rows / 8) { free(signs); return lamq_fail(err, errlen, "layer %d: expert %u dn s_out", l->index, id); }
            unpack_signs(l->cold + eoff + po, dn_rows, signs + x->dn.s_out);
        }
    }
    l->experts.signs = signs;
    l->experts.signs_bytes = signs_bytes;
    l->experts.packed = l->packed;
    l->experts.packed_bytes = l->packed_bytes;
    l->experts.cold = l->cold;
    l->experts.cold_bytes = l->cold_bytes;
    l->experts.hot_count = hot;
    l->experts.cold_count = E - hot;
    return true;
}

/* ------------------------------------------------------------- rows / PLE */

static const p36_lamq_tensor *tab_find(const p36_lamq_tensor *tab, uint32_t nt, const char *name) {
    for (uint32_t i = 0; i < nt; i++)
        if (!strcmp(tab[i].name, name)) return &tab[i];
    return NULL;
}

static bool rows_build(p36_lamq_rows *r, const char *meta_path, const char *pack_path,
                       char *err, size_t errlen) {
    char *text = lamq_read_text(meta_path, err, errlen);
    if (!text) return false;
    jv *meta = json_parse(text, strlen(text));
    free(text);
    if (!meta) return lamq_fail(err, errlen, "%s: malformed JSON", meta_path);
    jv *shape = jget(meta, "shape"), *buckets = jget(meta, "buckets");
    if (!shape || shape->n != 2 || !buckets || buckets->kind != J_ARR) {
        jv_free(meta);
        return lamq_fail(err, errlen, "%s: bad shape/buckets", meta_path);
    }
    r->m = (uint32_t)jint(jat(shape, 0));
    r->n = (uint32_t)jint(jat(shape, 1));

    uint64_t size = 0;
    const uint8_t *base = lamq_map_fd(pack_path, &size, &r->file_fd, err, errlen);
    if (!base) { jv_free(meta); return false; }
    r->file = base;
    r->file_bytes = size;

    static p36_lamq_tensor tab[128];
    uint32_t nt = 0;
    if (!st_parse(tab, 128, &nt, base, size, pack_path, err, errlen)) {
        munmap((void *)base, (size_t)size);
        r->file = NULL;
        r->file_bytes = 0;
        jv_free(meta);
        return false;
    }
    const p36_lamq_tensor *rb = tab_find(tab, nt, "row_to_bucket");
    const p36_lamq_tensor *rl = tab_find(tab, nt, "row_to_local");
    if (!rb || !rl || rb->nbytes < (uint64_t)r->m || rl->nbytes < (uint64_t)r->m * 4) {
        jv_free(meta);
        return lamq_fail(err, errlen, "%s: missing row maps", pack_path);
    }
    r->row_to_bucket = rb->data;
    r->row_to_local = (const uint32_t *)rl->data;
    r->n_buckets = buckets->n;
    for (uint32_t i = 0; i < buckets->n && i < P36_LAMQ_MAX_BUCKETS; i++) {
        jv *b = jat(buckets, i);
        p36_lamq_bucket *out = &r->bucket[i];
        memset(out, 0, sizeof(*out));
        out->fmt = (uint8_t)p36_lamq_fmt_from_name(jstr(jget(b, "fmt")));
        out->rows = (uint32_t)jint(jget(b, "rows"));
        char key[64];
        snprintf(key, sizeof(key), "b%u.codes", i);
        const p36_lamq_tensor *t = tab_find(tab, nt, key);
        if (t) {
            out->codes = t->data;
            out->dtype = t->dtype;
            out->row_bytes = (uint32_t)(t->nbytes / (out->rows ? out->rows : 1));
        }
        snprintf(key, sizeof(key), "b%u.scales", i);
        t = tab_find(tab, nt, key);
        if (t) out->scales = t->data;
        snprintf(key, sizeof(key), "b%u.s_in", i);
        t = tab_find(tab, nt, key);
        if (t) out->s_in = (const int8_t *)t->data;
    }
    const p36_lamq_tensor *d0 = tab_find(tab, nt, "b0.dense");
    if (d0) {
        r->dense = d0->data;
        /* The dense bucket announces itself as fp16 but the rows are BF16. */
        if (r->n_buckets) r->bucket[0].dtype = d0->dtype;
    }
    for (uint32_t i = 0; i < nt; i++) free(tab[i].name);
    jv_free(meta);
    return true;
}

static bool ple_build(p36_lamq_ple *p, const char *dir, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/ple_ngram_meta.json", dir);
    char *text = lamq_read_text(path, err, errlen);
    if (!text) return false;
    jv *meta = json_parse(text, strlen(text));
    free(text);
    if (!meta) return lamq_fail(err, errlen, "ple meta: malformed JSON");
    p->num_rows = (uint32_t)jint(jget(meta, "num_rows"));
    p->dim = (uint32_t)jint(jget(meta, "dim"));
    p->block_rows = (uint32_t)jint(jget(meta, "block_rows"));
    p->n_buckets = (uint32_t)jint(jget(meta, "n_buckets"));
    jv *buckets = jget(meta, "buckets");
    for (uint32_t i = 0; buckets && i < buckets->n && i < P36_LAMQ_MAX_BUCKETS; i++) {
        jv *b = jat(buckets, i);
        p36_lamq_bucket *out = &p->bucket[i];
        memset(out, 0, sizeof(*out));
        out->fmt = (uint8_t)p36_lamq_fmt_from_name(jstr(jget(b, "fmt")));
        out->rows = (uint32_t)jint(jget(b, "rows"));
        out->row_bytes = (uint32_t)jint(jget(b, "row_bytes"));
        out->byte_offset = (uint64_t)jint(jget(b, "byte_offset"));
    }
    jv_free(meta);

    snprintf(path, sizeof(path), "%s/ple_ngram_index.bin", dir);
    uint64_t isz = 0;
    uint8_t *idx = lamq_map(path, &isz, err, errlen);
    if (!idx) return false;
    uint64_t nblk = ((uint64_t)p->num_rows + p->block_rows - 1) / p->block_rows;
    if (isz < p->num_rows + nblk * p->n_buckets * 4) {
        munmap(idx, (size_t)isz);
        return lamq_fail(err, errlen, "ple index is %llu bytes, need %llu", (unsigned long long)isz,
                         (unsigned long long)(p->num_rows + nblk * p->n_buckets * 4));
    }
    p->bucket_ids = idx;
    p->block_prefix = (const uint32_t *)(idx + p->num_rows);
    p->index_bytes = isz;

    snprintf(path, sizeof(path), "%s/ple_ngram_meta.safetensors", dir);
    uint64_t msz = 0;
    const uint8_t *mb = lamq_map(path, &msz, err, errlen);
    if (!mb) return false;
    static p36_lamq_tensor tab[64];
    uint32_t nt = 0;
    if (!st_parse(tab, 64, &nt, mb, msz, path, err, errlen)) return false;
    for (uint32_t i = 0; i < nt; i++) {
        unsigned b = 0;
        if (sscanf(tab[i].name, "b%u.s_in", &b) == 1 && b < P36_LAMQ_MAX_BUCKETS)
            p->bucket[b].s_in = (const int8_t *)tab[i].data;
        free(tab[i].name);
    }

    snprintf(path, sizeof(path), "%s/ple_ngram.bin", dir);
    p->bin_fd = open(path, O_RDONLY);
    if (p->bin_fd < 0) return lamq_fail(err, errlen, "open %s: %s", path, strerror(errno));
    return true;
}

/* ------------------------------------------------------------------ luts */

static bool luts_build(p36_lamq *m, const char *dir, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/luts.safetensors", dir);
    uint64_t size = 0;
    const uint8_t *base = lamq_map(path, &size, err, errlen);
    if (!base) return false;
    static p36_lamq_tensor tab[16];
    uint32_t nt = 0;
    if (!st_parse(tab, 16, &nt, base, size, path, err, errlen)) return false;

    static const char *names[] = { "lm4", "lm5", "lm6", "lm8", "rtr1", "rtr2", "rtr3", "rtr4" };
    uint64_t total = 0;
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t fmt = p36_lamq_fmt_from_name(names[i]);
        uint32_t count = 0;
        for (uint32_t j = 0; j < nt; j++)
            if (!strcmp(tab[j].name, names[i])) count = (uint32_t)(tab[j].nbytes / 4);
        m->lut_offset[fmt] = (uint32_t)total;
        m->lut_count[fmt] = count;
        total += count;
    }
    m->luts = calloc(total ? total : 1, sizeof(float));
    if (!m->luts) return lamq_fail(err, errlen, "out of memory for LUTs");
    m->lut_bytes = total * 4;
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t fmt = p36_lamq_fmt_from_name(names[i]);
        for (uint32_t j = 0; j < nt; j++)
            if (!strcmp(tab[j].name, names[i]))
                memcpy(m->luts + m->lut_offset[fmt], tab[j].data, m->lut_count[fmt] * 4);
    }
    for (uint32_t i = 0; i < nt; i++) free(tab[i].name);
    munmap((void *)base, (size_t)size);
    return true;
}

/* ------------------------------------------------------------------- open */

const p36_lamq_tensor *p36_lamq_steering_find(const p36_lamq *m, const char *name) {
    for (uint32_t i = 0; i < m->n_steering_tensors; i++)
        if (!strcmp(m->steering_tensor[i].name, name)) return &m->steering_tensor[i];
    return NULL;
}

static bool config_load(p36_lamq *m, const char *dir, char *err, size_t errlen) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    char *text = lamq_read_text(path, err, errlen);
    if (!text) return false;
    jv *root = json_parse(text, strlen(text));
    free(text);
    if (!root) return lamq_fail(err, errlen, "config.json: malformed");
    jv *tc = jget(root, "text_config");
    if (!tc) tc = root;
    m->n_layers = (uint32_t)jint(jget(tc, "num_hidden_layers"));
    m->hidden_size = (uint32_t)jint(jget(tc, "hidden_size"));
    m->moe_intermediate = (uint32_t)jint(jget(tc, "moe_intermediate_size"));
    m->num_experts = (uint32_t)jint(jget(tc, "num_experts"));
    m->hc_count = (uint32_t)jint(jget(tc, "hc_count"));
    m->ple_embed_dim = (uint32_t)jint(jget(tc, "ple_embed_dim"));
    m->ngram_size = (uint32_t)jint(jget(tc, "ngram_size"));
    m->heads_per_ngram = (uint32_t)jint(jget(tc, "heads_per_ngram"));
    m->vocab_size = (uint32_t)jint(jget(tc, "vocab_size"));
    m->eos_token_id = (uint32_t)jint(jget(tc, "eos_token_id"));
    jv *lt = jget(tc, "layer_types");
    if (!m->n_layers || m->n_layers > P36_LAMQ_MAX_LAYERS || !lt || lt->n != m->n_layers) {
        jv_free(root);
        return lamq_fail(err, errlen, "config.json: unsupported layer count/types");
    }
    for (uint32_t i = 0; i < m->n_layers; i++) {
        const char *t = jstr(jat(lt, i));
        m->layer_type[i] = t && !strcmp(t, "full_attention") ? 1 : 0;
    }
    jv_free(root);
    return true;
}

bool p36_lamq_open(p36_lamq **out, const char *dir, char *err, size_t errlen) {
    *out = NULL;
    p36_lamq *m = calloc(1, sizeof(*m));
    if (!m) return lamq_fail(err, errlen, "out of memory");
    m->ple.bin_fd = -1;
    m->embed.file_fd = -1;
    m->head.file_fd = -1;
    for (uint32_t i = 0; i < P36_LAMQ_MAX_LAYERS; i++) {
        m->layer[i].packed_fd = -1;
        m->layer[i].cold_fd = -1;
    }
    m->dir = strdup(dir);
    if (!m->dir) { free(m); return lamq_fail(err, errlen, "out of memory"); }

    if (!config_load(m, dir, err, errlen)) goto fail;

    char path[4096];
    snprintf(path, sizeof(path), "%s/manifest.json", dir);
    char *mtext = lamq_read_text(path, err, errlen);
    if (!mtext) goto fail;
    jv *manifest = json_parse(mtext, strlen(mtext));
    free(mtext);
    if (!manifest) { lamq_fail(err, errlen, "manifest.json: malformed"); goto fail; }
    {
        const char *format = jstr(jget(manifest, "format"));
        if (!format || strcmp(format, "qwen4-packed-1-split")) {
            lamq_fail(err, errlen, "manifest.json: unsupported format %s", format ? format : "?");
            jv_free(manifest);
            goto fail;
        }
    }
    jv_free(manifest);
    snprintf(path, sizeof(path), "%s/steering.safetensors", dir);
    m->steering = lamq_map(path, &m->steering_bytes, err, errlen);
    if (!m->steering) goto fail;
    /* Header gives the count; the table is allocated to fit. */
    uint64_t hlen;
    memcpy(&hlen, m->steering, 8);
    jv *h = json_parse((const char *)(m->steering + 8), (size_t)hlen);
    if (!h) { lamq_fail(err, errlen, "steering header: malformed"); goto fail; }
    m->n_steering_tensors = h->n; /* st_parse skips a __metadata__ entry */
    jv_free(h);
    m->steering_tensor = calloc(m->n_steering_tensors ? m->n_steering_tensors : 1,
                                sizeof(*m->steering_tensor));
    if (!m->steering_tensor) { lamq_fail(err, errlen, "out of memory"); goto fail; }
    uint32_t nst = 0;
    if (!st_parse(m->steering_tensor, m->n_steering_tensors, &nst, m->steering,
                  m->steering_bytes, path, err, errlen)) goto fail;
    m->n_steering_tensors = nst;

    if (!luts_build(m, dir, err, errlen)) goto fail;

    for (uint32_t i = 0; i < m->n_layers; i++) {
        p36_lamq_layer *l = &m->layer[i];
        l->index = (int)i;
        snprintf(path, sizeof(path), "%s/layer_%02u_meta.json", dir, i);
        char *text = lamq_read_text(path, err, errlen);
        if (!text) goto fail;
        jv *meta = json_parse(text, strlen(text));
        free(text);
        if (!meta) { lamq_fail(err, errlen, "%s: malformed JSON", path); goto fail; }

        snprintf(path, sizeof(path), "%s/layer_%02u_packed.safetensors", dir, i);
        l->packed = lamq_map_fd(path, &l->packed_bytes, &l->packed_fd, err, errlen);
        if (!l->packed) { jv_free(meta); goto fail; }
        if (!st_parse(l->tensor, P36_LAMQ_MAX_TENSORS, &l->n_tensors, l->packed,
                      l->packed_bytes, path, err, errlen)) { jv_free(meta); goto fail; }

        if (!layer_build_linears(m, l, meta, err, errlen) ||
            !layer_build_experts(m, l, meta, err, errlen)) { jv_free(meta); goto fail; }
        jv_free(meta);
    }

    snprintf(path, sizeof(path), "%s/embed_meta.json", dir);
    char pack[4096];
    snprintf(pack, sizeof(pack), "%s/embed_packed.safetensors", dir);
    if (!rows_build(&m->embed, path, pack, err, errlen)) goto fail;
    snprintf(path, sizeof(path), "%s/head_meta.json", dir);
    snprintf(pack, sizeof(pack), "%s/head_packed.safetensors", dir);
    if (!rows_build(&m->head, path, pack, err, errlen)) goto fail;
    if (!ple_build(&m->ple, dir, err, errlen)) goto fail;

    *out = m;
    return true;
fail:
    p36_lamq_close(m);
    return false;
}

void p36_lamq_close(p36_lamq *m) {
    if (!m) return;
    for (uint32_t i = 0; i < m->n_layers; i++) {
        p36_lamq_layer *l = &m->layer[i];
        for (uint32_t j = 0; j < l->n_tensors; j++) free(l->tensor[j].name);
        for (uint32_t j = 0; j < l->n_linears; j++) free((void *)l->linear[j].sub);
        free((void *)l->experts.signs);
        free(l->arena);
        if (l->packed) munmap((void *)l->packed, (size_t)l->packed_bytes);
        if (l->packed_fd >= 0) close(l->packed_fd);
        if (l->cold) munmap((void *)l->cold, (size_t)l->cold_bytes);
        if (l->cold_fd >= 0) close(l->cold_fd);
    }
    for (uint32_t i = 0; i < m->n_steering_tensors; i++) free(m->steering_tensor[i].name);
    free(m->steering_tensor);
    if (m->steering) munmap((void *)m->steering, (size_t)m->steering_bytes);
    if (m->embed.file) munmap((void *)m->embed.file, (size_t)m->embed.file_bytes);
    if (m->embed.file_fd >= 0) close(m->embed.file_fd);
    if (m->head.file) munmap((void *)m->head.file, (size_t)m->head.file_bytes);
    if (m->head.file_fd >= 0) close(m->head.file_fd);
    free(m->luts);
    if (m->ple.bucket_ids) munmap((void *)m->ple.bucket_ids, (size_t)m->ple.index_bytes);
    if (m->ple.bin_fd >= 0) close(m->ple.bin_fd);
    free(m->dir);
    free(m);
}

bool p36_lamq_rows_locate(const p36_lamq_rows *r, uint32_t row,
                          uint32_t *bucket, uint32_t *local) {
    if (row >= r->m) return false;
    uint32_t b = r->row_to_bucket[row];
    if (b >= r->n_buckets) return false;
    *bucket = b;
    *local = r->row_to_local[row];
    return *local < r->bucket[b].rows;
}

bool p36_lamq_ple_locate(const p36_lamq_ple *p, uint64_t row,
                         uint32_t *bucket, uint64_t *local) {
    if (row >= p->num_rows) return false;
    uint32_t b = p->bucket_ids[row];
    if (b >= p->n_buckets) return false;
    uint64_t block = row / p->block_rows;
    uint64_t start = block * p->block_rows;
    uint64_t count = 0;
    for (uint64_t i = start; i < row; i++) count += p->bucket_ids[i] == b;
    *bucket = b;
    *local = p->block_prefix[block * p->n_buckets + b] + count;
    return *local < p->bucket[b].rows;
}

bool p36_lamq_ple_read(const p36_lamq_ple *p, uint64_t row, uint8_t *dst, uint32_t cap) {
    uint32_t b;
    uint64_t local;
    if (!p36_lamq_ple_locate(p, row, &b, &local)) return false;
    uint32_t rb = p->bucket[b].row_bytes;
    if (cap < rb) return false;
    uint64_t off = p->bucket[b].byte_offset + local * rb;
    ssize_t got = pread(p->bin_fd, dst, rb, (off_t)off);
    return got == (ssize_t)rb;
}

/* ------------------------------------------------------------------- config */

/* config.json carries the numbers p36 bakes into its compile-time shape, so the
 * loader reads them back and the audit compares the two.  ple_layer_ids is
 * 1-based in the packer (layer "2" is the container's layer_01), which is why
 * the stored index is decremented here. */
bool p36_lamq_config_load(p36_lamq_config *cfg, const char *dir, char *err, size_t errlen) {
    memset(cfg, 0, sizeof(*cfg));
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    char *text = lamq_read_text(path, err, errlen);
    if (!text) return false;
    jv *root = json_parse(text, strlen(text));
    free(text);
    if (!root) return lamq_fail(err, errlen, "config.json: malformed");
    const jv *tc = jget(root, "text_config");
    if (!tc) tc = root;

    cfg->hidden_size = (uint32_t)jint(jget(tc, "hidden_size"));
    cfg->num_layers = (uint32_t)jint(jget(tc, "num_hidden_layers"));
    cfg->vocab_size = (uint32_t)jint(jget(tc, "vocab_size"));
    cfg->eos_token_id = (uint32_t)jint(jget(tc, "eos_token_id"));
    cfg->num_experts = (uint32_t)jint(jget(tc, "num_experts"));
    cfg->num_experts_per_tok = (uint32_t)jint(jget(tc, "num_experts_per_tok"));
    cfg->moe_intermediate = (uint32_t)jint(jget(tc, "moe_intermediate_size"));
    cfg->shared_expert_intermediate = (uint32_t)jint(jget(tc, "shared_expert_intermediate_size"));
    cfg->num_attention_heads = (uint32_t)jint(jget(tc, "num_attention_heads"));
    cfg->num_kv_heads = (uint32_t)jint(jget(tc, "num_key_value_heads"));
    cfg->head_dim = (uint32_t)jint(jget(tc, "head_dim"));
    cfg->linear_num_key_heads = (uint32_t)jint(jget(tc, "linear_num_key_heads"));
    cfg->linear_num_value_heads = (uint32_t)jint(jget(tc, "linear_num_value_heads"));
    cfg->linear_key_head_dim = (uint32_t)jint(jget(tc, "linear_key_head_dim"));
    cfg->linear_value_head_dim = (uint32_t)jint(jget(tc, "linear_value_head_dim"));
    cfg->linear_conv_kernel = (uint32_t)jint(jget(tc, "linear_conv_kernel_dim"));
    cfg->indexer_n_heads = (uint32_t)jint(jget(tc, "indexer_n_heads"));
    cfg->indexer_head_dim = (uint32_t)jint(jget(tc, "indexer_head_dim"));
    cfg->indexer_kv_heads = (uint32_t)jint(jget(tc, "indexer_kv_heads"));
    cfg->indexer_budget = (uint32_t)jint(jget(tc, "indexer_budget"));
    cfg->indexer_compress = (uint32_t)jint(jget(tc, "indexer_compress_ratio"));
    cfg->hc_count = (uint32_t)jint(jget(tc, "hc_count"));
    cfg->hc_lowrank = (uint32_t)jint(jget(tc, "hc_lowrank"));
    cfg->ngram_size = (uint32_t)jint(jget(tc, "ngram_size"));
    cfg->heads_per_ngram = (uint32_t)jint(jget(tc, "heads_per_ngram"));
    cfg->ple_embed_dim = (uint32_t)jint(jget(tc, "ple_embed_dim"));
    cfg->full_attn_interval = (uint32_t)jint(jget(tc, "full_attention_interval"));
    cfg->rms_norm_eps = (float)jreal(jget(tc, "rms_norm_eps"));
    const jv *rp = jget(tc, "rope_parameters");
    if (!rp) rp = tc;
    cfg->rope_theta = (float)jreal(jget(rp, "rope_theta"));
    cfg->partial_rotary_factor = (float)jreal(jget(rp, "partial_rotary_factor"));
    cfg->mrope_interleaved = jget(rp, "mrope_interleaved") && jget(rp, "mrope_interleaved")->b;
    const jv *sec = jget(rp, "mrope_section");
    for (uint32_t i = 0; sec && i < 3 && i < sec->n; i++)
        cfg->mrope_section[i] = (uint32_t)jint(jat(sec, i));
    /* The reference defaults this to True when the key is absent (codec.py). */
    cfg->norm_topk_prob = jget(tc, "norm_topk_prob") ? jget(tc, "norm_topk_prob")->b : true;
    cfg->tie_word_embeddings = jget(tc, "tie_word_embeddings") && jget(tc, "tie_word_embeddings")->b;
    const jv *pl = jget(tc, "ple_layer_ids");
    if (pl && pl->n) {
        const long long id = jint(jat(pl, 0));
        cfg->ple_layer = (uint32_t)(id > 0 ? id - 1 : 0);
    }
    jv_free(root);

    if (!cfg->hidden_size || !cfg->num_layers || !cfg->vocab_size || !cfg->num_experts)
        return lamq_fail(err, errlen, "config.json: missing core shape fields");
    if (cfg->rope_theta <= 0.0f || cfg->rms_norm_eps <= 0.0f)
        return lamq_fail(err, errlen, "config.json: bad rope_theta/rms_norm_eps");
    return true;
}
