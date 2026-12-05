/* Host reference decoders for the LookAtMyQuant container.
 *
 * Matches runtime_cuda/qwen4/codec.py (decode_trellis / unpack_lm /
 * unfold_signs) and runtime_cuda/qwen4/model.py (_packed_matvec_or_matmul,
 * PackedQwen4Linear._post).  Kept dependency free and allocation light: the
 * matvec decodes one row at a time, so a 8192x2048 linear needs 32 KB of
 * scratch, not 64 MB of dequantized weights.
 */

#include "p36_lamq_ref.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* format_metadata.py E2M1 and e4m3_table_np (the NaN codes 0x7F/0xFF read 0). */
const float p36_lamq_ref_e2m1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };

/* E4M3 grid, index = byte; the NaN codes 0x7F/0xFF read as 0 like the reference. */
/* E4M3 grid, index = byte; the NaN codes 0x7F/0xFF read as 0 like the reference. */
const float p36_lamq_ref_e4m3[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f,
};

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, b;
    if (!e) {
        if (!m) {
            b = sign;
        } else {
            uint32_t ex = 127 - 15 + 1;
            while (!(m & 0x400)) {
                m <<= 1;
                ex--;
            }
            m &= 0x3ff;
            b = sign | (ex << 23) | (m << 13);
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

void p36_lamq_ref_fwht(float *v, uint32_t n) {
    for (uint32_t h = 1; h < n; h <<= 1)
        for (uint32_t i = 0; i < n; i += h * 2)
            for (uint32_t j = 0; j < h; j++) {
                float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
    float inv = (float)(1.0 / sqrt((double)n));
    for (uint32_t i = 0; i < n; i++) v[i] *= inv;
}

const float *p36_lamq_ref_lut(const p36_lamq *m, uint32_t fmt) {
    if (fmt >= 16 || !m->lut_count[fmt]) return NULL;
    return m->luts + m->lut_offset[fmt];
}

static bool have_codec(uint32_t fmt) {
    switch (fmt) {
    case P36_LAMQ_FMT_RTR1: case P36_LAMQ_FMT_RTR2:
    case P36_LAMQ_FMT_RTR3: case P36_LAMQ_FMT_RTR4:
    case P36_LAMQ_FMT_LM4: case P36_LAMQ_FMT_LM5:
    case P36_LAMQ_FMT_LM6: case P36_LAMQ_FMT_LM8:
    case P36_LAMQ_FMT_NVFP4R: case P36_LAMQ_FMT_FP16:
        return true;
    default:
        return false;
    }
}

bool p36_lamq_ref_packed_from_linear(const p36_lamq *m, const p36_lamq_linear *lin,
                                     p36_lamq_packed *p) {
    if (!lin || !have_codec(lin->fmt)) return false;
    memset(p, 0, sizeof(*p));
    p->fmt = lin->fmt;
    p->rows = lin->m;
    p->cols = lin->n;
    p->codes = lin->codes;
    p->scales = lin->scales;
    p->block_scales = lin->block_scales;
    p->outer = lin->outer;
    p->s_blk = lin->s_blk;
    p->s_in = lin->s_in;
    p->s_out = lin->s_out;
    p->lut = p36_lamq_ref_lut(m, lin->fmt);
    return p->codes && (lin->fmt == P36_LAMQ_FMT_FP16 || lin->fmt == P36_LAMQ_FMT_NVFP4R ||
                        (p->scales && p->lut));
}

bool p36_lamq_ref_packed_from_side(const p36_lamq *m, const p36_lamq_expert_table *t,
                                   const p36_lamq_side *side, p36_lamq_packed *p) {
    if (!side || !have_codec(side->fmt)) return false;
    const uint8_t *base = side->buffer_id == 0 ? t->packed : t->cold;
    uint64_t nbytes = side->buffer_id == 0 ? t->packed_bytes : t->cold_bytes;
    uint64_t need = p36_lamq_code_bytes(side->fmt, side->rows, side->cols);
    if (!base || (uint64_t)side->codes + need > nbytes) return false;
    if (side->fmt != P36_LAMQ_FMT_FP16 &&
        (uint64_t)side->scale + (uint64_t)side->rows * 2 > nbytes) return false;
    memset(p, 0, sizeof(*p));
    p->fmt = side->fmt;
    p->rows = side->rows;
    p->cols = side->cols;
    p->codes = base + side->codes;
    /* NVFP4R expert sides would need block scales/outer/s_blk, which the flat
     * descriptor does not carry; the released model has none. */
    p->scales = base + side->scale;
    p->s_in = t->signs + side->s_in;
    p->s_out = t->signs + side->s_out;
    p->lut = p36_lamq_ref_lut(m, side->fmt);
    return side->fmt == P36_LAMQ_FMT_FP16 || p->lut;
}

/* One row of packed weights, `cols` floats.  Element order is the input order
 * the matvec uses; trellis rows are stored back to front, lm rows front to
 * back, nvfp4 nibbles low first. */
bool p36_lamq_ref_decode_row(const p36_lamq_packed *p, uint32_t row, float *dst) {
    if (row >= p->rows) return false;
    switch (p->fmt) {
    case P36_LAMQ_FMT_FP16: {
        const uint16_t *w = (const uint16_t *)p->codes + (size_t)row * p->cols;
        for (uint32_t i = 0; i < p->cols; i++) dst[i] = f16_to_f32(w[i]);
        return true;
    }
    case P36_LAMQ_FMT_NVFP4R: {
        const uint8_t *c = p->codes + (size_t)row * (p->cols / 2);
        const uint8_t *bs = p->block_scales + (size_t)row * (p->cols / 16);
        float outer = p->outer ? *p->outer : 1.0f;
        for (uint32_t i = 0; i < p->cols; i++)
            dst[i] = p36_lamq_ref_e2m1[(c[i >> 1] >> (4 * (i & 1))) & 15] *
                     p36_lamq_ref_e4m3[bs[i >> 4]] * outer;
        return true;
    }
    default: break;
    }

    uint32_t k = p36_lamq_fmt_bits(p->fmt);
    uint32_t nw = p->cols * k / 32;
    const uint32_t *w = (const uint32_t *)p->codes + (size_t)row * nw;
    float sc = f16_to_f32(((const uint16_t *)p->scales)[row]);

    if (p->fmt <= P36_LAMQ_FMT_RTR4) {
        /* 12-bit trellis state sliding window, low `k` bits of each state used
         * by the LUT; state (n-1-i) belongs to weight i. */
        for (uint32_t i = 0; i < p->cols; i++) {
            long bp = (long)(p->cols - 1 - i) * k;
            uint32_t wi = (uint32_t)(bp >> 5), off = (uint32_t)(bp & 31);
            uint64_t u0 = wi < nw ? w[wi] : 0;
            uint64_t u1 = wi + 1 < nw ? w[wi + 1] : 0;
            uint32_t st = (uint32_t)(((u0 | (u1 << 32)) >> off) & 4095);
            dst[i] = p->lut[st] * sc;
        }
        return true;
    }

    const uint8_t *b = (const uint8_t *)(p->codes + (size_t)row * nw * 4);
    for (uint32_t i = 0; i < p->cols; i++) {
        uint32_t idx;
        if (k == 8) {
            idx = b[i];
        } else if (k == 4) {
            idx = (b[i >> 1] >> (4 * (i & 1))) & 15;
        } else if (k == 6) {
            const uint8_t *t = b + 3 * (i >> 2);
            uint32_t v = t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16);
            idx = (v >> (6 * (i & 3))) & 63;
        } else { /* 5 */
            long bp = (long)i * 5;
            uint32_t wi = (uint32_t)(bp >> 5), off = (uint32_t)(bp & 31);
            uint64_t u0 = wi < nw ? w[wi] : 0;
            uint64_t u1 = wi + 1 < nw ? w[wi + 1] : 0;
            idx = (uint32_t)(((u0 | (u1 << 32)) >> off) & 31);
        }
        dst[i] = p->lut[idx] * sc;
    }
    return true;
}

bool p36_lamq_ref_decode(const p36_lamq_packed *p, float *out) {
    for (uint32_t r = 0; r < p->rows; r++)
        if (!p36_lamq_ref_decode_row(p, r, out + (size_t)r * p->cols)) return false;
    return true;
}

bool p36_lamq_ref_matvec(const p36_lamq_packed *p, const float *x, float *y) {
    float *row = malloc((size_t)p->cols * sizeof(float));
    if (!row) return false;
    bool ok = true;
    for (uint32_t r = 0; r < p->rows && ok; r++) {
        ok = p36_lamq_ref_decode_row(p, r, row);
        float acc = 0.0f;
        for (uint32_t i = 0; i < p->cols; i++) acc += x[i] * row[i];
        y[r] = acc;
    }
    free(row);
    return ok;
}

/* The normalized 16-element block Hadamard (`x_blk @ (H_16/4).T`) is exactly
 * an in-place FWHT of one block: H/4 == fwht_1/sqrt(16). */
static void block16_rht(float *v, uint32_t n, const int8_t *s_blk) {
    for (uint32_t b = 0; b < n; b += 16) {
        float t[16];
        for (uint32_t i = 0; i < 16; i++) t[i] = v[b + i] * (float)s_blk[i];
        for (uint32_t h = 1; h < 16; h <<= 1)
            for (uint32_t i = 0; i < 16; i += h * 2)
                for (uint32_t j = 0; j < h; j++) {
                    float a = t[i + j], c = t[i + j + h];
                    t[i + j] = a + c;
                    t[i + j + h] = a - c;
                }
        for (uint32_t i = 0; i < 16; i++) v[b + i] = t[i] * 0.25f;
    }
}

bool p36_lamq_ref_gemv(const p36_lamq_packed *p, const float *x, float *y) {
    bool rotate = p->fmt != P36_LAMQ_FMT_FP16;
    float *xr = malloc((size_t)p->cols * sizeof(float));
    if (!xr) return false;
    if (!rotate) {
        memcpy(xr, x, (size_t)p->cols * sizeof(float));
    } else if (p->fmt == P36_LAMQ_FMT_NVFP4R) {
        if (!p->s_blk || (p->cols & 15)) {
            free(xr);
            return false;
        }
        memcpy(xr, x, (size_t)p->cols * sizeof(float));
        block16_rht(xr, p->cols, p->s_blk);
    } else if (p->s_in) {
        for (uint32_t i = 0; i < p->cols; i++) xr[i] = x[i] * (float)p->s_in[i];
        p36_lamq_ref_fwht(xr, p->cols);
    } else {
        memcpy(xr, x, (size_t)p->cols * sizeof(float));
    }
    bool ok = p36_lamq_ref_matvec(p, xr, y);
    free(xr);
    if (!ok) return false;
    if (p->s_out && rotate) {
        p36_lamq_ref_fwht(y, p->rows);
        for (uint32_t i = 0; i < p->rows; i++) y[i] *= (float)p->s_out[i];
    }
    return true;
}

bool p36_lamq_ref_linear(const p36_lamq *m, const p36_lamq_linear *lin,
                         const float *x, float *y) {
    p36_lamq_packed p;
    if (!p36_lamq_ref_packed_from_linear(m, lin, &p)) return false;
    if (!p36_lamq_ref_gemv(&p, x, y)) return false;
    if (lin->row_scale)
        for (uint32_t i = 0; i < lin->m; i++) y[i] *= lin->row_scale[i];
    if (lin->has_lora && lin->lora_a && lin->lora_b) {
        uint32_t rank = lin->lora_rank;
        float *dx = calloc(rank, sizeof(float));
        if (!dx) return false;
        for (uint32_t i = 0; i < lin->n; i++) {
            float xi = x[i];
            for (uint32_t r = 0; r < rank; r++) dx[r] += xi * lin->lora_a[(size_t)r * lin->n + i];
        }
        for (uint32_t r = 0; r < rank; r++) {
            float d = dx[r];
            for (uint32_t i = 0; i < lin->m; i++) y[i] += d * lin->lora_b[(size_t)i * rank + r];
        }
        free(dx);
    }
    return true;
}

bool p36_lamq_ref_expert_side(const p36_lamq *m, const p36_lamq_expert_table *t,
                              const p36_lamq_side *side, const float *x, float *y) {
    p36_lamq_packed p;
    if (!p36_lamq_ref_packed_from_side(m, t, side, &p)) return false;
    return p36_lamq_ref_gemv(&p, x, y);
}

bool p36_lamq_ref_rows_row(const p36_lamq *m, const p36_lamq_rows *r,
                           uint32_t row, float *out) {
    uint32_t b, local;
    if (!p36_lamq_rows_locate(r, row, &b, &local)) return false;
    const p36_lamq_bucket *bk = &r->bucket[b];
    if (bk->fmt == P36_LAMQ_FMT_FP16) {
        if (!r->dense) return false;
        const uint16_t *d = (const uint16_t *)r->dense + (size_t)local * r->n;
        /* The dense bucket is BF16 despite its fp16 label; both are 2 bytes. */
        for (uint32_t i = 0; i < r->n; i++) {
            if (bk->dtype == P36_LAMQ_DT_BF16) {
                uint32_t u = (uint32_t)d[i] << 16;
                memcpy(&out[i], &u, 4);
            } else {
                out[i] = f16_to_f32(d[i]);
            }
        }
        return true;
    }
    p36_lamq_packed p;
    memset(&p, 0, sizeof(p));
    p.fmt = bk->fmt;
    p.rows = bk->rows;
    p.cols = r->n;
    p.codes = bk->codes;
    p.scales = bk->scales;
    p.lut = p36_lamq_ref_lut(m, bk->fmt);
    if (!bk->codes || !bk->scales || !p.lut) return false;
    /* Rows are stored in trellis order: take row `local` of the bucket by
     * treating the row stride as `row_bytes`. */
    const uint8_t *codes = bk->codes + (size_t)local * bk->row_bytes;
    const uint8_t *scales = bk->scales + (size_t)local * 2;
    p.codes = codes;
    p.scales = scales;
    if (!p36_lamq_ref_decode_row(&p, 0, out)) return false;
    if (bk->s_in) {
        p36_lamq_ref_fwht(out, r->n);
        for (uint32_t i = 0; i < r->n; i++) out[i] *= (float)bk->s_in[i];
    }
    return true;
}

bool p36_lamq_ref_ple_row(const p36_lamq *m, uint64_t row, uint8_t *raw,
                          uint32_t cap, float *out) {
    uint32_t b;
    uint64_t local;
    if (!p36_lamq_ple_locate(&m->ple, row, &b, &local)) return false;
    const p36_lamq_bucket *bk = &m->ple.bucket[b];
    if (!p36_lamq_ple_read(&m->ple, row, raw, cap)) return false;
    p36_lamq_packed p;
    memset(&p, 0, sizeof(p));
    p.fmt = bk->fmt;
    p.rows = 1;
    p.cols = m->ple.dim;
    p.codes = raw;
    p.scales = raw + bk->row_bytes - 2; /* the row ends with its f16 scale */
    p.lut = p36_lamq_ref_lut(m, bk->fmt);
    if (!p.lut) return false;
    if (!p36_lamq_ref_decode_row(&p, 0, out)) return false;
    if (bk->s_in) {
        p36_lamq_ref_fwht(out, m->ple.dim);
        for (uint32_t i = 0; i < m->ple.dim; i++) out[i] *= (float)bk->s_in[i];
    }
    return true;
}
