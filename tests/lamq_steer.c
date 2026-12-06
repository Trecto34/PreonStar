/* Step-3 gate, part 2: the steering tensors the graph reads, on the device.
 *
 * steering.safetensors stores every non-quantized tensor as BF16, while the
 * qwen4exp loop reads the hyper-connection norms, the router, A_log, dt_bias,
 * the shared-expert gate and the PLE/indexer norms as f32.  Reading the BF16
 * bytes as f32 produces finite, plausible-looking garbage, so the uploader
 * widens those 294 tensors once (83 MiB) and this test disproves a
 * reinterpretation one tensor at a time: every element read back from the
 * device has to equal the host-side widening of the same source bytes, and
 * every tensor kept as BF16 has to come back byte-identical.
 *
 * usage: tests/lamq_steer MODEL_DIR [--layers N] [--quiet]
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_gpu.h"
#include "p36_lamq_model.h"

static double mib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0u) {
        if (m == 0u) bits = sign;
        else {
            uint32_t ex = 113u;
            while (!(m & 0x400u)) { m <<= 1; ex--; }
            bits = sign | (ex << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) bits = sign | 0x7F800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* Same suffix list as norm_is_one_plus in p36_lamq_gpu.c. */
static bool one_plus(const char *key) {
    static const char *const suffix[] = {
        ".hc_norm.weight", ".ple.norm_key.weight", ".ple.norm_query.weight",
        ".ple.norm_conv.weight", ".self_attn.q_norm.weight", ".self_attn.k_norm.weight",
        ".self_attn.indexer.q_layernorm.weight", ".self_attn.indexer.k_layernorm.weight",
    };
    const size_t klen = strlen(key);
    for (size_t i = 0; i < sizeof(suffix) / sizeof(suffix[0]); i++) {
        const size_t slen = strlen(suffix[i]);
        if (klen >= slen && strcmp(key + klen - slen, suffix[i]) == 0) return true;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--layers N] [--quiet]\n", argv[0]);
        return 2;
    }
    uint32_t layers = 2;
    bool quiet = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }

    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, argv[1], err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", argv[1], err);
        return 2;
    }
    p36_lamq_bind_report rep;
    if (!p36_lamq_bind_audit(m, &rep, false, err, sizeof(err))) {
        fprintf(stderr, "bind audit failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    p36_lamq_gpu *g = NULL;
    if (!p36_lamq_gpu_upload(&g, m, layers, !quiet, err, sizeof(err))) {
        fprintf(stderr, "upload failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    int fail = 0;
    /* Every tensor the bind table named has to be resident, and the widened set
     * has to be exactly the set the audit flagged. */
    if (g->n_steer_widened != rep.needs_f32_widen) {
        fprintf(stderr, "FAIL widened %u tensors, bind audit flagged %u\n",
                g->n_steer_widened, rep.needs_f32_widen);
        fail++;
    }
    if (g->n_steer > m->n_steering_tensors) {
        fprintf(stderr, "FAIL %u resident steering tensors from a %u-tensor pack\n",
                g->n_steer, m->n_steering_tensors);
        fail++;
    }

    uint32_t checked = 0, widened = 0, raw = 0, reinterpreted_differ = 0;
    uint64_t bytes = 0, widened_bytes = 0, widest = 0;
    const char *widest_key = "";
    uint8_t *got = NULL;
    uint64_t got_cap = 0;

    for (uint32_t i = 0; i < g->n_steer; i++) {
        const p36_lamq_gpu_steer *s = &g->steer_host[i];
        const p36_lamq_tensor *t = p36_lamq_steering_find(m, s->key);
        if (!t) {
            fprintf(stderr, "FAIL %s: key does not resolve in the container\n", s->key);
            fail++;
            continue;
        }
        if (s->bytes > got_cap) {
            uint8_t *grown = realloc(got, (size_t)s->bytes);
            if (!grown) {
                fprintf(stderr, "out of memory\n");
                free(got);
                p36_lamq_gpu_free(g);
                p36_lamq_close(m);
                return 2;
            }
            got = grown;
            got_cap = s->bytes;
        }
        if (!p36_gpu_tensor_read(g->steer, s->offset, got, s->bytes)) {
            fprintf(stderr, "FAIL %s: read back failed\n", s->key);
            fail++;
            continue;
        }
        bytes += s->bytes;
        if (s->bytes > widest) { widest = s->bytes; widest_key = s->key; }
        if (s->f32) {
            widened++;
            widened_bytes += s->bytes;
            const uint16_t *src = (const uint16_t *)t->data;
            const float *dst = (const float *)got;
            uint32_t bad = 0;
            for (uint32_t j = 0; j < s->elems; j++) {
                const float base = t->dtype == P36_LAMQ_DT_BF16 ? bf16_to_f32(src[j])
                                                                : f16_to_f32(src[j]);
                /* 1+w norms are folded at upload (norm_is_one_plus in p36_lamq_gpu.c). */
                const float want = one_plus(s->key) ? base + 1.0f : base;
                if (bits_of(dst[j]) != bits_of(want)) bad++;
            }
            if (bad) {
                fprintf(stderr, "FAIL %s: %u of %u elements wrong after widening\n", s->key,
                        bad, s->elems);
                fail++;
            }
            /* The failure this gate exists to block: reinterpreting the stored
             * bytes as f32 gives a *different* number, not a NaN. */
            if (s->elems && bits_of(((const float *)t->data)[0]) != bits_of(dst[0]))
                reinterpreted_differ++;
            checked++;
        } else {
            raw++;
            if (memcmp(t->data, got, (size_t)s->bytes)) {
                fprintf(stderr, "FAIL %s: %llu bytes differ from the pack\n", s->key,
                        (unsigned long long)s->bytes);
                fail++;
            }
            checked++;
        }
    }
    free(got);

    /* The host mirror has to be byte-identical to the device buffer: the loop
     * hands the graph's hyper-connection and PLE kernels (map, size, offset)
     * and they read this copy. */
    uint64_t map_bytes = 0;
    const uint8_t *map = p36_lamq_gpu_steer_map(g, &map_bytes);
    uint32_t mirror_bad = 0;
    if (!map || map_bytes != g->steer_bytes) {
        fprintf(stderr, "FAIL steering host mirror is %llu bytes, device has %llu\n",
                (unsigned long long)map_bytes, (unsigned long long)g->steer_bytes);
        fail++;
    } else {
        uint8_t *dev = malloc((size_t)map_bytes ? (size_t)map_bytes : 1);
        if (!dev || !p36_gpu_tensor_read(g->steer, 0, dev, map_bytes)) {
            fprintf(stderr, "FAIL could not read the steering buffer back\n");
            fail++;
        } else if (memcmp(dev, map, (size_t)map_bytes)) {
            for (uint64_t i = 0; i < map_bytes; i++) mirror_bad += dev[i] != map[i];
            fprintf(stderr, "FAIL host mirror differs from the device in %u bytes\n", mirror_bad);
            fail++;
        }
        free(dev);
    }

    /* A key the graph will never bind must not resolve to some other tensor. */
    if (p36_lamq_gpu_steer_find(g, "model.language_model.layers.0.dt_bias_missing")) {
        fprintf(stderr, "FAIL a bogus steering key resolved\n");
        fail++;
    }

    printf("\nsteering resident: %u tensors, %.2f MiB of device-local memory\n",
           g->n_steer, mib(g->steer_bytes));
    printf("  widened bf16 -> f32: %u tensors (%.2f MiB); kept as stored: %u (%.2f MiB)\n",
           widened, mib(widened_bytes), raw, mib(bytes - widened_bytes));
    printf("  verified %u tensors element by element, %d reinterpret as f32 would differ\n",
           checked, reinterpreted_differ);
    printf("  largest: %s (%.2f MiB)\n", widest_key, mib(widest));
    printf("  host mirror %.2f MiB, same layout (map + descriptor offset)\n", mib(map_bytes));
    printf("  resident totals: device %.3f GiB, host %.3f GiB, all %.3f GiB\n",
           (double)g->device_bytes / (1024.0 * 1024 * 1024),
           (double)g->host_bytes / (1024.0 * 1024 * 1024),
           (double)g->resident_bytes / (1024.0 * 1024 * 1024));
    if (reinterpreted_differ == 0) {
        fprintf(stderr, "FAIL no tensor would change under a f32 reinterpretation\n");
        fail++;
    }

    p36_lamq_gpu_free(g);
    p36_lamq_close(m);
    if (fail) {
        fprintf(stderr, "\n%d failure(s)\n", fail);
        return 1;
    }
    printf("\nOK\n");
    return 0;
}
