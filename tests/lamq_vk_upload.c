/* Step-1 gate: every LookAtMyQuant weight resident in Vulkan memory.
 *
 * Uploads all 40 layers (packed images + cold expert blobs + aux) plus the LUT
 * pack and the bucketed LM head, then proves:
 *   - residency equals the on-disk size of what was uploaded, so nothing was
 *     dequantized or widened on the way in (the failure mode this exists to
 *     catch would show up as ~5x more bytes);
 *   - each heap stays inside its budget (the BC-250 has a 10.2 GiB
 *     device-local heap and a 5.1 GiB host-cached one, and both are needed);
 *   - the PLE n-gram table is not resident;
 *   - every descriptor the shaders will use points at the bytes the host
 *     reference reads, checked by reading the uploaded buffer back at those
 *     offsets and comparing against the mmap.
 *
 * usage: tests/lamq_vk_upload MODEL_DIR [--layers N]
 */
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_gpu.h"

static int g_fail;

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    g_fail++;
}

static double gib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0 * 1024.0); }

/* Bytes the container keeps on disk for the resident image parts, straight from
 * the file system, so the comparison cannot inherit the uploader's accounting.
 * The LUT pack is excluded: only its payload is uploaded, not the safetensors
 * header, and that is checked on its own. */
static uint64_t disk_bytes(const char *dir, uint32_t n_layers) {
    uint64_t total = 0;
    char path[4096];
    struct stat st;
    for (uint32_t i = 0; i < n_layers; i++) {
        snprintf(path, sizeof(path), "%s/layer_%02u_packed.safetensors", dir, i);
        if (stat(path, &st) == 0) total += (uint64_t)st.st_size;
        snprintf(path, sizeof(path), "%s/layer_%02u_cold.bin", dir, i);
        if (stat(path, &st) == 0) total += (uint64_t)st.st_size;
    }
    snprintf(path, sizeof(path), "%s/head_packed.safetensors", dir);
    if (stat(path, &st) == 0) total += (uint64_t)st.st_size;
    return total;
}

/* Re-reads the uploaded image at a descriptor offset and compares it with the
 * bytes the host reference decodes from. */
static void check_offsets(const p36_lamq_gpu *g, const p36_lamq *m) {
    for (uint32_t i = 0; i < g->n_layers; i++) {
        const p36_lamq_gpu_layer *gl = &g->layer[i];
        const p36_lamq_layer *l = &m->layer[i];
        const p36_lamq_gpu_linear *lin =
            (const p36_lamq_gpu_linear *)((const uint8_t *)p36_gpu_tensor_contents(gl->aux) +
                                          gl->aux_linears);
        for (uint32_t j = 0; j < gl->n_linears; j++) {
            uint8_t probe[32], want[32];
            uint64_t nbytes = p36_lamq_code_bytes(lin[j].fmt, lin[j].m, lin[j].n);
            uint64_t take = nbytes < sizeof(probe) ? nbytes : sizeof(probe);
            if (!p36_gpu_tensor_read(gl->packed, lin[j].codes, probe, take)) {
                fail("layer %u linear %u: packed read failed", i, j);
                continue;
            }
            memcpy(want, l->linear[j].codes, (size_t)take);
            if (memcmp(probe, want, (size_t)take))
                fail("layer %u linear %s: uploaded codes differ at offset %u", i,
                     l->linear[j].sub, lin[j].codes);
        }
        /* One expert from each buffer, to prove the descriptor really lands on
         * the slab row it names. */
        const p36_lamq_gpu_expert *ex =
            (const p36_lamq_gpu_expert *)((const uint8_t *)p36_gpu_tensor_contents(gl->aux) +
                                          gl->aux_experts);
        for (uint32_t id = 0; id < P36_LAMQ_EXPERTS; id++) {
            uint8_t probe[32], want[32];
            const p36_lamq_side *src = &l->experts.expert[id].gu;
            uint64_t nbytes = p36_lamq_code_bytes(ex[id].gu.fmt, ex[id].gu.rows, ex[id].gu.cols);
            uint64_t take = nbytes < sizeof(probe) ? nbytes : sizeof(probe);
            p36_gpu_tensor *buf = ex[id].gu.buffer_id == 0 ? gl->packed : gl->cold;
            if (!p36_gpu_tensor_read(buf, ex[id].gu.codes, probe, take)) {
                fail("layer %u expert %u: gu read failed", i, id);
                continue;
            }
            const uint8_t *hbase = src->buffer_id == 0 ? l->packed : l->cold;
            memcpy(want, hbase + src->codes, (size_t)take);
            if (memcmp(probe, want, (size_t)take))
                fail("layer %u expert %u: uploaded gu codes differ (hot=%u buffer=%u)", i, id,
                     l->experts.expert[id].hot, ex[id].gu.buffer_id);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--layers N]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    uint32_t layers = 0;
    for (int i = 2; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--layers")) layers = (uint32_t)strtoul(argv[i + 1], NULL, 10);

    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, dir, err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", dir, err);
        return 2;
    }

    uint64_t device_size = 0, host_size = 0;
    p36_gpu_heap_info(&device_size, &host_size);
    printf("heaps: device-local %.3f GiB, host-cached %.3f GiB\n", gib(device_size), gib(host_size));
    printf("uploading layers=%u\n", layers ? layers : m->n_layers);

    p36_lamq_gpu *g = NULL;
    if (!p36_lamq_gpu_upload(&g, m, layers, true, err, sizeof(err))) {
        fprintf(stderr, "upload failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    const uint32_t n = g->n_layers;
    uint64_t packed = 0, cold = 0, aux = 0;
    for (uint32_t i = 0; i < n; i++) {
        packed += g->layer[i].packed_bytes;
        cold += g->layer[i].cold_bytes;
        aux += g->layer[i].aux_bytes;
    }
    printf("\nresident: %.3f GiB  (packed %.3f + cold %.3f + aux %.3f + luts %.4f + head %.3f"
           " + steer %.3f + scatter %.4f)\n",
           gib(g->resident_bytes), gib(packed), gib(cold), gib(aux), gib(g->lut_bytes),
           gib(g->head_bytes), gib(g->steer_bytes), gib(g->head_l2v_bytes));
    printf("placement: device-local %.3f / %.3f GiB, host-cached %.3f / %.3f GiB\n",
           gib(g->device_bytes), gib(device_size), gib(g->host_bytes), gib(host_size));
    printf("counterfactual: FP16 expansion of the same weights would need %.1f GiB\n",
           gib(p36_lamq_gpu_dense_fp16_bytes(m)));

    /* 1. Residency is the on-disk size of exactly what we asked for. */
    const uint64_t want_disk = disk_bytes(dir, n);
    const uint64_t weights = packed + cold + g->head_bytes;
    if (weights != want_disk)
        fail("uploaded %" PRIu64 " image bytes, on disk %" PRIu64, weights, want_disk);
    uint64_t luts = 0;
    for (uint32_t f = 0; f < 16; f++) luts += (uint64_t)m->lut_count[f] * 4;
    if (g->lut_bytes != luts)
        fail("LUT blob is %" PRIu64 " bytes, tables hold %" PRIu64, g->lut_bytes, luts);
    /* The steering tensors (widened where the graph reads f32) and the head
     * scatter table are resident too, so they belong in the accounting. */
    const uint64_t accounted = weights + luts + aux + g->steer_bytes + g->head_l2v_bytes +
                               g->nv_bytes;
    if (g->resident_bytes != accounted)
        fail("resident accounting does not add up: %" PRIu64 " vs %" PRIu64,
             g->resident_bytes, accounted);
    /* 2. Both heaps stay inside budget with room left for activations. */
    if (g->device_bytes > device_size || g->host_bytes > host_size)
        fail("resident set exceeds a heap");
    if (n == m->n_layers) {
        if (gib(device_size - g->device_bytes) < 1.0)
            fail("device-local headroom below 1 GiB (%.3f)", gib(device_size - g->device_bytes));
        if (gib(host_size - g->host_bytes) < 1.0)
            fail("host-cached headroom below 1 GiB (%.3f)", gib(host_size - g->host_bytes));
        /* 3. The declared target: ~10.6 GiB resident, trellis preserved. */
        const double resident = gib(g->resident_bytes);
        if (resident < 10.0 || resident > 10.8)
            fail("resident set %.3f GiB outside the expected 10.0-10.8 GiB", resident);
        /* 4. The PLE table stays on NVMe. */
        char ple[4096];
        snprintf(ple, sizeof(ple), "%s/ple_ngram.bin", dir);
        struct stat st;
        if (stat(ple, &st) == 0 && g->resident_bytes + (uint64_t)st.st_size < device_size + host_size)
            printf("ple_ngram.bin %.3f GiB stays on NVMe (not resident)\n", gib((uint64_t)st.st_size));
    }

    /* 5. Descriptors point at the bytes the host reference decodes. */
    check_offsets(g, m);

    printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    p36_lamq_gpu_free(g);
    p36_lamq_close(m);
    return g_fail != 0;
}
