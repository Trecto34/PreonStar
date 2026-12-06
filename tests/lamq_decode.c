/* Greedy M=1 decode through the LAMQ loop, with trap-4 diagnostics.
 *
 * usage: tests/lamq_decode MODEL_DIR --ids 1,2,3 [--steps N] [--layers N]
 *                                   [--trace] [--kv-cap N]
 *
 * The prompt is given as raw token ids (tests/lamq_tok.py encodes and decodes
 * with the container's own tokenizer.json), which keeps the tokenizer out of
 * the way until the loop produces coherent ids.  With --trace the loop prints
 * norm/min/max/non-finite after each sub-block of layers 0, 1 (the PLE layer)
 * and 3, plus the final norm and the top logits.
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "p36_lamq_forward.h"
#include "p36_lamq_gpu.h"
#include "p36_lamq_model.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint32_t argmax(const float *v, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL_DIR --ids 1,2,3 [--steps N] [--layers N] [--trace]\n",
                argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    uint32_t ids[512];
    uint32_t n_ids = 0;
    uint32_t steps = 16, layers = 0, kv_cap = 512;
    bool trace = false, use_prefill = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            char *list = argv[++i], *tok = strtok(list, ",");
            while (tok && n_ids < 512) {
                ids[n_ids++] = (uint32_t)strtoul(tok, NULL, 10);
                tok = strtok(NULL, ",");
            }
        } else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv-cap") && i + 1 < argc) kv_cap = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trace")) trace = true;
        else if (!strcmp(argv[i], "--prefill")) use_prefill = true;
        else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!n_ids) {
        fprintf(stderr, "--ids is required (see tests/lamq_tok.py)\n");
        return 2;
    }

    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, dir, err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", dir, err);
        return 2;
    }
    p36_lamq_gpu *g = NULL;
    const double t_load = now_ms();
    if (!p36_lamq_gpu_upload(&g, m, layers, false, err, sizeof(err))) {
        fprintf(stderr, "upload failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }
    printf("resident %.3f GiB (device %.3f + host %.3f), loaded in %.0f ms\n",
           (double)g->resident_bytes / (1024.0 * 1024 * 1024),
           (double)g->device_bytes / (1024.0 * 1024 * 1024),
           (double)g->host_bytes / (1024.0 * 1024 * 1024), now_ms() - t_load);

    p36_lamq_session *s = NULL;
    if (!p36_lamq_session_open(&s, g, kv_cap, err, sizeof(err))) {
        fprintf(stderr, "session: %s\n", err);
        p36_lamq_gpu_free(g);
        p36_lamq_close(m);
        return 1;
    }

    uint32_t pos = 0;
    printf("\nprompt ids:");
    for (uint32_t i = 0; i < n_ids; i++) printf(" %u", ids[i]);
    printf("\n");

    const double t_prompt = now_ms();
    if (use_prefill && n_ids > 1u) {
        if (!p36_lamq_prefill(s, ids, n_ids, pos, err, sizeof(err))) {
            fprintf(stderr, "prefill failed: %s\n", err);
            p36_lamq_session_free(s);
            p36_lamq_gpu_free(g);
            p36_lamq_close(m);
            return 1;
        }
        pos += n_ids;
    } else {
        for (uint32_t i = 0; i < n_ids; i++) {
            const bool show = trace && (i + 1 == n_ids);
            if (show) printf("\n== step %u, token %u, pos %u ==\n", 0u, ids[i], pos);
            if (!p36_lamq_step(s, ids[i], pos++, show, err, sizeof(err))) {
                fprintf(stderr, "step %u failed: %s\n", pos, err);
                p36_lamq_session_free(s);
                p36_lamq_gpu_free(g);
                p36_lamq_close(m);
                return 1;
            }
            if (i + 1 < n_ids) {
                const float *l = p36_lamq_logits(s);
                const float want = l[ids[i + 1]];
                uint32_t rank = 0;
                for (uint32_t v = 0; v < m->vocab_size; v++) if (l[v] > want) rank++;
                printf("  after id %-7u -> id %-7u rank %-7u (logit %.3f)\n", ids[i], ids[i + 1],
                       rank, want);
            }
        }
    }
    const double prompt_ms = now_ms() - t_prompt;

    /* Teacher forcing: after each prompt token, where does the *true* next id
     * rank?  This is the objective signal while the loop is being brought up. */
    printf("teacher-forced ranks (rank of the actual next prompt token):\n");

    const p36_lamq_session_stats *st = p36_lamq_session_get_stats(s);
    const uint32_t vocab = m->vocab_size;
    const float *logits = p36_lamq_logits(s);
    printf("\ngenerated ids:");
    uint32_t next = argmax(logits, vocab);
    printf(" %u", next);
    fflush(stdout);
    const double t_gen = now_ms();
    uint32_t generated = 0;
    for (uint32_t step = 0; step < steps; step++) {
        const bool show = trace && step == 0;
        if (show) printf("\n== decode step %u, token %u, pos %u ==\n", step, next, pos);
        if (!p36_lamq_step(s, next, pos++, show, err, sizeof(err))) {
            fprintf(stderr, "decode step %u failed: %s\n", step, err);
            p36_lamq_session_free(s);
            p36_lamq_gpu_free(g);
            p36_lamq_close(m);
            return 1;
        }
        generated++;
        next = argmax(p36_lamq_logits(s), vocab);
        printf(" %u", next);
        fflush(stdout);
        if (next == m->eos_token_id) break;
    }
    const double gen_ms = now_ms() - t_gen;
    printf("\n");

    /* Top-5 of the last logits, with the ids, for the coherence check. */
    printf("\ntop logits of the last step:");
    {
        const float *l = p36_lamq_logits(s);
        for (int rank = 0; rank < 5; rank++) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < vocab; i++) if (l[i] > l[best]) best = i;
            printf(" %u:%.3f", best, l[best]);
            ((float *)l)[best] = -1e30f;
        }
        printf("\n");
    }

    printf("\nprompt: %u tokens in %.0f ms (%.1f ms/token)\n", n_ids, prompt_ms,
           n_ids ? prompt_ms / (double)n_ids : 0.0);
    printf("decode: %u tokens in %.0f ms = %.3f tok/s (%.1f ms/token)\n", generated, gen_ms,
           gen_ms > 0.0 ? generated * 1000.0 / gen_ms : 0.0,
           generated ? gen_ms / (double)generated : 0.0);
    static const char *names[P36_LAMQ_STAGE_COUNT] = { "embed", "ple", "hc mix", "gdn", "attn",
                                                       "moe", "head" };
    const double total_steps = (double)(st->steps ? st->steps : 1);
    printf("per-stage (average over %u steps, includes a GPU sync per stage):\n", st->steps);
    for (int i = 0; i < P36_LAMQ_STAGE_COUNT; i++)
        printf("  %-8s %8.1f ms/token   |max| %10.2f  nonfinite %u\n", names[i],
               st->stage_ms[i] / total_steps, st->stage_absmax[i], st->stage_bad[i]);

    p36_lamq_session_free(s);
    p36_lamq_gpu_free(g);
    p36_lamq_close(m);
    return 0;
}
