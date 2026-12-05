/* Step-3 gate, part 1: bind the qwen4exp graph's tensors to the LAMQ container.
 *
 * The layer loop cannot be wired until every tensor the graph asks for is known
 * to exist with the right shape and read type.  This walks the same list
 * core_09_weights_bind.inc uses, resolves each entry against steering.safetensors
 * or the packed layer images, reports which ones must be widened from BF16 to
 * F32 (the graph reads norms, A_log, dt_bias, router and the shared-expert gate
 * as f32), and proves the bucketed embedding and LM head cover the vocabulary
 * exactly once, so bucket rows map back to the right token ids.
 *
 * usage: tests/lamq_bind MODEL_DIR [--quiet]
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_model.h"

static double mib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

/* What the layer loop is going to do with these tensors, printed once so the
 * wiring cannot silently disagree with the bind audit. */
static void print_plan(const p36_lamq *m, const p36_lamq_config *cfg) {
    printf("\nlayer kinds: %u recurrent (GDN), %u full attention, PLE on layer %u\n",
           cfg->num_layers - 10u, 10u, cfg->ple_layer);
    printf("hyper-connection: %u streams x %u hidden, down/up low rank %u, inject rows %u\n",
           cfg->hc_count, cfg->hidden_size, cfg->hc_lowrank, cfg->hc_count);
    printf("moe: %u experts, top-%u, intermediate %u, shared %u\n", cfg->num_experts,
           cfg->num_experts_per_tok, cfg->moe_intermediate, cfg->shared_expert_intermediate);
    printf("gdn: %u key heads x %u, %u value heads x %u, conv kernel %u\n",
           cfg->linear_num_key_heads, cfg->linear_key_head_dim, cfg->linear_num_value_heads,
           cfg->linear_value_head_dim, cfg->linear_conv_kernel);
    printf("attention: %u heads, %u kv heads, head_dim %u, rope_theta %.0f, "
           "partial rotary %.2f, mrope section [%u %u %u]\n",
           cfg->num_attention_heads, cfg->num_kv_heads, cfg->head_dim, (double)cfg->rope_theta,
           (double)cfg->partial_rotary_factor, cfg->mrope_section[0], cfg->mrope_section[1],
           cfg->mrope_section[2]);
    printf("norm eps %.1e, norm_topk_prob %d, tie embeddings %d\n", (double)cfg->rms_norm_eps,
           (int)cfg->norm_topk_prob, (int)cfg->tie_word_embeddings);
    printf("packs: embed %u rows x %u, head %u rows, %u buckets\n", m->embed.m, m->embed.n,
           m->head.m, m->head.n_buckets);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--quiet]\n", argv[0]);
        return 2;
    }
    const bool quiet = argc > 2 && !strcmp(argv[2], "--quiet");

    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, argv[1], err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", argv[1], err);
        return 2;
    }
    p36_lamq_config cfg;
    if (!p36_lamq_config_load(&cfg, argv[1], err, sizeof(err))) {
        fprintf(stderr, "config: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }
    print_plan(m, &cfg);

    p36_lamq_bind_report rep;
    if (!p36_lamq_bind_audit(m, &rep, !quiet, err, sizeof(err))) {
        fprintf(stderr, "bind audit failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    printf("\nresolved %u tensor bindings over %u layers "
           "(%u recurrent + %u full attention)\n", rep.resolved, rep.layers,
           rep.layers_recurrent, rep.layers_full);
    printf("steering tensors the graph reads as f32: %u (%.2f MiB once widened)\n",
           rep.needs_f32_widen, mib(rep.widen_bytes));
    printf("head rows %u in %u buckets, embedding rows %u — both bijective with the vocab\n",
           rep.head_rows, rep.head_buckets, m->embed.m);

    /* Spot-check the mapping in the direction the argmax needs: a bucket-local
     * row has to resolve back to the token id it belongs to. */
    printf("\nsample token id -> (bucket, local):\n");
    const uint32_t probes[] = { 0, 1, 248044, 100000, 248319 };
    for (uint32_t i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        uint32_t b = 0, local = 0;
        if (!p36_lamq_rows_locate(&m->head, probes[i], &b, &local)) {
            fprintf(stderr, "FAIL head row %u does not resolve\n", probes[i]);
            p36_lamq_close(m);
            return 1;
        }
        printf("  %-7u -> bucket %-2u local %-6u (%s, %u rows)\n", probes[i], b, local,
               p36_lamq_fmt_name(m->head.bucket[b].fmt), m->head.bucket[b].rows);
    }

    /* The same id through the embedding pack: the two packs are separate, so
     * their bucket layouts are not required to agree, only their vocab order. */
    printf("\nsample token id -> embedding (bucket, local):\n");
    for (uint32_t i = 0; i < sizeof(probes) / sizeof(probes[0]); i++) {
        uint32_t b = 0, local = 0;
        if (!p36_lamq_rows_locate(&m->embed, probes[i], &b, &local)) {
            fprintf(stderr, "FAIL embed row %u does not resolve\n", probes[i]);
            p36_lamq_close(m);
            return 1;
        }
        printf("  %-7u -> bucket %-2u local %-6u (%s, %u rows)\n", probes[i], b, local,
               p36_lamq_fmt_name(m->embed.bucket[b].fmt), m->embed.bucket[b].rows);
    }

    printf("\nOK\n");
    p36_lamq_close(m);
    return 0;
}
