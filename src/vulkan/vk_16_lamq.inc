/* LookAtMyQuant codec kernels: rotations, packed GEMV, nvfp4r GEMV, LoRA.
 *
 * The kernels decode the resident container bytes; they never see a
 * dequantized matrix.  Dispatch wrappers here are deliberately shape-agnostic
 * (they take byte offsets), so the container glue in p36_lamq_gpu.c decides
 * which descriptor field becomes which offset.
 */

static p36_vk_kernel p36_vk_lamq_rht;
static p36_vk_kernel p36_vk_lamq_rht_1024;
static p36_vk_kernel p36_vk_lamq_gemv;
static p36_vk_kernel p36_vk_lamq_gemv_lut;
static p36_vk_kernel p36_vk_lamq_gemv_lm;
static p36_vk_kernel p36_vk_lamq_gemm_lm;
static p36_vk_kernel p36_vk_lamq_dequant_lm_f16;
static p36_vk_kernel p36_vk_lamq_dequant_lut_f16;
static p36_vk_kernel p36_vk_lamq_f16_gemm;
static p36_vk_kernel p36_vk_lamq_f16_gemm_splitk;
static p36_vk_kernel p36_vk_lamq_splitk_reduce;
static p36_gpu_tensor *p36_vk_lamq_w_f16;
static p36_gpu_tensor *p36_vk_lamq_splitk_buf;
static p36_vk_kernel p36_vk_lamq_gemm_lut;
static p36_vk_kernel p36_vk_lamq_nvfp4;
static p36_vk_kernel p36_vk_lamq_nvfp4_gemm;
static p36_vk_kernel p36_vk_lamq_lora;
static p36_vk_kernel p36_vk_lamq_lora_a;
static p36_vk_kernel p36_vk_lamq_lora_b;
static p36_gpu_tensor *p36_vk_lamq_lora_dx;
static p36_vk_kernel p36_vk_lamq_rowdot;
static p36_vk_kernel p36_vk_lamq_moe_sum;
static p36_vk_kernel p36_vk_lamq_router_topk;
static p36_vk_kernel p36_vk_lamq_expert_gemv;
static p36_vk_kernel p36_vk_lamq_router_topk_batch;
static p36_vk_kernel p36_vk_lamq_moe_group;
static p36_vk_kernel p36_vk_lamq_expert_gemm;
static p36_vk_kernel p36_vk_lamq_swiglu_interleaved;
static p36_vk_kernel p36_vk_lamq_moe_sum_batch;
static bool p36_vk_lamq_inited;

static void p36_vk_lamq_init_kernels_unlocked(void) {
    if (p36_vk_lamq_inited) return;
    p36_vk_lamq_rht   = P36_VK_KERNEL("vulkan/lamq_rht.spv", 4, 48, 1u << 2);
    p36_vk_lamq_rht_1024 = P36_VK_KERNEL("vulkan/lamq_rht_1024.spv", 4, 48, 1u << 2);
    p36_vk_lamq_gemv  = P36_VK_KERNEL("vulkan/lamq_gemv.spv", 9, 52, 1u << 7);
    p36_vk_lamq_gemv_lut = P36_VK_KERNEL("vulkan/lamq_gemv_lut.spv", 9, 52, 1u << 7);
    p36_vk_lamq_gemv_lm  = P36_VK_KERNEL("vulkan/lamq_gemv_lm.spv", 9, 52, 1u << 7);
    p36_vk_lamq_gemm_lm  = P36_VK_KERNEL("vulkan/lamq_gemm_lm.spv", 8, 40, 1u << 7);
    p36_vk_lamq_dequant_lm_f16 = P36_VK_KERNEL("vulkan/lamq_dequant_lm_f16.spv", 5, 36, 1u << 4);
    p36_vk_lamq_dequant_lut_f16 = P36_VK_KERNEL("vulkan/lamq_dequant_lut_f16.spv", 5, 36, 1u << 4);
    p36_vk_lamq_f16_gemm = P36_VK_KERNEL("vulkan/lamq_f16_gemm.spv", 3, 12, 1u << 2);
    p36_vk_lamq_f16_gemm_splitk = P36_VK_KERNEL("vulkan/lamq_f16_gemm_splitk.spv", 3, 16, 1u << 2);
    p36_vk_lamq_splitk_reduce = P36_VK_KERNEL("vulkan/lamq_splitk_reduce.spv", 2, 8, 1u << 1);
    p36_vk_lamq_gemm_lut = P36_VK_KERNEL("vulkan/lamq_gemm_lut.spv", 8, 40, 1u << 7);
    p36_vk_lamq_nvfp4 = P36_VK_KERNEL("vulkan/lamq_nvfp4_gemv.spv", 6, 28, 1u << 5);
    p36_vk_lamq_nvfp4_gemm = P36_VK_KERNEL("vulkan/lamq_nvfp4_gemm.spv", 6, 32, 1u << 5);
    p36_vk_lamq_lora  = P36_VK_KERNEL("vulkan/lamq_lora.spv", 3, 20, 1u << 2);
    p36_vk_lamq_lora_a = P36_VK_KERNEL("vulkan/lamq_lora_a.spv", 3, 12, 1u << 2);
    p36_vk_lamq_lora_b = P36_VK_KERNEL("vulkan/lamq_lora_b.spv", 3, 12, 1u << 2);
    p36_vk_lamq_rowdot = P36_VK_KERNEL("vulkan/lamq_rowdot.spv", 4, 24, 1u << 4);
    p36_vk_lamq_moe_sum = P36_VK_KERNEL("vulkan/lamq_moe_sum.spv", 3, 48, 1u << 1);
    p36_vk_lamq_router_topk = P36_VK_KERNEL("vulkan/lamq_router_topk.spv", 3, 16, 1u << 2);
    p36_vk_lamq_expert_gemv = P36_VK_KERNEL("vulkan/lamq_expert_gemv.spv", 7, 48, 1u << 6);
    p36_vk_lamq_router_topk_batch = P36_VK_KERNEL("vulkan/lamq_router_topk_batch.spv", 7, 20, (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6));
    p36_vk_lamq_moe_group = P36_VK_KERNEL("vulkan/lamq_moe_group.spv", 2, 8, 1u << 1);
    p36_vk_lamq_expert_gemm = P36_VK_KERNEL("vulkan/lamq_expert_gemm.spv", 7, 52, 1u << 6);
    p36_vk_lamq_swiglu_interleaved = P36_VK_KERNEL("vulkan/lamq_swiglu_interleaved.spv", 2, 8, 1u << 1);
    p36_vk_lamq_moe_sum_batch = P36_VK_KERNEL("vulkan/lamq_moe_sum_batch.spv", 5, 12, 1u << 4);
    p36_vk_lamq_inited = true;
}

static void p36_vk_lamq_cleanup_unlocked(void) {
    if (!p36_vk_lamq_inited) return;
    p36_vk_kernel_destroy(&p36_vk_lamq_rht);
    p36_vk_kernel_destroy(&p36_vk_lamq_rht_1024);
    p36_vk_kernel_destroy(&p36_vk_lamq_gemv);
    p36_vk_kernel_destroy(&p36_vk_lamq_gemv_lut);
    p36_vk_kernel_destroy(&p36_vk_lamq_gemv_lm);
    p36_vk_kernel_destroy(&p36_vk_lamq_gemm_lm);
    p36_vk_kernel_destroy(&p36_vk_lamq_dequant_lm_f16);
    p36_vk_kernel_destroy(&p36_vk_lamq_dequant_lut_f16);
    p36_vk_kernel_destroy(&p36_vk_lamq_f16_gemm);
    p36_vk_kernel_destroy(&p36_vk_lamq_f16_gemm_splitk);
    p36_vk_kernel_destroy(&p36_vk_lamq_splitk_reduce);
    if (p36_vk_lamq_w_f16) {
        p36_vk_tensor_free_unlocked(p36_vk_lamq_w_f16);
        p36_vk_lamq_w_f16 = NULL;
    }
    if (p36_vk_lamq_splitk_buf) {
        p36_vk_tensor_free_unlocked(p36_vk_lamq_splitk_buf);
        p36_vk_lamq_splitk_buf = NULL;
    }
    p36_vk_kernel_destroy(&p36_vk_lamq_gemm_lut);
    p36_vk_kernel_destroy(&p36_vk_lamq_nvfp4);
    p36_vk_kernel_destroy(&p36_vk_lamq_nvfp4_gemm);
    p36_vk_kernel_destroy(&p36_vk_lamq_lora);
    p36_vk_kernel_destroy(&p36_vk_lamq_lora_a);
    p36_vk_kernel_destroy(&p36_vk_lamq_lora_b);
    if (p36_vk_lamq_lora_dx) {
        p36_vk_tensor_free_unlocked(p36_vk_lamq_lora_dx);
        p36_vk_lamq_lora_dx = NULL;
    }
    p36_vk_kernel_destroy(&p36_vk_lamq_rowdot);
    p36_vk_kernel_destroy(&p36_vk_lamq_moe_sum);
    p36_vk_kernel_destroy(&p36_vk_lamq_router_topk);
    p36_vk_kernel_destroy(&p36_vk_lamq_expert_gemv);
    p36_vk_kernel_destroy(&p36_vk_lamq_router_topk_batch);
    p36_vk_kernel_destroy(&p36_vk_lamq_moe_group);
    p36_vk_kernel_destroy(&p36_vk_lamq_expert_gemm);
    p36_vk_kernel_destroy(&p36_vk_lamq_swiglu_interleaved);
    p36_vk_kernel_destroy(&p36_vk_lamq_moe_sum_batch);
    p36_vk_lamq_inited = false;
}

/* One rotation over rows of `n`: see lamq_rht.comp for the modes. */
int p36_gpu_lamq_rotate(const p36_gpu_tensor *x, const p36_gpu_tensor *signs,
                        uint64_t sign_off, p36_gpu_tensor *y, uint32_t n, uint32_t rows,
                        uint32_t mode) {
    if (!n || !rows || (n & (n - 1)) || n > 8192u) return 0;
    if (!p36_gpu_tensor_range_ok(x, 0, (uint64_t)n * rows * 4) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)n * rows * 4) || !signs) return 0;
    struct { uint32_t n, rows, mode, per_row_sign, sign_off[8]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.n = n;
    pc.rows = rows;
    pc.mode = mode;
    pc.per_row_sign = 0u;
    pc.sign_off[0] = (uint32_t)sign_off;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[4] = { x, signs, y, signs };
        p36_vk_kernel *kern = (n >= 1024u && mode != 2u) ? &p36_vk_lamq_rht_1024 : &p36_vk_lamq_rht;
        const char *kname = (n >= 1024u && mode != 2u) ? "lamq_rht_1024" : "lamq_rht";
        ok = p36_vk_run_unlocked(kname, kern, b, &pc, sizeof(pc), rows, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_rotate_batch(const p36_gpu_tensor *x, const p36_gpu_tensor *signs,
                              const uint32_t *sign_offs, p36_gpu_tensor *y, uint32_t n,
                              uint32_t rows, uint32_t mode) {
    if (!n || !rows || rows > 8u || (n & (n - 1)) || n > 8192u || !sign_offs) return 0;
    if (!p36_gpu_tensor_range_ok(x, 0, (uint64_t)n * rows * 4) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)n * rows * 4) || !signs) return 0;
    struct { uint32_t n, rows, mode, per_row_sign, sign_off[8]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.n = n;
    pc.rows = rows;
    pc.mode = mode;
    pc.per_row_sign = 1u;
    for (uint32_t r = 0; r < rows; r++) pc.sign_off[r] = sign_offs[r];
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[4] = { x, signs, y, signs };
        p36_vk_kernel *kern = (n >= 1024u && mode != 2u) ? &p36_vk_lamq_rht_1024 : &p36_vk_lamq_rht;
        const char *kname = (n >= 1024u && mode != 2u) ? "lamq_rht_1024" : "lamq_rht";
        ok = p36_vk_run_unlocked(kname, kern, b, &pc, sizeof(pc), rows, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_rotate_broadcast(const p36_gpu_tensor *x, const p36_gpu_tensor *signs,
                                  const uint32_t *sign_offs, p36_gpu_tensor *y, uint32_t n,
                                  uint32_t rows, uint32_t mode) {
    if (!n || !rows || rows > 8u || (n & (n - 1)) || n > 8192u || !sign_offs) return 0;
    if (!p36_gpu_tensor_range_ok(x, 0, (uint64_t)n * 4) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)n * rows * 4) || !signs) return 0;
    struct { uint32_t n, rows, mode, per_row_sign, sign_off[8]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.n = n;
    pc.rows = rows;
    pc.mode = mode;
    pc.per_row_sign = 3u;
    for (uint32_t r = 0; r < rows; r++) pc.sign_off[r] = sign_offs[r];
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[4] = { x, signs, y, signs };
        p36_vk_kernel *kern = (n >= 1024u && mode != 2u) ? &p36_vk_lamq_rht_1024 : &p36_vk_lamq_rht;
        const char *kname = (n >= 1024u && mode != 2u) ? "lamq_rht_1024" : "lamq_rht";
        ok = p36_vk_run_unlocked(kname, kern, b, &pc, sizeof(pc), rows, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_rotate_indirect(const p36_gpu_tensor *x, const p36_gpu_tensor *signs,
                                 const p36_gpu_tensor *sign_offs_buf, uint32_t sign_offs_u32,
                                 p36_gpu_tensor *y, uint32_t n, uint32_t rows, uint32_t mode) {
    if (!n || !rows || (n & (n - 1)) || n > 8192u || !sign_offs_buf) return 0;
    if (!p36_gpu_tensor_range_ok(x, 0, (uint64_t)n * rows * 4) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)n * rows * 4) || !signs) return 0;
    struct { uint32_t n, rows, mode, per_row_sign, sign_off[8]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.n = n;
    pc.rows = rows;
    pc.mode = mode;
    pc.per_row_sign = 2u;
    pc.sign_off[0] = sign_offs_u32;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[4] = { x, signs, y, sign_offs_buf };
        p36_vk_kernel *kern = (n >= 1024u && mode != 2u) ? &p36_vk_lamq_rht_1024 : &p36_vk_lamq_rht;
        const char *kname = (n >= 1024u && mode != 2u) ? "lamq_rht_1024" : "lamq_rht";
        ok = p36_vk_run_unlocked(kname, kern, b, &pc, sizeof(pc), rows, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_router_topk(const p36_gpu_tensor *hd, const p36_gpu_tensor *aux,
                             p36_gpu_tensor *route, uint32_t n_experts, uint32_t topk,
                             uint32_t norm_topk_prob, uint32_t aux_experts_byte_off) {
    if (!hd || !aux || !route || !n_experts || n_experts > 256u || !topk || topk > 8u) return 0;
    struct { uint32_t n_experts, topk, norm_topk_prob, aux_experts_u32; } pc = {
        n_experts, topk, norm_topk_prob, aux_experts_byte_off / 4u,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { hd, aux, route };
        ok = p36_vk_run_unlocked("lamq_router_topk", &p36_vk_lamq_router_topk, b, &pc, sizeof(pc),
                                 1, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_expert_gemv(const p36_gpu_tensor *x, const p36_gpu_tensor *packed,
                             const p36_gpu_tensor *cold, const p36_gpu_tensor *aux,
                             const p36_gpu_tensor *luts, const p36_gpu_tensor *route,
                             p36_gpu_tensor *y, uint32_t m, uint32_t n, uint32_t topk,
                             uint32_t side, uint32_t aux_experts_byte_off,
                             const uint32_t *lut_offs_elem) {
    if (!x || !packed || !cold || !aux || !luts || !route || !y || !m || !n || !topk || topk > 8u)
        return 0;
    struct { uint32_t m, n, side, aux_experts_u32, lut_offs[8]; } pc;
    pc.m = m;
    pc.n = n;
    pc.side = side;
    pc.aux_experts_u32 = aux_experts_byte_off / 4u;
    for (uint32_t i = 0; i < 8u; i++) pc.lut_offs[i] = lut_offs_elem[i];
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[7] = { x, packed, cold, aux, luts, route, y };
        ok = p36_vk_run_unlocked("lamq_expert_gemv", &p36_vk_lamq_expert_gemv, b, &pc, sizeof(pc),
                                 (m + 31u) / 32u, topk, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_gemv(const p36_gpu_lamq_gemv_req *w) {
    if (!w || !w->m || !w->n) return 0;
    /* No alignment requirement on the caller: the shader addresses rows by
     * absolute bit position, because the LM-head pack stores rows as U8 arrays
     * that can start mid-word. */
    if (!p36_gpu_tensor_range_ok(w->x, 0, (uint64_t)w->n * 4) ||
        !p36_gpu_tensor_range_ok(w->y, 0, (uint64_t)w->m * 4)) return 0;
    if (w->scatter && (!w->row_map ||
        !p36_gpu_tensor_range_ok(w->row_map, w->row_map_off, (uint64_t)w->m * 4))) return 0;
    struct {
        uint32_t m, n, k, trellis, buffer_id, codes_off, scales_off, lut_off,
                 row_scale_off, has_row_scale, decode_only, row_map_off, scatter;
    } pc = {
        w->m, w->n, w->k, w->trellis, w->buffer_id, (uint32_t)w->codes_off,
        (uint32_t)w->scale_off, (uint32_t)(w->lut_off / 4), (uint32_t)(w->row_scale_off / 4),
        w->has_row_scale, w->decode_row, (uint32_t)(w->row_map_off / 4), w->scatter,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[9] = { w->x, w->packed, w->cold, w->packed, w->cold,
                                       w->luts, w->row_scale, w->y,
                                       w->row_map ? w->row_map : w->packed };
        if (w->trellis && !w->decode_row && w->m >= 1024u && w->n >= 512u && (w->n & 511u) == 0u) {
            ok = p36_vk_run_unlocked("lamq_gemv_lut", &p36_vk_lamq_gemv_lut, b, &pc, sizeof(pc),
                                     (w->m + 31u) / 32u, 1, 1);
        } else if (!w->trellis && !w->decode_row) {
            ok = p36_vk_run_unlocked("lamq_gemv_lm", &p36_vk_lamq_gemv_lm, b, &pc, sizeof(pc),
                                     (w->m + 3u) / 4u, 1, 1);
        } else {
            ok = p36_vk_run_unlocked("lamq_gemv", &p36_vk_lamq_gemv, b, &pc, sizeof(pc),
                                     (w->m + 3u) / 4u, 1, 1);
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_gemm(const p36_gpu_lamq_gemv_req *w, uint32_t n_tok) {
    if (!w || !w->m || !w->n || !n_tok) return 0;
    if (n_tok == 1u) return p36_gpu_lamq_gemv(w);
    if (w->decode_row || w->scatter) return 0;
    if (!p36_gpu_tensor_range_ok(w->x, 0, (uint64_t)n_tok * w->n * 4u) ||
        !p36_gpu_tensor_range_ok(w->y, 0, (uint64_t)n_tok * w->m * 4u)) return 0;
    struct {
        uint32_t m, n, k, n_tok, buffer_id, codes_off, scales_off, lut_off,
                 row_scale_off, has_row_scale;
    } pc = {
        w->m, w->n, w->k, n_tok, w->buffer_id, (uint32_t)w->codes_off,
        (uint32_t)w->scale_off, (uint32_t)(w->lut_off / 4), (uint32_t)(w->row_scale_off / 4),
        w->has_row_scale,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[8] = { w->x, w->packed, w->cold, w->packed, w->cold,
                                       w->luts, w->row_scale, w->y };
        const bool use_f16_twopass = (n_tok >= 128u || (w->m >= 1024u && n_tok >= 64u)) &&
                                     (w->n & 255u) == 0u;
        if (use_f16_twopass) {
            const uint64_t wbytes = (uint64_t)w->m * (uint64_t)w->n * 2u;
            if (!p36_vk_lamq_w_f16 || p36_vk_lamq_w_f16->bytes < wbytes) {
                if (p36_vk_lamq_w_f16) p36_vk_tensor_release_unlocked(p36_vk_lamq_w_f16);
                uint64_t cap = wbytes < (36u << 20) ? (36u << 20) : wbytes;
                p36_vk_lamq_w_f16 = p36_vk_tensor_alloc_scratch_unlocked(cap);
            }
            if (!p36_vk_lamq_w_f16) {
                ok = 0;
            } else {
                struct {
                    uint32_t m, n, k, buffer_id, codes_off, scales_off, lut_off,
                             row_scale_off, has_row_scale;
                } dpc = {
                    w->m, w->n, w->k, w->buffer_id, (uint32_t)w->codes_off,
                    (uint32_t)w->scale_off, (uint32_t)(w->lut_off / 4),
                    (uint32_t)(w->row_scale_off / 4), w->has_row_scale,
                };
                const p36_gpu_tensor *db[5] = { w->packed, w->cold, w->luts,
                                                w->row_scale, p36_vk_lamq_w_f16 };
                if (w->trellis) {
                    ok = p36_vk_run_unlocked("lamq_dequant_lut_f16", &p36_vk_lamq_dequant_lut_f16,
                                             db, &dpc, sizeof(dpc), (w->m + 31u) / 32u, 1, 1);
                } else {
                    ok = p36_vk_run_unlocked("lamq_dequant_lm_f16", &p36_vk_lamq_dequant_lm_f16,
                                             db, &dpc, sizeof(dpc), (w->m + 3u) / 4u, 1, 1);
                }
                if (ok) {
                    const uint32_t gx = (w->m + 31u) / 32u;
                    const uint32_t gy = (n_tok + 63u) / 64u;
                    uint32_t k_splits = 1u;
                    const char *sk_env = getenv("P36_LAMQ_SPLITK");
                    int sk_mode = sk_env ? atoi(sk_env) : -1;
                    if (sk_mode != 0 && (w->m & 3u) == 0u && w->n >= 2048u && gx * gy <= 64u) {
                        if (sk_mode > 1) {
                            k_splits = (uint32_t)sk_mode;
                        } else {
                            /* Target >= 192 WGs (8 WGs/CU on 24 CUs) for small-m long-K shapes. */
                            k_splits = (gx * gy <= 32u) ? 6u : 3u;
                        }
                        uint32_t max_splits = (w->n / 32u) / 8u; /* >= 8 BK-blocks/slice */
                        if (k_splits > max_splits) k_splits = max_splits;
                    }
                    if (k_splits > 1u) {
                        const uint64_t pbytes = (uint64_t)k_splits * n_tok * w->m * 4u;
                        if (!p36_vk_lamq_splitk_buf || p36_vk_lamq_splitk_buf->bytes < pbytes) {
                            if (p36_vk_lamq_splitk_buf)
                                p36_vk_tensor_release_unlocked(p36_vk_lamq_splitk_buf);
                            uint64_t cap = pbytes < (4u << 20) ? (4u << 20) : pbytes;
                            p36_vk_lamq_splitk_buf = p36_vk_tensor_alloc_scratch_unlocked(cap);
                        }
                        if (!p36_vk_lamq_splitk_buf) {
                            ok = 0;
                        } else {
                            struct { uint32_t in_dim, out_dim, n_tok, k_splits; } gpc = {
                                w->n, w->m, n_tok, k_splits
                            };
                            const p36_gpu_tensor *gb[3] = {
                                p36_vk_lamq_w_f16, w->x, p36_vk_lamq_splitk_buf
                            };
                            ok = p36_vk_run_unlocked("lamq_f16_gemm_splitk",
                                                     &p36_vk_lamq_f16_gemm_splitk,
                                                     gb, &gpc, sizeof(gpc), gx, gy, k_splits);
                            if (ok) {
                                uint32_t total4 = (n_tok * w->m) >> 2u;
                                struct { uint32_t total4, k_splits; } rpc = { total4, k_splits };
                                const p36_gpu_tensor *rb[2] = { p36_vk_lamq_splitk_buf, w->y };
                                ok = p36_vk_run_unlocked("lamq_splitk_reduce",
                                                         &p36_vk_lamq_splitk_reduce,
                                                         rb, &rpc, sizeof(rpc),
                                                         (total4 + 255u) / 256u, 1, 1);
                            }
                        }
                    } else {
                        struct { uint32_t in_dim, out_dim, n_tok; } gpc = { w->n, w->m, n_tok };
                        const p36_gpu_tensor *gb[3] = { p36_vk_lamq_w_f16, w->x, w->y };
                        ok = p36_vk_run_unlocked("lamq_f16_gemm", &p36_vk_lamq_f16_gemm,
                                                 gb, &gpc, sizeof(gpc), gx, gy, 1);
                    }
                }
            }
        } else if (w->trellis) {
            ok = p36_vk_run_unlocked("lamq_gemm_lut", &p36_vk_lamq_gemm_lut, b, &pc, sizeof(pc),
                                     (w->m + 15u) / 16u, (n_tok + 15u) / 16u, 1);
        } else {
            ok = p36_vk_run_unlocked("lamq_gemm_lm", &p36_vk_lamq_gemm_lm, b, &pc, sizeof(pc),
                                     (w->m + 7u) / 8u, (n_tok + 15u) / 16u, 1);
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_rowdot(const p36_gpu_lamq_rowdot_req *w) {
    if (!w || !w->m || !w->n) return 0;
    if (!p36_gpu_tensor_range_ok(w->x, 0, (uint64_t)w->n * 4) ||
        !p36_gpu_tensor_range_ok(w->y, 0, (uint64_t)w->m * 4) ||
        !p36_gpu_tensor_range_ok(w->rows, w->rows_off, (uint64_t)w->m * w->n * 2u)) return 0;
    if (w->scatter && (!w->row_map ||
        !p36_gpu_tensor_range_ok(w->row_map, w->map_off, (uint64_t)w->m * 4))) return 0;
    struct {
        uint32_t m, n, rows_off, wide, row_map_off, scatter;
    } pc = {
        w->m, w->n, (uint32_t)w->rows_off, w->wide, (uint32_t)(w->map_off / 4), w->scatter,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[4] = { w->x, w->rows, w->row_map ? w->row_map : w->rows, w->y };
        ok = p36_vk_run_unlocked("lamq_rowdot", &p36_vk_lamq_rowdot, b, &pc, sizeof(pc),
                                 w->m, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_nvfp4_gemv(const p36_gpu_lamq_nvfp4_req *w) {
    if (!w || !w->m || !w->n || (w->n & 15u)) return 0;
    if (w->codes_off & 3u || w->block_scales_off & 3u) return 0;
    if (!p36_gpu_tensor_range_ok(w->x, 0, (uint64_t)w->n * 4) ||
        !p36_gpu_tensor_range_ok(w->y, 0, (uint64_t)w->m * 4)) return 0;
    struct {
        uint32_t m, n, codes_off, block_scales_off, row_scale_off, has_row_scale;
        float outer;
    } pc = {
        w->m, w->n, (uint32_t)w->codes_off, (uint32_t)w->block_scales_off,
        (uint32_t)(w->row_scale_off / 4), w->has_row_scale, w->outer,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[6] = { w->x, w->packed, w->packed, w->tables,
                                       w->row_scale, w->y };
        ok = p36_vk_run_unlocked("lamq_nvfp4_gemv", &p36_vk_lamq_nvfp4, b, &pc, sizeof(pc),
                                 w->m, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_nvfp4_gemm(const p36_gpu_lamq_nvfp4_req *w, uint32_t n_tok) {
    if (!w || !w->m || !w->n || !n_tok || (w->n & 15u)) return 0;
    if (n_tok == 1u) return p36_gpu_lamq_nvfp4_gemv(w);
    if (w->codes_off & 3u || w->block_scales_off & 3u) return 0;
    if (!p36_gpu_tensor_range_ok(w->x, 0, (uint64_t)n_tok * w->n * 4u) ||
        !p36_gpu_tensor_range_ok(w->y, 0, (uint64_t)n_tok * w->m * 4u)) return 0;
    struct {
        uint32_t m, n, n_tok, codes_off, block_scales_off, row_scale_off, has_row_scale;
        float outer;
    } pc = {
        w->m, w->n, n_tok, (uint32_t)w->codes_off, (uint32_t)w->block_scales_off,
        (uint32_t)(w->row_scale_off / 4), w->has_row_scale, w->outer,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[6] = { w->x, w->packed, w->packed, w->tables,
                                       w->row_scale, w->y };
        ok = p36_vk_run_unlocked("lamq_nvfp4_gemm", &p36_vk_lamq_nvfp4_gemm, b, &pc, sizeof(pc),
                                 (w->m + 7u) / 8u, (n_tok + 15u) / 16u, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_lora_batch(const p36_gpu_tensor *x, const p36_gpu_tensor *aux, p36_gpu_tensor *y,
                            uint32_t m, uint32_t n, uint32_t rank,
                            uint64_t a_off, uint64_t b_off, uint32_t n_tok) {
    if (!m || !n || !rank || rank > 32u || !n_tok) return 0;
    if (!p36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * n * 4u) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)n_tok * m * 4u) ||
        !p36_gpu_tensor_range_ok(aux, b_off, (uint64_t)m * rank * 4u) ||
        !p36_gpu_tensor_range_ok(aux, a_off, (uint64_t)rank * n * 4u)) return 0;
    struct { uint32_t n, rank, a_off; } pca = { n, rank, (uint32_t)(a_off / 4) };
    struct { uint32_t m, rank, b_off; } pcb = { m, rank, (uint32_t)(b_off / 4) };
    const uint64_t need = (uint64_t)n_tok * 32u * 4u;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok && (!p36_vk_lamq_lora_dx || p36_vk_lamq_lora_dx->bytes < need)) {
        if (p36_vk_lamq_lora_dx) p36_vk_tensor_free_unlocked(p36_vk_lamq_lora_dx);
        const uint64_t cap = need > 64u * 32u * 4u ? need : 64u * 32u * 4u;
        p36_vk_lamq_lora_dx = p36_vk_tensor_alloc_scratch_unlocked(cap);
        if (!p36_vk_lamq_lora_dx) ok = 0;
    }
    if (ok) {
        const p36_gpu_tensor *ba[3] = { x, aux, p36_vk_lamq_lora_dx };
        ok = p36_vk_run_unlocked("lamq_lora_a", &p36_vk_lamq_lora_a, ba, &pca, sizeof(pca),
                                 rank, n_tok, 1);
    }
    if (ok) {
        const p36_gpu_tensor *bb[3] = { p36_vk_lamq_lora_dx, aux, y };
        ok = p36_vk_run_unlocked("lamq_lora_b", &p36_vk_lamq_lora_b, bb, &pcb, sizeof(pcb),
                                 (m + 255u) / 256u, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_lora(const p36_gpu_tensor *x, const p36_gpu_tensor *aux, p36_gpu_tensor *y,
                      uint32_t m, uint32_t n, uint32_t rank,
                      uint64_t a_off, uint64_t b_off) {
    return p36_gpu_lamq_lora_batch(x, aux, y, m, n, rank, a_off, b_off, 1u);
}

int p36_gpu_lamq_moe_sum(const p36_gpu_tensor *dn_all, p36_gpu_tensor *y,
                         uint32_t hidden, uint32_t topk, const float *weights) {
    if (!dn_all || !y || !weights || !hidden || !topk || topk > 8u) return 0;
    if (!p36_gpu_tensor_range_ok(dn_all, 0, (uint64_t)(topk + 1u) * hidden * 4u) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)hidden * 4u)) return 0;
    struct { uint32_t hidden, topk, use_route; float w[9]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.hidden = hidden;
    pc.topk = topk;
    pc.use_route = 0u;
    for (uint32_t k = 0; k <= topk; k++) pc.w[k] = weights[k];
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { dn_all, y, dn_all };
        ok = p36_vk_run_unlocked("lamq_moe_sum", &p36_vk_lamq_moe_sum, b, &pc, sizeof(pc),
                                 (hidden + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_moe_sum_route(const p36_gpu_tensor *dn_all, const p36_gpu_tensor *route,
                               p36_gpu_tensor *y, uint32_t hidden, uint32_t topk) {
    if (!dn_all || !route || !y || !hidden || !topk || topk > 8u) return 0;
    if (!p36_gpu_tensor_range_ok(dn_all, 0, (uint64_t)(topk + 1u) * hidden * 4u) ||
        !p36_gpu_tensor_range_ok(y, 0, (uint64_t)hidden * 4u)) return 0;
    struct { uint32_t hidden, topk, use_route; float w[9]; } pc;
    memset(&pc, 0, sizeof(pc));
    pc.hidden = hidden;
    pc.topk = topk;
    pc.use_route = 1u;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { dn_all, y, route };
        ok = p36_vk_run_unlocked("lamq_moe_sum", &p36_vk_lamq_moe_sum, b, &pc, sizeof(pc),
                                 (hidden + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_router_topk_batch(const p36_gpu_tensor *rtr_logits, const p36_gpu_tensor *sgate_in,
                                   const p36_gpu_tensor *aux, p36_gpu_tensor *tok_eid,
                                   p36_gpu_tensor *tok_w, p36_gpu_tensor *tok_sgate,
                                   p36_gpu_tensor *sign_offs, uint32_t n_tok, uint32_t n_experts,
                                   uint32_t topk, uint32_t norm_topk_prob,
                                   uint32_t aux_experts_byte_off) {
    if (!rtr_logits || !sgate_in || !aux || !tok_eid || !tok_w || !tok_sgate || !sign_offs ||
        !n_tok || !n_experts || n_experts > 256u || !topk || topk > 8u) return 0;
    struct { uint32_t n_tok, n_experts, topk, norm_topk_prob, aux_experts_u32; } pc = {
        n_tok, n_experts, topk, norm_topk_prob, aux_experts_byte_off / 4u,
    };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[7] = {
            rtr_logits, sgate_in, aux, tok_eid, tok_w, tok_sgate, sign_offs
        };
        ok = p36_vk_run_unlocked("lamq_router_topk_batch", &p36_vk_lamq_router_topk_batch,
                                 b, &pc, sizeof(pc), n_tok, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_moe_group(const p36_gpu_tensor *tok_eid, p36_gpu_tensor *tiles,
                           uint32_t total_slots, uint32_t n_experts) {
    if (!tok_eid || !tiles || !total_slots || !n_experts || n_experts > 256u) return 0;
    struct { uint32_t total_slots, n_experts; } pc = { total_slots, n_experts };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[2] = { tok_eid, tiles };
        ok = p36_vk_run_unlocked("lamq_moe_group", &p36_vk_lamq_moe_group,
                                 b, &pc, sizeof(pc), 1, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_expert_gemm(const p36_gpu_tensor *x, const p36_gpu_tensor *packed,
                             const p36_gpu_tensor *cold, const p36_gpu_tensor *aux,
                             const p36_gpu_tensor *luts, const p36_gpu_tensor *tiles,
                             p36_gpu_tensor *y, uint32_t m, uint32_t n, uint32_t topk,
                             uint32_t side, uint32_t max_tiles, uint32_t aux_experts_byte_off,
                             const uint32_t *lut_offs_elem) {
    if (!x || !packed || !cold || !aux || !luts || !tiles || !y || !lut_offs_elem ||
        !m || !n || !topk || !max_tiles || side > 1u) return 0;
    struct {
        uint32_t m, n, side, topk, aux_experts_u32;
        uint32_t lut_offs[8];
    } pc;
    pc.m = m;
    pc.n = n;
    pc.side = side;
    pc.topk = topk;
    pc.aux_experts_u32 = aux_experts_byte_off / 4u;
    for (uint32_t f = 0; f < 8u; f++) pc.lut_offs[f] = lut_offs_elem[f];
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[7] = { x, packed, cold, aux, luts, tiles, y };
        ok = p36_vk_run_unlocked("lamq_expert_gemm", &p36_vk_lamq_expert_gemm,
                                 b, &pc, sizeof(pc), (m + 31u) / 32u, max_tiles, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_swiglu_interleaved(const p36_gpu_tensor *gu_out, p36_gpu_tensor *mid,
                                    uint32_t n_rows, uint32_t dim) {
    if (!gu_out || !mid || !n_rows || !dim) return 0;
    struct { uint32_t n_rows, dim; } pc = { n_rows, dim };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[2] = { gu_out, mid };
        ok = p36_vk_run_unlocked("lamq_swiglu_interleaved", &p36_vk_lamq_swiglu_interleaved,
                                 b, &pc, sizeof(pc), (n_rows * dim + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_lamq_moe_sum_batch(const p36_gpu_tensor *dn_out, const p36_gpu_tensor *sh_out,
                               const p36_gpu_tensor *tok_w, const p36_gpu_tensor *tok_sgate,
                               p36_gpu_tensor *y, uint32_t hidden, uint32_t topk, uint32_t n_tok) {
    if (!dn_out || !sh_out || !tok_w || !tok_sgate || !y || !hidden || !topk || !n_tok) return 0;
    struct { uint32_t hidden, topk, n_tok; } pc = { hidden, topk, n_tok };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk.ready;
    if (ok) p36_vk_lamq_init_kernels_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[5] = { dn_out, sh_out, tok_w, tok_sgate, y };
        ok = p36_vk_run_unlocked("lamq_moe_sum_batch", &p36_vk_lamq_moe_sum_batch,
                                 b, &pc, sizeof(pc), (hidden + 255u) / 256u, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}
