/* Regression test for BCQ grouped MoE prefill (bcq_moe_gate_up_grp + bcq_moe_down_grp)
 * against the decode shaders (bcq_moe_gate_up + bcq_moe_down) across BOTH fp16 scales
 * and u8 scales (cid | 0x100) for all expert codecs (pv2=1, pv25=2, nf4b=6).
 *
 * Specifically catches the read_scale_u8 bug where group g read (q0, q1) instead of
 * (q0, q0), corrupting 50% of weights and reading past the row on g = ng - 1.
 *
 * Build: cc -O2 tests/test_bcq_moe_grp.c -lvulkan -lm -o tests/test_bcq_moe_grp
 */
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)

typedef struct {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue q;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
} vk_ctx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    VkDeviceSize size;
} vk_buf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorPool dp;
    VkDescriptorSet ds;
    uint32_t n_bind;
    uint32_t pc_bytes;
} vk_kern;

static uint32_t find_mem(vk_ctx *c, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no mem type\n");
    exit(2);
}

static vk_buf mk_buf(vk_ctx *c, VkDeviceSize sz) {
    vk_buf b = {0};
    b.size = sz < 16 ? 16 : sz;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = b.size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CK(vkCreateBuffer(c->dev, &bci, 0, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->dev, b.buf, &mr);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = find_mem(c, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    CK(vkAllocateMemory(c->dev, &mai, 0, &b.mem));
    CK(vkBindBufferMemory(c->dev, b.buf, b.mem, 0));
    CK(vkMapMemory(c->dev, b.mem, 0, b.size, 0, &b.map));
    memset(b.map, 0, b.size);
    return b;
}

static void free_buf(vk_ctx *c, vk_buf *b) {
    vkUnmapMemory(c->dev, b->mem);
    vkDestroyBuffer(c->dev, b->buf, 0);
    vkFreeMemory(c->dev, b->mem, 0);
}

static vk_kern load_kern(vk_ctx *c, const char *path, uint32_t n_bind, uint32_t pc_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); exit(3); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    rewind(f);
    uint32_t *code = malloc(sz);
    if (fread(code, 1, sz, f) != sz) exit(3);
    fclose(f);

    vk_kern k = {.n_bind = n_bind, .pc_bytes = pc_bytes};
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code};
    VkShaderModule sm;
    CK(vkCreateShaderModule(c->dev, &smi, 0, &sm));
    free(code);

    VkDescriptorSetLayoutBinding b[10];
    for (uint32_t i = 0; i < n_bind; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n_bind, .pBindings = b};
    CK(vkCreateDescriptorSetLayout(c->dev, &dli, 0, &k.dsl));

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &k.dsl,
        .pushConstantRangeCount = pc_bytes ? 1 : 0, .pPushConstantRanges = &pcr};
    CK(vkCreatePipelineLayout(c->dev, &pli, 0, &k.pl));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32};
    VkPipelineShaderStageCreateInfo st = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = &rss, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main",
        .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT};
    VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = st, .layout = k.pl};
    CK(vkCreateComputePipelines(c->dev, 0, 1, &pci, 0, &k.pipe));
    vkDestroyShaderModule(c->dev, sm, 0);

    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_bind};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps};
    CK(vkCreateDescriptorPool(c->dev, &dpi, 0, &k.dp));
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = k.dp, .descriptorSetCount = 1, .pSetLayouts = &k.dsl};
    CK(vkAllocateDescriptorSets(c->dev, &dsai, &k.ds));
    return k;
}

static void bind_kern(vk_ctx *c, vk_kern *k, VkBuffer *bufs) {
    VkDescriptorBufferInfo bi[10];
    for (uint32_t i = 0; i < k->n_bind; i++) bi[i] = (VkDescriptorBufferInfo){bufs[i], 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = k->ds,
        .descriptorCount = k->n_bind, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = bi};
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, 0);
}

static void run_kern(vk_ctx *c, vk_kern *k, const void *pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CK(vkResetCommandBuffer(c->cb, 0));
    CK(vkBeginCommandBuffer(c->cb, &bi));
    vkCmdBindPipeline(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipe);
    vkCmdBindDescriptorSets(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, 0, 1, &k->ds, 0, 0);
    if (k->pc_bytes) vkCmdPushConstants(c->cb, k->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, k->pc_bytes, pc);
    vkCmdDispatch(c->cb, gx, gy, gz);
    CK(vkEndCommandBuffer(c->cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cb};
    CK(vkResetFences(c->dev, 1, &c->fence));
    CK(vkQueueSubmit(c->q, 1, &si, c->fence));
    CK(vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, ~0ull));
}

static uint32_t rng = 0x12345678u;
static uint32_t urand(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static float frand(void) { return (float)(urand() >> 8) / 8388608.0f - 1.0f; }

static uint16_t f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

/* Pack one synthetic expert matrix [N, K] into blob_u32 starting at *cursor_w.
 * Fills distinct non-constant group scales across every group and row, so any
 * mis-indexing (including read_scale_u8(g, g+1) and g = ng-1 wrap) fails loudly. */
static void pack_expert_mat(uint32_t *blob, uint32_t *cursor_w, uint32_t cid, uint32_t N, uint32_t K,
                            uint32_t *out_base_w, uint32_t *out_hi_w, uint32_t *out_sc_w) {
    uint32_t base_c = cid & 0xFFu;
    int is_u8 = (cid & 0x100u) != 0u;
    uint32_t base_w = *cursor_w;
    uint32_t lo_w = (base_c == 6u) ? (N * (K / 8u)) : (N * (K / 16u));
    uint32_t hi_len_w = (base_c == 4u) ? (2u * N * (K / 64u)) : ((base_c == 3u) ? (N * (K / 64u)) : 0u);
    uint32_t hi_w = (base_c == 3u || base_c == 4u) ? lo_w : 0u;
    uint32_t sc_w = lo_w + hi_len_w;
    uint32_t ng = K / 128u;
    uint32_t sc_len_w = is_u8 ? ((N * ng + 3u) / 4u + (N + 1u) / 2u) : ((N * ng + 1u) / 2u);

    for (uint32_t i = 0; i < lo_w + hi_len_w; i++) blob[base_w + i] = urand();
    if (is_u8) {
        uint8_t *q = (uint8_t *)&blob[base_w + sc_w];
        for (uint32_t r = 0; r < N; r++) {
            for (uint32_t g = 0; g < ng; g++) {
                /* Strongly varying adjacent scales so q0 != q1 everywhere */
                q[r * ng + g] = (uint8_t)(20u + ((r * 37u + g * 83u) % 210u));
            }
        }
        uint32_t row_off_w = sc_w + ((N * ng + 3u) / 4u);
        uint16_t *sr = (uint16_t *)&blob[base_w + row_off_w];
        for (uint32_t r = 0; r < N; r++) {
            sr[r] = f32_to_f16(0.0005f + 0.0015f * ((float)((r * 19u) % 17u) / 16.0f));
        }
    } else {
        uint16_t *sf = (uint16_t *)&blob[base_w + sc_w];
        for (uint32_t r = 0; r < N; r++)
            for (uint32_t g = 0; g < ng; g++)
                sf[r * ng + g] = f32_to_f16(0.02f + 0.08f * ((float)((r * 31u + g * 59u) % 23u) / 22.0f));
    }

    *out_base_w = base_w;
    *out_hi_w = hi_w;
    *out_sc_w = sc_w;
    *cursor_w = (base_w + sc_w + sc_len_w + 15u) & ~15u;
}

static int check_parity(const char *label, const float *got, const float *ref, size_t n, double tol) {
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];
        se += d * d;
        sr += (double)ref[i] * (double)ref[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    double rel = sqrt(se / (sr > 1e-30 ? sr : 1e-30));
    int ok = isfinite(rel) && rel < tol;
    printf("  %-44s rel_rms=%.3e  max_abs=%.3e  %s\n", label, rel, mx, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(void) {
    vk_ctx c = {0};
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    CK(vkCreateInstance(&ici, 0, &c.inst));
    uint32_t cnt = 1;
    vkEnumeratePhysicalDevices(c.inst, &cnt, &c.pd);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderFloat16 = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
    CK(vkCreateDevice(c.pd, &dci, 0, &c.dev));
    vkGetDeviceQueue(c.dev, 0, 0, &c.q);
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    CK(vkCreateCommandPool(c.dev, &cpi, 0, &c.pool));
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = c.pool, .commandBufferCount = 1};
    CK(vkAllocateCommandBuffers(c.dev, &cai, &c.cb));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CK(vkCreateFence(c.dev, &fci, 0, &c.fence));

    vk_kern k_mgu    = load_kern(&c, "vulkan/bcq_moe_gate_up.spv", 6, 16);
    vk_kern k_mdn    = load_kern(&c, "vulkan/bcq_moe_down.spv", 7, 16);
    vk_kern k_tiles  = load_kern(&c, "vulkan/bcq_moe_tiles.spv", 4, 16);
    vk_kern k_mgu_g  = load_kern(&c, "vulkan/bcq_moe_gate_up_grp.spv", 8, 16);
    vk_kern k_mdn_g  = load_kern(&c, "vulkan/bcq_moe_down_grp.spv", 9, 16);
    vk_kern k_red    = load_kern(&c, "vulkan/bcq_moe_reduce.spv", 2, 16);

    /* Qwen4 dimensions: K=2048, I=512, top_k=8, M=24 (>=16 grouped threshold), 8 experts
     * covering ALL 8 combinations: (pv2, pv25, pv3, nf4b) x (fp16 scales, u8 0x100 scales). */
    const uint32_t M = 24, K = 2048, I = 512, top_k = 8, n_exp = 256;
    const uint32_t test_cids[8] = {
        0x102u, 0x103u, 0x104u, 0x106u, /* u8 scales: pv2 (2), pv25 (3), pv3 (4), nf4b (6) */
        0x002u, 0x003u, 0x004u, 0x006u  /* fp16 scales: pv2, pv25, pv3, nf4b */
    };

    /* Global codebook CB[192] u32 */
    vk_buf b_cb = mk_buf(&c, 192 * 4);
    uint32_t *cb = (uint32_t *)b_cb.map;
    for (int i = 0; i < 16; i++) cb[i] = f32_to_f16(-1.0f + 2.0f * (float)i / 15.0f);
    for (int i = 32; i < 48; i++)
        cb[i] = (uint32_t)f32_to_f16(frand()) | ((uint32_t)f32_to_f16(frand()) << 16);
    for (int i = 64; i < 96; i++)
        cb[i] = (uint32_t)f32_to_f16(frand()) | ((uint32_t)f32_to_f16(frand()) << 16);
    for (int i = 128; i < 192; i++)
        cb[i] = (uint32_t)f32_to_f16(frand()) | ((uint32_t)f32_to_f16(frand()) << 16);

    /* Pack 8 experts (IDs 0..7) into blob + expert_table[256][8] */
    vk_buf b_blob = mk_buf(&c, 16 * 1024 * 1024);
    vk_buf b_et   = mk_buf(&c, n_exp * 8 * 4);
    uint32_t *blob = (uint32_t *)b_blob.map;
    uint32_t *et   = (uint32_t *)b_et.map;
    uint32_t cur_w = 0;
    for (uint32_t e = 0; e < 8; e++) {
        uint32_t cid = test_cids[e];
        uint32_t bw, hw, sw;
        pack_expert_mat(blob, &cur_w, cid, 2 * I, K, &bw, &hw, &sw);
        et[e * 8 + 0] = cid; et[e * 8 + 1] = bw; et[e * 8 + 2] = hw; et[e * 8 + 3] = sw;
        pack_expert_mat(blob, &cur_w, cid, K, I, &bw, &hw, &sw);
        et[e * 8 + 4] = cid; et[e * 8 + 5] = bw; et[e * 8 + 6] = hw; et[e * 8 + 7] = sw;
    }

    vk_buf b_tk  = mk_buf(&c, (VkDeviceSize)M * top_k * 4);
    vk_buf b_tw  = mk_buf(&c, (VkDeviceSize)M * top_k * 4);
    vk_buf b_x16 = mk_buf(&c, (VkDeviceSize)M * K * 2);
    vk_buf b_a16 = mk_buf(&c, (VkDeviceSize)M * top_k * I * 2);
    vk_buf b_act_dec = mk_buf(&c, (VkDeviceSize)M * top_k * I * 4);
    vk_buf b_act_grp = mk_buf(&c, (VkDeviceSize)M * top_k * I * 4);
    vk_buf b_y_dec   = mk_buf(&c, (VkDeviceSize)M * K * 4);
    vk_buf b_y_grp   = mk_buf(&c, (VkDeviceSize)M * K * 4);

    uint32_t *tk = (uint32_t *)b_tk.map;
    float *tw = (float *)b_tw.map;
    uint16_t *x16 = (uint16_t *)b_x16.map;
    uint16_t *a16 = (uint16_t *)b_a16.map;
    for (uint32_t m = 0; m < M; m++) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < top_k; s++) {
            tk[m * top_k + s] = (s + m) % 8u;
            tw[m * top_k + s] = 0.05f + 0.2f * (frand() + 1.0f);
            wsum += tw[m * top_k + s];
        }
        for (uint32_t s = 0; s < top_k; s++) tw[m * top_k + s] /= wsum;
    }
    for (size_t i = 0; i < (size_t)M * K; i++) x16[i] = f32_to_f16(0.5f * frand());
    for (size_t i = 0; i < (size_t)M * top_k * I; i++) a16[i] = f32_to_f16(0.5f * frand());

    const uint32_t n_pairs = M * top_k;
    uint32_t max_tiles = ((n_pairs + 63u) >> 6u) + n_exp;
    if (max_tiles > n_pairs) max_tiles = n_pairs;
    vk_buf b_sp   = mk_buf(&c, (VkDeviceSize)n_pairs * 4);
    vk_buf b_tm   = mk_buf(&c, (VkDeviceSize)max_tiles * 16);
    vk_buf b_thdr = mk_buf(&c, 16);
    vk_buf b_dtmp = mk_buf(&c, (VkDeviceSize)n_pairs * K * 4);

    /* 1. Reference decode shaders */
    uint32_t pc_gu[4] = {M, K, I, top_k};
    VkBuffer bmgu[6] = {b_blob.buf, b_et.buf, b_tk.buf, b_x16.buf, b_act_dec.buf, b_cb.buf};
    bind_kern(&c, &k_mgu, bmgu);
    run_kern(&c, &k_mgu, pc_gu, I / 8u, top_k, M);

    uint32_t pc_dn[4] = {M, K, I, top_k};
    VkBuffer bmdn[7] = {b_blob.buf, b_et.buf, b_tk.buf, b_tw.buf, b_a16.buf, b_y_dec.buf, b_cb.buf};
    bind_kern(&c, &k_mdn, bmdn);
    run_kern(&c, &k_mdn, pc_dn, K / 32u, M, 1);

    /* 2. Grouped prefill shaders */
    uint32_t pc_t[4] = {M, top_k, n_exp, 0};
    VkBuffer bt[4] = {b_tk.buf, b_sp.buf, b_tm.buf, b_thdr.buf};
    bind_kern(&c, &k_tiles, bt);
    run_kern(&c, &k_tiles, pc_t, 1, 1, 1);

    VkBuffer bmgug[8] = {b_blob.buf, b_et.buf, b_sp.buf, b_tm.buf, b_thdr.buf, b_x16.buf, b_act_grp.buf, b_cb.buf};
    bind_kern(&c, &k_mgu_g, bmgug);
    run_kern(&c, &k_mgu_g, pc_gu, (I + 63u) >> 6u, max_tiles, 1);

    VkBuffer bmdng[9] = {b_blob.buf, b_et.buf, b_sp.buf, b_tm.buf, b_thdr.buf, b_tw.buf, b_a16.buf, b_dtmp.buf, b_cb.buf};
    bind_kern(&c, &k_mdn_g, bmdng);
    run_kern(&c, &k_mdn_g, pc_dn, (K + 127u) >> 7u, max_tiles, 1);

    uint32_t pc_r[4] = {M, K, top_k, 0};
    VkBuffer br[2] = {b_dtmp.buf, b_y_grp.buf};
    bind_kern(&c, &k_red, br);
    run_kern(&c, &k_red, pc_r, (K + 255u) >> 8u, M, 1);

    printf("BCQ grouped MoE prefill parity (M=%u, fp16 + u8 0x100 scales, pv2/pv25/nf4b):\n", M);
    int bad = 0;
    bad |= check_parity("moe_gate_up_grp vs moe_gate_up (all 8 exp)",
                        (const float *)b_act_grp.map, (const float *)b_act_dec.map,
                        (size_t)M * top_k * I, 2e-2);
    bad |= check_parity("moe_down_grp+reduce vs moe_down (all 8 exp)",
                        (const float *)b_y_grp.map, (const float *)b_y_dec.map,
                        (size_t)M * K, 1e-2);

    free_buf(&c, &b_cb); free_buf(&c, &b_blob); free_buf(&c, &b_et);
    free_buf(&c, &b_tk); free_buf(&c, &b_tw); free_buf(&c, &b_x16); free_buf(&c, &b_a16);
    free_buf(&c, &b_act_dec); free_buf(&c, &b_act_grp); free_buf(&c, &b_y_dec); free_buf(&c, &b_y_grp);
    free_buf(&c, &b_sp); free_buf(&c, &b_tm); free_buf(&c, &b_thdr); free_buf(&c, &b_dtmp);

    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad;
}
