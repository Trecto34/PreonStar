/* p36_autoplan.h - --auto hardware-aware planner for p36-server.
 *
 * Extends "--ctx auto" (src/p36_memguard.h) into a full planner: probe the
 * host memory and (on the Vulkan backend) the GPU's UMA/VRAM size and shader
 * features, then choose the KV cache type, --prefill-chunk, --mtp-draft and
 * --ctx from the probed hardware plus the memguard plan.
 *
 * Precedence: explicit CLI flag > env var > TOML > --auto choice > built-in
 * default.  --auto never overrides a value the user set explicitly; it only
 * fills in what would otherwise fall through to a built-in default.
 *
 * Like p36_memguard.h this header is header-only and its decision core
 * (p36_auto_choose / p36_auto_print_readout) has zero GPU or engine-link
 * dependencies so tests/test_autoplan.c shares one copy.  The Vulkan probe
 * (p36_auto_probe) is compiled only when P36_NO_GPU is not defined; it
 * creates an instance and enumerates physical devices (same as p36-doctor)
 * but never creates a device, queue, or allocation.
 *
 * Decision rules (all visible in the --auto readout):
 *   KV cache K/V   explicit wins. Otherwise the built-in default stays,
 *                  except on Vulkan with a Qwen4-family model, working f16
 *                  shaders, no SSD streaming / --quality / strict-parity env,
 *                  and memory that binds below the model's trained context
 *                  (plan max_safe_ctx < model max_ctx_train): then pick the
 *                  mildest SealKV pair sealkv4/sealkv2 (K4V2) to fit more
 *                  context. SealKV needs both K and V, so the pair is only
 *                  auto-chosen when neither side was set explicitly.
 *   prefill-chunk  explicit wins; P36_VK_PREFILL_CHUNK / P36_CPU_PREFILL_CHUNK
 *                  win over --auto. Otherwise the engine's own variant-aware
 *                  default (which already clamps on gfx1013) stays, except
 *                  when the candidate plan verdicts TIGHT / LIKELY OOM on
 *                  Vulkan: then 512 halves the prefill scratch.
 *   mtp-draft      explicit wins. With no MTP shard (and no --mtp) the
 *                  default 1 stays. Otherwise the candidate plan is built
 *                  with the candidate draft depth and --auto adopts it only
 *                  when that plan still verdicts OK.
 *   ctx            an explicit --ctx N is honored (with the usual warning);
 *                  anything else resolves to the max safe ctx from the final
 *                  memguard plan, exactly like --ctx auto.
 */
#ifndef P36_AUTOPLAN_H
#define P36_AUTOPLAN_H

#include "p36_memguard.h"

#ifndef P36_NO_GPU
#include <vulkan/vulkan.h>
#endif

#define P36_AUTO_MTP_DRAFT_CANDIDATE 3
#define P36_AUTO_PREFILL_CHUNK_TIGHT 512u

typedef struct {
    bool gpu_probe_ok;          /* Vulkan enumeration succeeded */
    bool is_cpu;                /* CPU backend selected (no GPU probe) */
    bool uma;                   /* integrated / unified-memory device */
    bool bc250;                 /* AMD gfx1013 (BC-250) */
    uint64_t vram_bytes;        /* GPU-visible heap bytes, 0 = unknown */
    bool has_f16;               /* storageBuffer16BitAccess + shaderFloat16 */
    bool has_s8;                /* storageBuffer8BitAccess */
    bool has_int_dot;           /* shaderIntegerDotProduct */
    uint32_t subgroup_size;     /* 0 = unknown */
    char device_name[256];      /* VK_MAX_PHYSICAL_DEVICE_NAME_SIZE */
    char probe_err[128];        /* set when gpu_probe_ok is false and a GPU was wanted */
    uint64_t mem_total_bytes;
    uint64_t mem_available_bytes;
    bool has_mem_total;
    bool has_mem_available;
} p36_auto_hw_info;

typedef enum {
    P36_AUTO_SRC_DEFAULT = 0,   /* built-in default kept */
    P36_AUTO_SRC_AUTO,          /* chosen by --auto */
    P36_AUTO_SRC_EXPLICIT       /* set by CLI / env / TOML; --auto kept hands off */
} p36_auto_src;

static inline const char *p36_auto_src_name(p36_auto_src s) {
    switch (s) {
    case P36_AUTO_SRC_AUTO: return "auto";
    case P36_AUTO_SRC_EXPLICIT: return "explicit";
    default: return "default";
    }
}

typedef struct {
    const p36_auto_hw_info *hw;
    /* Model facts, from the candidate memguard plan's model inspection. */
    const char *model_arch_name;    /* e.g. "qwen4exp"; "" when unknown */
    bool model_has_mtp_shard;
    bool mtp_path_set;              /* --mtp FILE was passed */
    uint32_t model_max_ctx_train;
    /* Candidate plan facts (built with the current KV types / prefill chunk
     * and, when --mtp-draft is not explicit, the candidate draft depth). */
    bool plan_has_mem;
    p36_mem_verdict plan_verdict;
    uint64_t plan_mem_available_bytes;
    uint64_t plan_headroom_bytes;
    uint64_t plan_total_estimated_bytes;
    uint32_t plan_max_safe_ctx;
    /* Current config and who set it. */
    bool is_cpu;
    bool ssd_streaming;
    bool quality;
    bool ctx_explicit;              /* any --ctx (N or auto) from CLI/TOML */
    bool ctx_auto;                  /* --ctx auto specifically */
    int ctx_size;
    bool kv_k_explicit;
    bool kv_v_explicit;
    p36_mem_kv_type cur_kv_k;
    p36_mem_kv_type cur_kv_v;
    bool prefill_explicit;
    uint32_t cur_prefill_chunk;     /* 0 = engine auto-resolves */
    bool prefill_env_set;           /* P36_VK_PREFILL_CHUNK / P36_CPU_PREFILL_CHUNK */
    bool mtp_draft_explicit;
    int cur_mtp_draft;
    int mtp_candidate;              /* draft depth --auto may adopt */
    bool strict_parity_env;         /* P36_VK_STRICT_PARITY changes the KV default */
} p36_auto_input;

typedef struct {
    p36_mem_kv_type kv_k, kv_v;
    p36_auto_src src_kv_k, src_kv_v;
    const char *reason_kv;          /* shared by the K and V lines */
    uint32_t prefill_chunk;         /* 0 = leave the engine's own auto resolution */
    p36_auto_src src_prefill;
    const char *reason_prefill;
    int mtp_draft;
    p36_auto_src src_mtp;
    const char *reason_mtp;
    bool ctx_resolve;               /* true = take ctx from the final memguard plan */
    p36_auto_src src_ctx;
    const char *reason_ctx;
} p36_auto_choices;

static inline bool p36_auto_arch_is_qwen4(const char *arch_name) {
    if (!arch_name || !arch_name[0]) return false;
    return strcmp(arch_name, "qwen4exp") == 0 || strcmp(arch_name, "qwen4_moe") == 0;
}

static inline void p36_auto_choose(const p36_auto_input *in, p36_auto_choices *out) {
    memset(out, 0, sizeof(*out));
    if (!in || !in->hw) return;
    const p36_auto_hw_info *hw = in->hw;

    /* ---- KV cache type (K and V decided as a pair: SealKV needs both) ---- */
    out->kv_k = in->cur_kv_k;
    out->kv_v = in->cur_kv_v;
    out->src_kv_k = in->kv_k_explicit ? P36_AUTO_SRC_EXPLICIT : P36_AUTO_SRC_DEFAULT;
    out->src_kv_v = in->kv_v_explicit ? P36_AUTO_SRC_EXPLICIT : P36_AUTO_SRC_DEFAULT;
    out->reason_kv = in->kv_k_explicit || in->kv_v_explicit
        ? "explicit cache type honored"
        : "built-in default kept";
    if (!in->kv_k_explicit && !in->kv_v_explicit && !in->is_cpu && hw->gpu_probe_ok &&
        hw->has_f16 && !in->ssd_streaming && !in->quality && !in->strict_parity_env &&
        p36_auto_arch_is_qwen4(in->model_arch_name) && in->plan_has_mem &&
        in->model_max_ctx_train > P36_MEM_CTX_AUTO_MIN &&
        in->plan_max_safe_ctx < in->model_max_ctx_train) {
        out->kv_k = P36_MEM_KV_SEALKV4;
        out->kv_v = P36_MEM_KV_SEALKV2;
        out->src_kv_k = P36_AUTO_SRC_AUTO;
        out->src_kv_v = P36_AUTO_SRC_AUTO;
        out->reason_kv = "default q8_0/q4_0 caps ctx below the model's trained context; SealKV K4V2 fits more";
    }

    /* ---- prefill chunk ---- */
    out->prefill_chunk = in->cur_prefill_chunk;
    if (in->prefill_explicit) {
        out->src_prefill = P36_AUTO_SRC_EXPLICIT;
        out->reason_prefill = "explicit --prefill-chunk honored";
    } else if (in->prefill_env_set) {
        out->src_prefill = P36_AUTO_SRC_EXPLICIT;
        out->reason_prefill = "P36_VK_PREFILL_CHUNK / P36_CPU_PREFILL_CHUNK env honored";
    } else if (!in->is_cpu && hw->gpu_probe_ok && in->plan_has_mem &&
               (in->plan_verdict == P36_MEM_VERDICT_TIGHT ||
                in->plan_verdict == P36_MEM_VERDICT_LIKELY_OOM)) {
        out->prefill_chunk = P36_AUTO_PREFILL_CHUNK_TIGHT;
        out->src_prefill = P36_AUTO_SRC_AUTO;
        out->reason_prefill = "plan is TIGHT/OOM at the engine default chunk; 512 halves prefill scratch";
    } else {
        out->src_prefill = P36_AUTO_SRC_DEFAULT;
        out->reason_prefill = "engine variant default kept (gfx1013 watchdog clamp still applies)";
    }

    /* ---- MTP draft depth ---- */
    out->mtp_draft = in->cur_mtp_draft;
    if (in->mtp_draft_explicit) {
        out->src_mtp = P36_AUTO_SRC_EXPLICIT;
        out->reason_mtp = "explicit --mtp-draft honored";
    } else if (!in->model_has_mtp_shard && !in->mtp_path_set) {
        out->src_mtp = P36_AUTO_SRC_DEFAULT;
        out->reason_mtp = "model has no MTP shard; draft stays off";
    } else if (in->plan_verdict == P36_MEM_VERDICT_OK) {
        out->mtp_draft = in->mtp_candidate;
        out->src_mtp = P36_AUTO_SRC_AUTO;
        out->reason_mtp = "MTP shard present and the candidate plan (with MTP memory) still verdicts OK";
    } else {
        out->src_mtp = P36_AUTO_SRC_DEFAULT;
        out->reason_mtp = "MTP memory would push the plan TIGHT/OOM; draft stays off";
    }

    /* ---- ctx ---- */
    out->ctx_resolve = !in->ctx_explicit || in->ctx_auto;
    out->src_ctx = in->ctx_explicit ? P36_AUTO_SRC_EXPLICIT : P36_AUTO_SRC_AUTO;
    out->reason_ctx = out->ctx_resolve
        ? "max safe ctx from MemAvailable minus guard + spike headroom (like --ctx auto)"
        : "explicit --ctx honored";
}

static inline void p36_auto_print_choice(FILE *fp, const char *key, const char *value,
                                         p36_auto_src src, const char *reason) {
    fprintf(fp, "  %-13s : %s (%s: %s)\n", key, value, p36_auto_src_name(src), reason);
}

/* --plan-style readout of every --auto choice. final_plan is the memguard
 * plan rebuilt with the chosen values (NULL when unavailable); its resolved
 * ctx and memory numbers are printed for the ctx line. */
static inline void p36_auto_print_readout(FILE *fp, const p36_auto_input *in,
                                          const p36_auto_choices *ch,
                                          const p36_mem_plan *final_plan) {
    if (!fp || !in || !in->hw || !ch) return;
    const p36_auto_hw_info *hw = in->hw;
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double mib = 1024.0 * 1024.0;
    fprintf(fp, "  --auto        : hardware-aware planner (precedence: explicit CLI > env > TOML > --auto > defaults)\n");
    if (in->is_cpu) {
        fprintf(fp, "  gpu           : CPU backend selected; no Vulkan probe\n");
    } else if (hw->gpu_probe_ok) {
        fprintf(fp, "  gpu           : %s (%s, %.2f GiB visible, f16=%s 8bit=%s int_dot=%s subgroup=%u)\n",
                hw->device_name, hw->uma ? "UMA" : "discrete",
                (double)hw->vram_bytes / gib,
                hw->has_f16 ? "yes" : "no", hw->has_s8 ? "yes" : "no",
                hw->has_int_dot ? "yes" : "no", hw->subgroup_size);
    } else {
        fprintf(fp, "  gpu           : probe failed (%s); keeping built-in defaults\n",
                hw->probe_err[0] ? hw->probe_err : "unknown error");
    }
    if (hw->has_mem_available) {
        fprintf(fp, "  host memory   : MemAvailable %.2f GiB (%.0f MiB)\n",
                (double)hw->mem_available_bytes / gib,
                (double)hw->mem_available_bytes / mib);
    }
    char kv_k[32], kv_v[32], prefill[32], mtp[32], ctx[128];
    snprintf(kv_k, sizeof(kv_k), "%s", p36_mem_kv_type_name(ch->kv_k));
    snprintf(kv_v, sizeof(kv_v), "%s", p36_mem_kv_type_name(ch->kv_v));
    p36_auto_print_choice(fp, "cache-type-k", kv_k, ch->src_kv_k, ch->reason_kv);
    p36_auto_print_choice(fp, "cache-type-v", kv_v, ch->src_kv_v, ch->reason_kv);
    if (ch->prefill_chunk) {
        snprintf(prefill, sizeof(prefill), "%u", ch->prefill_chunk);
    } else {
        snprintf(prefill, sizeof(prefill), "engine auto");
    }
    p36_auto_print_choice(fp, "prefill-chunk", prefill, ch->src_prefill, ch->reason_prefill);
    snprintf(mtp, sizeof(mtp), "%d", ch->mtp_draft);
    p36_auto_print_choice(fp, "mtp-draft", mtp, ch->src_mtp, ch->reason_mtp);
    if (ch->ctx_resolve) {
        uint32_t resolved_ctx = final_plan ? final_plan->resolved_ctx : 0;
        uint64_t mem_avail = final_plan && final_plan->has_mem
            ? final_plan->mem.mem_available_bytes : in->plan_mem_available_bytes;
        uint64_t est = final_plan ? final_plan->total_estimated_bytes
                                  : in->plan_total_estimated_bytes;
        uint64_t headroom = final_plan ? final_plan->safety_headroom_bytes
                                      : in->plan_headroom_bytes;
        snprintf(ctx, sizeof(ctx), "%u tokens (MemAvailable=%.0f MiB, est=%.0f MiB, headroom=%.0f MiB)",
                 resolved_ctx,
                 (double)mem_avail / mib,
                 (double)est / mib,
                 (double)headroom / mib);
    } else {
        snprintf(ctx, sizeof(ctx), "%d tokens", in->ctx_size);
    }
    p36_auto_print_choice(fp, "ctx", ctx, ch->src_ctx, ch->reason_ctx);
}

/* Fill hw from /proc/meminfo and, when want_gpu and the build has Vulkan,
 * from instance-level physical-device enumeration (no device is created).
 * Always safe to call; check hw->gpu_probe_ok before trusting GPU fields. */
static inline void p36_auto_probe(p36_auto_hw_info *hw, bool want_gpu) {
    if (!hw) return;
    memset(hw, 0, sizeof(*hw));
    p36_mem_info mi;
    if (p36_mem_read_proc(&mi)) {
        hw->mem_total_bytes = mi.mem_total_bytes;
        hw->mem_available_bytes = mi.mem_available_bytes;
        hw->has_mem_total = mi.has_mem_total;
        hw->has_mem_available = mi.has_mem_available;
    }
    if (!want_gpu) {
        hw->is_cpu = true;
        return;
    }
#ifdef P36_NO_GPU
    snprintf(hw->probe_err, sizeof(hw->probe_err), "CPU-only build (P36_NO_GPU)");
#else
    uint32_t inst_ver = VK_API_VERSION_1_0;
    PFN_vkEnumerateInstanceVersion enum_inst_ver =
        (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(VK_NULL_HANDLE,
                                                              "vkEnumerateInstanceVersion");
    if (enum_inst_ver) (void)enum_inst_ver(&inst_ver);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "p36-server --auto",
        .applicationVersion = 1,
        .pEngineName = "p36",
        .engineVersion = 1,
        .apiVersion = inst_ver,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
        snprintf(hw->probe_err, sizeof(hw->probe_err), "vkCreateInstance failed");
        return;
    }
    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(inst, &ndev, NULL) != VK_SUCCESS || ndev == 0) {
        snprintf(hw->probe_err, sizeof(hw->probe_err), "no Vulkan physical devices");
        vkDestroyInstance(inst, NULL);
        return;
    }
    VkPhysicalDevice *devs = calloc(ndev, sizeof(*devs));
    if (!devs) {
        snprintf(hw->probe_err, sizeof(hw->probe_err), "out of memory enumerating devices");
        vkDestroyInstance(inst, NULL);
        return;
    }
    if (vkEnumeratePhysicalDevices(inst, &ndev, devs) != VK_SUCCESS) {
        snprintf(hw->probe_err, sizeof(hw->probe_err), "vkEnumeratePhysicalDevices failed");
        free(devs);
        vkDestroyInstance(inst, NULL);
        return;
    }

    int best_score = -1;
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties props;
        VkPhysicalDeviceFeatures feats;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        vkGetPhysicalDeviceFeatures(devs[i], &feats);

        uint32_t subgroup_size = 0;
        bool has_s16 = false, has_s8 = false, has_f16 = false, has_int_dot = false;
        if (inst_ver >= VK_API_VERSION_1_1 && props.apiVersion >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties sg = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            };
            VkPhysicalDeviceProperties2 p2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &sg,
            };
            vkGetPhysicalDeviceProperties2(devs[i], &p2);
            props = p2.properties;
            subgroup_size = sg.subgroupSize;

            VkPhysicalDevice16BitStorageFeatures s16q = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            };
            VkPhysicalDevice8BitStorageFeatures s8q = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
            };
            VkPhysicalDeviceShaderFloat16Int8Features f16q = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            };
            VkPhysicalDeviceShaderIntegerDotProductFeatures idotq = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
            };
            if (inst_ver >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2) {
                s16q.pNext = &s8q;
                s8q.pNext = &f16q;
                if (inst_ver >= VK_API_VERSION_1_3 && props.apiVersion >= VK_API_VERSION_1_3)
                    f16q.pNext = &idotq;
            }
            VkPhysicalDeviceFeatures2 f2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                .pNext = &s16q,
            };
            vkGetPhysicalDeviceFeatures2(devs[i], &f2);
            feats = f2.features;
            has_s16 = s16q.storageBuffer16BitAccess != 0;
            has_s8 = has_s16 && s8q.storageBuffer8BitAccess != 0;
            has_f16 = has_s16 && f16q.shaderFloat16 != 0;
            has_int_dot = idotq.shaderIntegerDotProduct != 0;
        }

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &nq, NULL);
        bool has_compute = false;
        if (nq > 0) {
            VkQueueFamilyProperties *qp = calloc(nq, sizeof(*qp));
            if (qp) {
                vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &nq, qp);
                for (uint32_t qi = 0; qi < nq; qi++)
                    if (qp[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) has_compute = true;
                free(qp);
            }
        }

        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mp);
        bool uma = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        uint64_t mem_bytes = 0;
        for (uint32_t hi = 0; hi < mp.memoryHeapCount; hi++) {
            if (uma || (mp.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                mem_bytes += mp.memoryHeaps[hi].size;
        }

        bool is_bc250 = props.vendorID == 0x1002u && props.deviceID == 0x13feu;
        bool is_cpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        bool usable = props.apiVersion >= VK_API_VERSION_1_1 && has_compute &&
                      feats.shaderFloat64 && feats.shaderInt64;
        int score = (usable ? 100 : 0) + (is_bc250 ? 50 : 0) + (!is_cpu ? 10 : 0);
        if (score > best_score) {
            best_score = score;
            hw->gpu_probe_ok = usable;
            hw->uma = uma;
            hw->bc250 = is_bc250;
            hw->vram_bytes = mem_bytes;
            hw->has_f16 = has_f16;
            hw->has_s8 = has_s8;
            hw->has_int_dot = has_int_dot;
            hw->subgroup_size = subgroup_size;
            snprintf(hw->device_name, sizeof(hw->device_name), "%s", props.deviceName);
            if (!usable)
                snprintf(hw->probe_err, sizeof(hw->probe_err),
                         "device '%.64s' lacks Vulkan 1.1 compute shaderFloat64/shaderInt64",
                         props.deviceName);
        }
    }
    if (best_score < 0)
        snprintf(hw->probe_err, sizeof(hw->probe_err), "no Vulkan physical devices");
    free(devs);
    vkDestroyInstance(inst, NULL);
#endif
}

#endif
