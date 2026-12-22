#ifndef P36_DOCTOR_H
#define P36_DOCTOR_H

#include "p36.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef P36_NO_GPU
#include <vulkan/vulkan.h>
#endif

typedef enum {
    P36_DOC_PASS = 0,
    P36_DOC_WARN = 1,
    P36_DOC_FAIL = 2,
    P36_DOC_SKIP = 3,
} p36_doc_level;

typedef struct {
    int pass;
    int warn;
    int fail;
    int skip;
    bool color;
} p36_doc_ctx;

static void p36_doc_emit(p36_doc_ctx *ctx, p36_doc_level lvl,
                         const char *check, const char *fmt, ...) {
    const char *tag = "INFO";
    const char *clr = "";
    const char *rst = ctx->color ? "\x1b[0m" : "";
    switch (lvl) {
    case P36_DOC_PASS:
        tag = "PASS";
        clr = ctx->color ? "\x1b[1;32m" : "";
        ctx->pass++;
        break;
    case P36_DOC_WARN:
        tag = "WARN";
        clr = ctx->color ? "\x1b[1;33m" : "";
        ctx->warn++;
        break;
    case P36_DOC_FAIL:
        tag = "FAIL";
        clr = ctx->color ? "\x1b[1;31m" : "";
        ctx->fail++;
        break;
    case P36_DOC_SKIP:
        tag = "SKIP";
        clr = ctx->color ? "\x1b[38;5;244m" : "";
        ctx->skip++;
        break;
    }
    printf("%s[%s]%s %-14s ", clr, tag, rst, check);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}

static void p36_doc_hint(const p36_doc_ctx *ctx, const char *fmt, ...) {
    const char *clr = ctx->color ? "\x1b[38;5;245m" : "";
    const char *rst = ctx->color ? "\x1b[0m" : "";
    printf("%s       hint: ", clr);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("%s\n", rst);
}

/* Execute a fixed argv without invoking a shell; captures stdout+stderr. */
static int p36_doc_run_cmd(const char *const argv[], char *buf, size_t buf_sz) {
    if (!buf || buf_sz == 0) return -1;
    buf[0] = '\0';
    int pfd[2];
    if (pipe(pfd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }

    close(pfd[1]);
    size_t used = 0;
    while (used + 1 < buf_sz) {
        ssize_t n = read(pfd[0], buf + used, buf_sz - 1 - used);
        if (n > 0) {
            used += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    buf[used] = '\0';
    close(pfd[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static bool p36_doc_has_flag(const char *line, const char *flag) {
    size_t flen = strlen(flag);
    const char *p = line;
    while ((p = strstr(p, flag)) != NULL) {
        bool left_ok = (p == line) || p[-1] == ' ' || p[-1] == '\t' || p[-1] == ':';
        char right = p[flen];
        bool right_ok = right == '\0' || right == ' ' || right == '\t' ||
                        right == '\n' || right == '\r';
        if (left_ok && right_ok) return true;
        p += flen;
    }
    return false;
}

static void p36_doc_check_host_cpu(p36_doc_ctx *ctx) {
    struct utsname u;
    if (uname(&u) != 0) {
        p36_doc_emit(ctx, P36_DOC_WARN, "host/cpu", "uname() failed (%s)", strerror(errno));
        return;
    }

    bool is_x86_64 = strcmp(u.machine, "x86_64") == 0;
    bool has_avx2 = false;
    bool has_fma = false;
    int cpus = 0;

    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        char line[4096];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "processor", 9) == 0 &&
                (line[9] == '\t' || line[9] == ':' || line[9] == ' ')) {
                cpus++;
            } else if (strncmp(line, "flags", 5) == 0 &&
                       (line[5] == '\t' || line[5] == ':' || line[5] == ' ')) {
                if (p36_doc_has_flag(line, "avx2")) has_avx2 = true;
                if (p36_doc_has_flag(line, "fma")) has_fma = true;
            }
        }
        fclose(fp);
    }

    if (is_x86_64) {
        if (has_avx2 && has_fma) {
            p36_doc_emit(ctx, P36_DOC_PASS, "host/cpu",
                         "%s %s (%s, %d logical CPUs, AVX2+FMA)",
                         u.sysname, u.release, u.machine, cpus > 0 ? cpus : 1);
        } else {
            p36_doc_emit(ctx, P36_DOC_WARN, "host/cpu",
                         "%s %s (%s, %d logical CPUs, AVX2=%s FMA=%s)",
                         u.sysname, u.release, u.machine, cpus > 0 ? cpus : 1,
                         has_avx2 ? "yes" : "no", has_fma ? "yes" : "no");
            p36_doc_hint(ctx, "prebuilt binaries require AVX2 (x86-64-v3); build from source with NATIVE_CPU_FLAG= if needed");
        }
    } else {
        p36_doc_emit(ctx, P36_DOC_PASS, "host/cpu",
                     "%s %s (%s, %d logical CPUs)",
                     u.sysname, u.release, u.machine, cpus > 0 ? cpus : 1);
    }
}

static bool p36_doc_parse_meminfo_kb(const char *line, const char *key, uint64_t *out_kb) {
    size_t klen = strlen(key);
    if (strncmp(line, key, klen) != 0) return false;
    char *end = NULL;
    unsigned long long val = strtoull(line + klen, &end, 10);
    if (end == line + klen) return false;
    *out_kb = (uint64_t)val;
    return true;
}

static void p36_doc_check_memory(p36_doc_ctx *ctx) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) {
        p36_doc_emit(ctx, P36_DOC_WARN, "memory",
                     "cannot read /proc/meminfo (%s)", strerror(errno));
        return;
    }

    uint64_t mem_total_kb = 0, mem_avail_kb = 0, swap_total_kb = 0;
    bool got_total = false, got_avail = false, got_swap = false;
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        if (!got_total && p36_doc_parse_meminfo_kb(line, "MemTotal:", &mem_total_kb))
            got_total = true;
        else if (!got_avail && p36_doc_parse_meminfo_kb(line, "MemAvailable:", &mem_avail_kb))
            got_avail = true;
        else if (!got_swap && p36_doc_parse_meminfo_kb(line, "SwapTotal:", &swap_total_kb))
            got_swap = true;
    }
    fclose(fp);

    if (!got_total) {
        p36_doc_emit(ctx, P36_DOC_WARN, "memory", "MemTotal missing in /proc/meminfo");
        return;
    }

    double total_gib = (double)mem_total_kb / (1024.0 * 1024.0);
    double avail_gib = (double)(got_avail ? mem_avail_kb : 0) / (1024.0 * 1024.0);
    double swap_gib = (double)(got_swap ? swap_total_kb : 0) / (1024.0 * 1024.0);

    if (total_gib >= 14.0) {
        if (got_avail && avail_gib < 8.0) {
            p36_doc_emit(ctx, P36_DOC_WARN, "memory",
                         "MemTotal %.2f GiB, MemAvailable %.2f GiB (low free RAM)",
                         total_gib, avail_gib);
            p36_doc_hint(ctx, "free memory or pass --ssd-streaming before loading a 12 GiB resident model");
        } else {
            p36_doc_emit(ctx, P36_DOC_PASS, "memory",
                         "MemTotal %.2f GiB, MemAvailable %.2f GiB (tier: resident Qwen4/Inkling-2 BCQ, ~64K-128K ctx)",
                         total_gib, avail_gib);
        }
    } else if (total_gib >= 7.5) {
        p36_doc_emit(ctx, P36_DOC_WARN, "memory",
                     "MemTotal %.2f GiB, MemAvailable %.2f GiB (tier: 8 GB, use --ssd-streaming for 35B MoE)",
                     total_gib, avail_gib);
    } else {
        p36_doc_emit(ctx, P36_DOC_WARN, "memory",
                     "MemTotal %.2f GiB, MemAvailable %.2f GiB (below 8 GiB recommended for 35B MoE streaming)",
                     total_gib, avail_gib);
    }

    if (!got_swap || swap_total_kb == 0) {
        p36_doc_emit(ctx, P36_DOC_WARN, "swap",
                     "SwapTotal 0.00 GiB (no swap configured; zram/swapfile helps avoid OOM on large mmap/ctx)");
    } else {
        p36_doc_emit(ctx, P36_DOC_PASS, "swap", "SwapTotal %.2f GiB", swap_gib);
    }
}

static void p36_doc_check_disk(p36_doc_ctx *ctx) {
    struct statvfs sv;
    if (statvfs(".", &sv) == 0) {
        double free_gib = (double)((uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize) / 1073741824.0;
        if (free_gib >= 15.0) {
            p36_doc_emit(ctx, P36_DOC_PASS, "disk (cwd)", "%.2f GiB free", free_gib);
        } else {
            p36_doc_emit(ctx, P36_DOC_WARN, "disk (cwd)",
                         "%.2f GiB free (< 15 GiB; Qwen4 BCQ + ple_ngram.bin needs ~22 GiB, GGUF ~10-13 GiB)",
                         free_gib);
        }
    } else {
        p36_doc_emit(ctx, P36_DOC_WARN, "disk (cwd)", "statvfs('.') failed (%s)", strerror(errno));
    }

    const char *home = getenv("HOME");
    if (home && home[0]) {
        char p36_dir[PATH_MAX];
        if (snprintf(p36_dir, sizeof(p36_dir), "%s/.p36", home) < (int)sizeof(p36_dir)) {
            struct stat st;
            if (stat(p36_dir, &st) == 0 && S_ISDIR(st.st_mode)) {
                if (statvfs(p36_dir, &sv) == 0) {
                    double free_gib = (double)((uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize) / 1073741824.0;
                    if (free_gib >= 2.0) {
                        p36_doc_emit(ctx, P36_DOC_PASS, "disk (~/.p36)", "%.2f GiB free in %s", free_gib, p36_dir);
                    } else {
                        p36_doc_emit(ctx, P36_DOC_WARN, "disk (~/.p36)",
                                     "%.2f GiB free in %s (< 2 GiB for KV/pipeline cache)",
                                     free_gib, p36_dir);
                    }
                }
            } else {
                p36_doc_emit(ctx, P36_DOC_PASS, "disk (~/.p36)",
                             "%s does not exist yet (created on demand)", p36_dir);
            }
        }
    }
}

static bool p36_doc_parse_glslang_version(const char *out, int *maj, int *min, int *pat) {
    const char *p = strstr(out, "Glslang Version:");
    if (p) {
        p += strlen("Glslang Version:");
        while (*p == ' ' || *p == '\t') p++;
        const char *line_end = strchr(p, '\n');
        const char *colon = strchr(p, ':');
        /* Handle distro epoch prefixes such as "11:16.7.0". */
        if (colon && (!line_end || colon < line_end)) p = colon + 1;
        if (sscanf(p, "%d.%d.%d", maj, min, pat) == 3) return true;
    }
    p = strstr(out, "glslang Khronos.");
    if (p) {
        p += strlen("glslang Khronos.");
        while (*p == ' ' || *p == '\t') p++;
        if (sscanf(p, "%d.%d.%d", maj, min, pat) == 3) return true;
    }
    return false;
}

static void p36_doc_check_glslang(p36_doc_ctx *ctx) {
    const char *const argv[] = { "glslangValidator", "--version", NULL };
    char out[2048];
    int rc = p36_doc_run_cmd(argv, out, sizeof(out));
    if (rc == 127 || rc < 0) {
        p36_doc_emit(ctx, P36_DOC_WARN, "glslang",
                     "glslangValidator not found in PATH (only needed when rebuilding SPIR-V shaders)");
        p36_doc_hint(ctx, "install glslang >= 16.5.0 (Debian/Ubuntu: glslang-tools, Arch/Fedora: glslang)");
        return;
    }

    int maj = 0, min = 0, pat = 0;
    if (!p36_doc_parse_glslang_version(out, &maj, &min, &pat)) {
        p36_doc_emit(ctx, P36_DOC_WARN, "glslang",
                     "glslangValidator ran (exit %d) but version could not be parsed", rc);
        return;
    }

    bool ok = (maj > 16) || (maj == 16 && min > 5) || (maj == 16 && min == 5 && pat >= 0);
    if (ok) {
        p36_doc_emit(ctx, P36_DOC_PASS, "glslang",
                     "glslangValidator %d.%d.%d (>= 16.5.0)", maj, min, pat);
    } else {
        p36_doc_emit(ctx, P36_DOC_WARN, "glslang",
                     "glslangValidator %d.%d.%d (< 16.5.0; Ubuntu 24.04's 15.1.0 breaks dot-product shaders)",
                     maj, min, pat);
        p36_doc_hint(ctx, "upgrade glslangValidator to >= 16.5.0 before compiling shaders from source");
    }
}

static void p36_doc_check_vulkan(p36_doc_ctx *ctx, bool *bc250_detected, uint32_t *subgroup_size_out) {
    *bc250_detected = false;
    *subgroup_size_out = 0;

#ifdef P36_NO_GPU
    p36_doc_emit(ctx, P36_DOC_SKIP, "vulkan",
                 "skipped (CPU-only build compiled with P36_NO_GPU)");
#else
    uint32_t inst_ver = VK_API_VERSION_1_0;
    PFN_vkEnumerateInstanceVersion enum_inst_ver =
        (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(VK_NULL_HANDLE,
                                                              "vkEnumerateInstanceVersion");
    if (enum_inst_ver) (void)enum_inst_ver(&inst_ver);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "p36-doctor",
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
    VkResult vr = vkCreateInstance(&ici, NULL, &inst);
    if (vr != VK_SUCCESS) {
        p36_doc_emit(ctx, P36_DOC_FAIL, "vulkan",
                     "vkCreateInstance failed (VkResult %d)", (int)vr);
        p36_doc_hint(ctx, "verify Vulkan ICD loader and GPU driver (e.g. mesa-vulkan-drivers / vulkan-radeon)");
        return;
    }

    uint32_t ndev = 0;
    vr = vkEnumeratePhysicalDevices(inst, &ndev, NULL);
    if (vr != VK_SUCCESS || ndev == 0) {
        p36_doc_emit(ctx, P36_DOC_FAIL, "vulkan",
                     "no Vulkan physical devices found (VkResult %d, count=%u)", (int)vr, ndev);
        p36_doc_hint(ctx, "check /usr/share/vulkan/icd.d, permissions on /dev/dri/renderD*, and remove nomodeset");
        vkDestroyInstance(inst, NULL);
        return;
    }

    VkPhysicalDevice *devs = calloc(ndev, sizeof(*devs));
    if (!devs) {
        p36_doc_emit(ctx, P36_DOC_FAIL, "vulkan", "out of memory enumerating %u Vulkan devices", ndev);
        vkDestroyInstance(inst, NULL);
        return;
    }
    if (vkEnumeratePhysicalDevices(inst, &ndev, devs) != VK_SUCCESS) {
        free(devs);
        p36_doc_emit(ctx, P36_DOC_FAIL, "vulkan", "vkEnumeratePhysicalDevices failed");
        vkDestroyInstance(inst, NULL);
        return;
    }

    bool any_usable = false;
    int best_score = -1;
    uint32_t best_subgroup = 0;
    bool best_bc250 = false;
    bool best_has_f16 = false;
    bool best_has_s16 = false;
    bool best_is_cpu = false;
    double best_mem_gib = 0.0;
    char best_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {0};

    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties props;
        VkPhysicalDeviceFeatures feats;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        vkGetPhysicalDeviceFeatures(devs[i], &feats);

        uint32_t subgroup_size = 0;
        bool subgroup_arith = false;
        char driver_str[VK_MAX_DRIVER_NAME_SIZE + VK_MAX_DRIVER_INFO_SIZE + 2];
        snprintf(driver_str, sizeof(driver_str), "unknown");
        bool has_s16 = false, has_s8 = false, has_f16 = false, has_int_dot = false;

        if (inst_ver >= VK_API_VERSION_1_1 && props.apiVersion >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties sg = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            };
            VkPhysicalDeviceDriverProperties drv = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            };
            VkPhysicalDeviceProperties2 p2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &sg,
            };
            if (inst_ver >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2)
                sg.pNext = &drv;
            vkGetPhysicalDeviceProperties2(devs[i], &p2);
            props = p2.properties;
            subgroup_size = sg.subgroupSize;
            subgroup_arith = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
            if (inst_ver >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2 &&
                drv.driverName[0]) {
                snprintf(driver_str, sizeof(driver_str), "%s %s", drv.driverName, drv.driverInfo);
            }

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
        bool has_compute = false, has_ace = false;
        if (nq > 0) {
            VkQueueFamilyProperties *qp = calloc(nq, sizeof(*qp));
            if (qp) {
                vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &nq, qp);
                for (uint32_t qi = 0; qi < nq; qi++) {
                    if (qp[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                        has_compute = true;
                        if ((qp[qi].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) has_ace = true;
                    }
                }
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
        double mem_gib = (double)mem_bytes / 1073741824.0;

        bool is_bc250 = props.vendorID == 0x1002u && props.deviceID == 0x13feu;
        bool is_cpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        bool api_ok = props.apiVersion >= VK_API_VERSION_1_1;
        bool usable = api_ok && has_compute && feats.shaderFloat64 && feats.shaderInt64;
        if (usable) any_usable = true;

        int score = (usable ? 100 : 0) + (is_bc250 ? 50 : 0) + (!is_cpu ? 10 : 0);
        if (score > best_score) {
            best_score = score;
            best_subgroup = subgroup_size;
            best_bc250 = is_bc250;
            best_has_f16 = has_f16;
            best_has_s16 = has_s16;
            best_is_cpu = is_cpu;
            best_mem_gib = mem_gib;
            snprintf(best_name, sizeof(best_name), "%s", props.deviceName);
        }

        p36_doc_emit(ctx, usable ? P36_DOC_PASS : P36_DOC_WARN, "vulkan/dev",
                     "%s (%04x:%04x%s, Vulkan %u.%u.%u, %s, %.2f GiB%s)",
                     props.deviceName, props.vendorID, props.deviceID,
                     is_bc250 ? " BC-250/gfx1013" : "",
                     VK_VERSION_MAJOR(props.apiVersion),
                     VK_VERSION_MINOR(props.apiVersion),
                     VK_VERSION_PATCH(props.apiVersion),
                     driver_str, mem_gib, uma ? " UMA" : "");
        p36_doc_emit(ctx, usable ? P36_DOC_PASS : P36_DOC_WARN, "vulkan/feat",
                     "f64=%s i64=%s subgroup=%u%s 16bit_storage=%s f16=%s 8bit_storage=%s int_dot=%s compute=%s%s",
                     feats.shaderFloat64 ? "yes" : "NO",
                     feats.shaderInt64 ? "yes" : "NO",
                     subgroup_size,
                     subgroup_arith ? "(arith)" : "",
                     has_s16 ? "yes" : "no",
                     has_f16 ? "yes" : "no",
                     has_s8 ? "yes" : "no",
                     has_int_dot ? "yes" : "no",
                     has_compute ? "yes" : "NO",
                     has_ace ? "+ACE" : "");
    }

    if (!any_usable) {
        p36_doc_emit(ctx, P36_DOC_FAIL, "vulkan",
                     "no Vulkan device supports API >= 1.1, compute, shaderFloat64, and shaderInt64");
        p36_doc_hint(ctx, "shaderFloat64 and shaderInt64 are mandatory for p36 Vulkan kernels (use Mesa RADV on AMD)");
    } else {
        if (best_is_cpu) {
            p36_doc_emit(ctx, P36_DOC_WARN, "vulkan/type",
                         "selected device '%s' is a CPU/software Vulkan rasterizer", best_name);
            p36_doc_hint(ctx, "check Mesa RADV installation and ensure nomodeset is not on the kernel cmdline");
        }
        if (!best_has_s16 || !best_has_f16) {
            p36_doc_emit(ctx, P36_DOC_WARN, "vulkan/opt",
                         "storageBuffer16BitAccess or shaderFloat16 missing on %s; using generic fallback kernels",
                         best_name);
        }
        if (best_bc250 && best_mem_gib < 13.5) {
            p36_doc_emit(ctx, P36_DOC_WARN, "bc250/vram",
                         "BC-250 GPU-visible memory %.2f GiB < 13.5 GiB", best_mem_gib);
            p36_doc_hint(ctx, "set UMA_SIZE 512 and kernel params amdgpu.gttsize=14750 ttm.pages_limit=3959290 ttm.page_pool_size=3959290 (see docs/hardware/bc250.md)");
        }
        *bc250_detected = best_bc250;
        *subgroup_size_out = best_subgroup;
    }

    free(devs);
    vkDestroyInstance(inst, NULL);
#endif
}

static bool p36_doc_governor_unit_exists(void) {
    static const char *const paths[] = {
        "/etc/systemd/system/cyan-skillfish-governor-smu.service",
        "/usr/lib/systemd/system/cyan-skillfish-governor-smu.service",
        "/lib/systemd/system/cyan-skillfish-governor-smu.service",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (access(paths[i], F_OK) == 0) return true;
    }
    return false;
}

static void p36_doc_check_governor(p36_doc_ctx *ctx, bool bc250_detected) {
    if (!bc250_detected && !p36_doc_governor_unit_exists()) {
        p36_doc_emit(ctx, P36_DOC_SKIP, "bc250/gov",
                     "skipped (non-BC-250 host and no cyan-skillfish-governor-smu unit found)");
        return;
    }

    const char *const argv[] = {
        "systemctl", "is-active", "cyan-skillfish-governor-smu", NULL
    };
    char out[256];
    int rc = p36_doc_run_cmd(argv, out, sizeof(out));
    size_t len = strlen(out);
    while (len > 0 && (out[len - 1] == '\n' || out[len - 1] == '\r' || out[len - 1] == ' '))
        out[--len] = '\0';

    if (rc == 127 || rc < 0) {
        p36_doc_emit(ctx, P36_DOC_WARN, "bc250/gov",
                     "systemctl unavailable; cannot verify cyan-skillfish-governor-smu");
    } else if (rc == 0 && strcmp(out, "active") == 0) {
        p36_doc_emit(ctx, P36_DOC_PASS, "bc250/gov",
                     "cyan-skillfish-governor-smu is active");
    } else {
        p36_doc_emit(ctx, P36_DOC_WARN, "bc250/gov",
                     "cyan-skillfish-governor-smu is %s (BC-250 may stay at 1500 MHz, ~20-28%% slower)",
                     out[0] ? out : "inactive");
        p36_doc_hint(ctx, "sudo systemctl enable --now cyan-skillfish-governor-smu.service");
    }
}

static int p36_doc_count_spv(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    int count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t n = strlen(de->d_name);
        if (n > 4 && strcmp(de->d_name + n - 4, ".spv") == 0) count++;
    }
    closedir(d);
    return count;
}

static void p36_doc_check_shaders(p36_doc_ctx *ctx, uint32_t subgroup_size) {
    char candidates[3][PATH_MAX];
    int ncand = 0;

    const char *env_dir = getenv("P36_SHADER_DIR");
    if (env_dir && env_dir[0] &&
        snprintf(candidates[ncand], PATH_MAX, "%s/vulkan", env_dir) < PATH_MAX) {
        ncand++;
    }

    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            if (snprintf(candidates[ncand], PATH_MAX, "%s/vulkan", exe) < PATH_MAX)
                ncand++;
        }
    }

    if (snprintf(candidates[ncand], PATH_MAX, "./vulkan") < PATH_MAX)
        ncand++;

    int best_count = 0;
    const char *found_dir = NULL;
    for (int i = 0; i < ncand; i++) {
        int c = p36_doc_count_spv(candidates[i]);
        if (c > 0) {
            best_count = c;
            found_dir = candidates[i];
            break;
        }
    }

    if (found_dir) {
        p36_doc_emit(ctx, P36_DOC_PASS, "shaders",
                     "%d .spv files in %s", best_count, found_dir);
        if (subgroup_size == 32u) {
            char w32[PATH_MAX];
            size_t flen = strlen(found_dir);
            if (flen + 5 < sizeof(w32)) {
                snprintf(w32, sizeof(w32), "%s_w32", found_dir);
                int w32c = p36_doc_count_spv(w32);
                if (w32c > 0) {
                    p36_doc_emit(ctx, P36_DOC_PASS, "shaders/w32",
                                 "%d wave32 .spv files in %s", w32c, w32);
                } else {
                    p36_doc_emit(ctx, P36_DOC_WARN, "shaders/w32",
                                 "subgroupSize=32 detected but %s has no .spv files", w32);
                    p36_doc_hint(ctx, "build wave32 shaders if running on a 32-lane GPU (see Makefile VULKAN_W32_SHADERS)");
                }
            }
        }
    } else {
#ifdef P36_NO_GPU
        p36_doc_emit(ctx, P36_DOC_PASS, "shaders",
                     "no vulkan/*.spv found (not needed for P36_NO_GPU CPU-only build)");
#else
        p36_doc_emit(ctx, P36_DOC_FAIL, "shaders",
                     "no compiled vulkan/*.spv shaders found (checked P36_SHADER_DIR, binary dir, ./vulkan)");
        p36_doc_hint(ctx, "run 'make' to compile SPIR-V shaders or set P36_SHADER_DIR");
#endif
    }
}

static void p36_doc_check_models(p36_doc_ctx *ctx) {
    struct stat st;
    bool default_ok = (stat(P36_DEFAULT_MODEL_PATH, &st) == 0 && S_ISREG(st.st_mode));
    int found = 0;

    DIR *d = opendir("gguf");
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char path[PATH_MAX];
            if (snprintf(path, sizeof(path), "gguf/%s", de->d_name) >= (int)sizeof(path))
                continue;
            if (stat(path, &st) != 0) continue;

            size_t n = strlen(de->d_name);
            if (S_ISREG(st.st_mode) && n > 5 && strcmp(de->d_name + n - 5, ".gguf") == 0) {
                found++;
                double gib = (double)st.st_size / 1073741824.0;
                p36_doc_emit(ctx, P36_DOC_PASS, "model/gguf", "%s (%.2f GiB)", path, gib);
            } else if (S_ISDIR(st.st_mode)) {
                char bcq_manifest[PATH_MAX];
                struct stat mst;
                if (snprintf(bcq_manifest, sizeof(bcq_manifest), "%s/bcq.json", path) < (int)sizeof(bcq_manifest) &&
                    stat(bcq_manifest, &mst) == 0 && S_ISREG(mst.st_mode)) {
                    found++;
                    char ple[PATH_MAX];
                    bool has_ple = (snprintf(ple, sizeof(ple), "%s/ple_ngram.bin", path) < (int)sizeof(ple) &&
                                    stat(ple, &mst) == 0);
                    p36_doc_emit(ctx, P36_DOC_PASS, "model/bcq",
                                 "%s (bcq.json%s)", path, has_ple ? " + ple_ngram.bin" : "");
                }
            }
        }
        closedir(d);
    }

    if (found > 0) {
        p36_doc_emit(ctx, P36_DOC_PASS, "models",
                     "%d local model(s) in ./gguf/ (default path %s)",
                     found, default_ok ? "present" : "missing; pass -m <path>");
    } else {
        p36_doc_emit(ctx, P36_DOC_WARN, "models",
                     "no .gguf or BCQ models found in ./gguf/");
        p36_doc_hint(ctx, "run ./scripts/download_model.sh qwen4-bcq (or q2-imatrix), or pass -m <path>");
    }
}

static int p36_doctor_run(void) {
    p36_doc_ctx ctx = { .color = isatty(fileno(stdout)) != 0 };
    printf("p36 --doctor (%s)\n", P36_VERSION);

    p36_doc_check_host_cpu(&ctx);
    p36_doc_check_memory(&ctx);
    p36_doc_check_disk(&ctx);
    p36_doc_check_glslang(&ctx);

    bool bc250_detected = false;
    uint32_t subgroup_size = 0;
    p36_doc_check_vulkan(&ctx, &bc250_detected, &subgroup_size);
    p36_doc_check_governor(&ctx, bc250_detected);
    p36_doc_check_shaders(&ctx, subgroup_size);
    p36_doc_check_models(&ctx);

    printf("Summary: %d passed, %d warning%s, %d failed, %d skipped\n",
           ctx.pass,
           ctx.warn, ctx.warn == 1 ? "" : "s",
           ctx.fail,
           ctx.skip);
    return ctx.fail > 0 ? 1 : 0;
}

#endif
