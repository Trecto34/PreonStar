/* Unit tests for src/p36_memguard.h (CPU-only, zero GPU/engine deps). */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_memguard.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

static bool write_zeros(const char *path, size_t bytes) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    if (bytes > 0) {
        if (fseek(fp, (long)(bytes - 1), SEEK_SET) != 0 || fputc(0, fp) == EOF) {
            fclose(fp);
            return false;
        }
    }
    return fclose(fp) == 0;
}

static bool write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(text);
    bool ok = fwrite(text, 1, n, fp) == n;
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static void write_le32(FILE *fp, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    fwrite(b, 1, 4, fp);
}

static void write_le64(FILE *fp, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i));
    fwrite(b, 1, 8, fp);
}

static void test_meminfo_parsing(void) {
    const char *sample =
        "MemTotal:       16384000 kB\n"
        "MemFree:         1024000 kB\n"
        "MemAvailable:   12288000 kB\n"
        "Buffers:          123456 kB\n"
        "SwapTotal:       4194304 kB\n"
        "SwapFree:        3145728 kB\n";
    p36_mem_info info;
    CHECK(p36_mem_parse_meminfo(sample, &info), "parse valid /proc/meminfo");
    CHECK(info.has_mem_total && info.mem_total_bytes == 16384000ULL * 1024ULL, "MemTotal bytes");
    CHECK(info.has_mem_available && info.mem_available_bytes == 12288000ULL * 1024ULL, "MemAvailable bytes");
    CHECK(info.has_swap_total && info.swap_total_bytes == 4194304ULL * 1024ULL, "SwapTotal bytes");
    CHECK(info.has_swap_free && info.swap_free_bytes == 3145728ULL * 1024ULL, "SwapFree bytes");

    /* CRLF and missing SwapTotal */
    const char *crlf = "MemAvailable: 524288 kB\r\nMemTotal: 1048576 kB\r\n";
    CHECK(p36_mem_parse_meminfo(crlf, &info), "parse CRLF meminfo");
    CHECK(info.mem_available_bytes == 524288ULL * 1024ULL, "CRLF MemAvailable");
    CHECK(info.mem_total_bytes == 1048576ULL * 1024ULL, "CRLF MemTotal");
    CHECK(!info.has_swap_total && !info.has_swap_free, "missing swap flags false");

    /* Malformed inputs */
    CHECK(!p36_mem_parse_meminfo(NULL, &info), "NULL text rejected");
    CHECK(!p36_mem_parse_meminfo("", &info), "empty text rejected");
    CHECK(!p36_mem_parse_meminfo("MemTotal: 1000 kB\n", NULL), "NULL out rejected");
    CHECK(!p36_mem_parse_meminfo("MemTotal: 1000 kB\nMemFree: 500 kB\n", &info), "missing MemAvailable fails");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: -100 kB\n", &info), "negative MemAvailable rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: abc kB\n", &info), "non-numeric MemAvailable rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 100 bananas\n", &info), "bad unit rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 100 kB extra\n", &info), "trailing garbage rejected");
    CHECK(!p36_mem_parse_meminfo("MemAvailable: 184467440737095516150 kB\n", &info), "overflow rejected");

    /* Live /proc/meminfo on Linux */
    if (access("/proc/meminfo", R_OK) == 0) {
        p36_mem_info live;
        CHECK(p36_mem_read_proc(&live), "live /proc/meminfo read succeeds");
        CHECK(live.has_mem_total && live.mem_total_bytes > 0, "live MemTotal > 0");
        CHECK(live.has_mem_available && live.mem_available_bytes > 0, "live MemAvailable > 0");
    }
}

static void test_guard_threshold_and_routes(void) {
    CHECK(p36_mem_guard_mib_from_env(NULL) == 256u, "default guard 256 MiB");
    CHECK(p36_mem_guard_mib_from_env("") == 256u, "empty env -> default 256 MiB");
    CHECK(p36_mem_guard_mib_from_env("0") == 0u, "0 disables guard");
    CHECK(p36_mem_guard_mib_from_env("512") == 512u, "512 MiB parsed");
    CHECK(p36_mem_guard_mib_from_env("-10") == 256u, "negative env -> default");
    CHECK(p36_mem_guard_mib_from_env("256mb") == 256u, "trailing chars -> default");
    CHECK(p36_mem_guard_mib_from_env("nope") == 256u, "non-numeric -> default");
    CHECK(p36_mem_guard_mib_from_env("999999999999") == 256u, "huge env -> default");

    setenv("P36_MEM_GUARD_MIB", "400", 1);
    CHECK(p36_mem_guard_resolve_mib(-1) == 400u, "env overrides default when cli=-1");
    CHECK(p36_mem_guard_resolve_mib(0) == 0u, "cli 0 overrides env to disable");
    CHECK(p36_mem_guard_resolve_mib(128) == 128u, "cli N overrides env");
    unsetenv("P36_MEM_GUARD_MIB");
    CHECK(p36_mem_guard_resolve_mib(-1) == 256u, "unset env restores 256 MiB");

    p36_mem_info low = {
        .mem_total_bytes = 16ULL << 30,
        .mem_available_bytes = 128ULL << 20,
        .has_mem_total = true,
        .has_mem_available = true,
    };
    p36_mem_info exact = low;
    exact.mem_available_bytes = 256ULL << 20;

    CHECK(!p36_mem_guard_ok(&low, 256ULL << 20), "128 MiB < 256 MiB fails");
    CHECK(p36_mem_guard_ok(&exact, 256ULL << 20), "256 MiB >= 256 MiB passes");
    CHECK(p36_mem_guard_ok(&low, 0), "guard=0 disables check");
    CHECK(!p36_mem_guard_ok(NULL, 256ULL << 20), "NULL info fails when guard > 0");

    char err[160] = {0};
    const uint64_t g256 = 256ULL << 20;
    CHECK(!p36_mem_guard_check_request("POST", "/v1/chat/completions", &low, g256, err, sizeof(err)),
          "rejects /v1/chat/completions under guard");
    CHECK(strstr(err, "128 MiB available < 256 MiB guard") != NULL, "503 message includes MiB values");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/responses", &low, g256, err, sizeof(err)),
          "rejects /v1/responses under guard");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/completions", &low, g256, err, sizeof(err)),
          "rejects /v1/completions under guard");
    CHECK(!p36_mem_guard_check_request("POST", "/v1/messages", &low, g256, err, sizeof(err)),
          "rejects /v1/messages under guard");
    CHECK(p36_mem_guard_check_request("POST", "/v1/chat/completions", &low, 0, err, sizeof(err)),
          "guard=0 allows /v1/chat/completions even at 128 MiB");

    /* Monitoring/health/preflight routes must NEVER be blocked even with 0 MiB available */
    p36_mem_info zero = { .mem_available_bytes = 0, .has_mem_available = true };
    CHECK(p36_mem_guard_check_request("GET", "/health", &zero, g256, err, sizeof(err)), "GET /health never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/v1/health", &zero, g256, err, sizeof(err)), "GET /v1/health never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/metrics", &zero, g256, err, sizeof(err)), "GET /metrics never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/slots", &zero, g256, err, sizeof(err)), "GET /slots never blocked");
    CHECK(p36_mem_guard_check_request("GET", "/v1/models", &zero, g256, err, sizeof(err)), "GET /v1/models never blocked");
    CHECK(p36_mem_guard_check_request("OPTIONS", "/v1/chat/completions", &zero, g256, err, sizeof(err)), "OPTIONS never blocked");
}

static void test_bcq_and_gguf_plan(void) {
    char tmpdir[] = "/tmp/p36-memguard-test-XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL, "create temp dir");

    /* 1. Synthetic BCQ dir with ple_ngram.bin + embed_tokens + mtp.safetensors */
    char bcqdir[256], p_json[320], p_trunk[320], p_exp[320], p_head[320], p_mtp[320], p_ple[320];
    snprintf(bcqdir, sizeof(bcqdir), "%s/bcq", tmpdir);
    CHECK(mkdir(bcqdir, 0755) == 0, "mkdir bcq");
    snprintf(p_json, sizeof(p_json), "%s/bcq.json", bcqdir);
    snprintf(p_trunk, sizeof(p_trunk), "%s/trunk.safetensors", bcqdir);
    snprintf(p_exp, sizeof(p_exp), "%s/experts_00.safetensors", bcqdir);
    snprintf(p_head, sizeof(p_head), "%s/head.safetensors", bcqdir);
    snprintf(p_mtp, sizeof(p_mtp), "%s/mtp.safetensors", bcqdir);
    snprintf(p_ple, sizeof(p_ple), "%s/ple_ngram.bin", bcqdir);

    /* Create shards: trunk=4 MiB, experts_00=8 MiB, head=6 MiB (of which 4 MiB is host_only embed_tokens),
     * mtp=2 MiB, ple_ngram.bin=10 MiB (CPU-mmap'd, MUST NOT be in gpu_weight_bytes). */
    const uint64_t mib = 1024ULL * 1024ULL;
    CHECK(write_zeros(p_trunk, 4 * mib), "write trunk.safetensors");
    CHECK(write_zeros(p_exp, 8 * mib), "write experts_00.safetensors");
    CHECK(write_zeros(p_head, 6 * mib), "write head.safetensors");
    CHECK(write_zeros(p_mtp, 2 * mib), "write mtp.safetensors");
    CHECK(write_zeros(p_ple, 10 * mib), "write ple_ngram.bin");

    const char *bcq_json =
        "{\n"
        "  \"format_version\": 1,\n"
        "  \"arch\": \"qwen4_moe\",\n"
        "  \"n_layers\": 40,\n"
        "  \"ple_ngram\": {\"file\": \"ple_ngram.bin\", \"size_bytes\": 10485760},\n"
        "  \"tensors\": {\n"
        "    \"embed_tokens.weight\": {\"file\": \"head.safetensors\", \"codec\": \"bf16_u16\", \"host_only\": true, \"nbytes\": 4194304}\n"
        "  }\n"
        "}\n";
    CHECK(write_text(p_json, bcq_json), "write bcq.json");

    p36_mem_info mem16 = {
        .mem_total_bytes = 16ULL << 30,
        .mem_available_bytes = 15ULL << 30,
        .swap_total_bytes = 0,
        .swap_free_bytes = 0,
        .has_mem_total = true,
        .has_mem_available = true,
        .has_swap_total = true,
        .has_swap_free = true,
    };

    p36_mem_plan_input in = {
        .model_path = bcqdir,
        .backend_name = "vulkan",
        .cache_type_k = P36_MEM_KV_Q8_0,
        .cache_type_v = P36_MEM_KV_Q4_0,
        .ctx_size = 32768,
        .prefill_chunk = 1024,
        .slot_count = 1,
        .mtp_draft_tokens = 1,
        .guard_bytes = 256ULL * mib,
    };
    p36_mem_plan plan;
    char err[256] = {0};
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build BCQ plan (MTP off)");
    CHECK(plan.model.kind == P36_MEM_MODEL_BCQ_DIR, "detected BCQ dir");
    CHECK(plan.model.arch == P36_MEM_ARCH_QWEN35_MOE, "detected qwen4_moe arch");
    /* 4 + 8 + (6 - 4) = 14 MiB GPU weights; 10 MiB PLE excluded; 2 MiB MTP excluded while draft=1 */
    CHECK(plan.model.gpu_weight_bytes == 14ULL * mib, "BCQ GPU weights exclude PLE & host embed");
    CHECK(plan.model.host_ple_bytes == 10ULL * mib, "BCQ PLE reported separately");
    CHECK(plan.model.host_embed_bytes == 4ULL * mib, "BCQ host embed reported separately");
    CHECK(plan.mtp_bytes == 0, "MTP not counted when --mtp-draft 1");
    CHECK(plan.verdict == P36_MEM_VERDICT_OK, "14 MiB + 32K ctx fits in 15 GiB");
    CHECK(plan.max_safe_ctx > 32768u, "max safe ctx > 32768");

    /* Enable MTP draft=4 -> mtp.safetensors (2 MiB) included */
    in.mtp_draft_tokens = 4;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build BCQ plan (MTP on)");
    CHECK(plan.mtp_bytes == 2ULL * mib, "MTP shard counted when --mtp-draft > 1");

    /* 2. Multi-slot & KV quant comparison on max_safe_ctx */
    p36_mem_plan plan_4slot, plan_f16, plan_sealkv;
    in.mtp_draft_tokens = 1;
    in.slot_count = 4;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_4slot, err, sizeof(err)), "build 4-slot plan");
    CHECK(plan_4slot.total_ctx_bytes == plan_4slot.per_slot_ctx.total_bytes * 4ULL, "4-slot ctx scales x4");

    in.slot_count = 1;
    in.cache_type_k = P36_MEM_KV_F16;
    in.cache_type_v = P36_MEM_KV_F16;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_f16, err, sizeof(err)), "build F16 plan");
    in.cache_type_k = P36_MEM_KV_SEALKV2;
    in.cache_type_v = P36_MEM_KV_SEALKV2;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan_sealkv, err, sizeof(err)), "build SealKV2 plan");
    CHECK(plan_f16.max_safe_ctx <= plan_sealkv.max_safe_ctx, "SealKV2 allows >= max_safe_ctx vs F16");
    CHECK(plan_4slot.max_safe_ctx < plan_sealkv.max_safe_ctx, "4-slot lowers per-slot max_safe_ctx");

    /* 3. Verdict thresholds: TIGHT and LIKELY OOM */
    in.cache_type_k = P36_MEM_KV_Q8_0;
    in.cache_type_v = P36_MEM_KV_Q4_0;
    in.ctx_size = 32768;
    p36_mem_info mem_oom = mem16;
    mem_oom.mem_available_bytes = 200ULL * mib; /* smaller than ctx + guard */
    CHECK(p36_mem_build_plan(&in, &mem_oom, &plan, err, sizeof(err)), "build OOM plan");
    CHECK(plan.verdict == P36_MEM_VERDICT_LIKELY_OOM, "200 MiB avail -> LIKELY OOM");
    CHECK(plan.max_safe_ctx == 0u, "max_safe_ctx == 0 when fixed > avail");

    /* TIGHT: leave exactly guard + 100 MiB (< guard + 512 MiB headroom) */
    p36_mem_info mem_tight = mem16;
    mem_tight.mem_available_bytes = plan_f16.per_slot_ctx.total_bytes + 14ULL * mib + 256ULL * mib + 100ULL * mib;
    in.cache_type_k = P36_MEM_KV_F16;
    in.cache_type_v = P36_MEM_KV_F16;
    CHECK(p36_mem_build_plan(&in, &mem_tight, &plan, err, sizeof(err)), "build TIGHT plan");
    CHECK(plan.verdict == P36_MEM_VERDICT_TIGHT, "remaining inside safety headroom -> TIGHT");

    /* Print plan smoke check */
    FILE *tfp = tmpfile();
    CHECK(tfp != NULL, "tmpfile for print_plan");
    if (tfp) {
        p36_mem_print_plan(tfp, &in, &plan);
        fflush(tfp);
        long len = ftell(tfp);
        CHECK(len > 200, "print_plan emitted non-trivial output");
        fclose(tfp);
    }

    /* 4. Synthetic GGUF file with general.architecture = inkling2_loop */
    char p_gguf[320];
    snprintf(p_gguf, sizeof(p_gguf), "%s/model.gguf", tmpdir);
    FILE *gfp = fopen(p_gguf, "wb");
    CHECK(gfp != NULL, "open synthetic gguf");
    if (gfp) {
        const char *k = "general.architecture";
        const char *v = "inkling2_loop";
        write_le32(gfp, 0x46554747u); /* GGUF */
        write_le32(gfp, 3u);
        write_le64(gfp, 0u);          /* n_tensors */
        write_le64(gfp, 1u);          /* n_kv */
        write_le64(gfp, strlen(k));
        fwrite(k, 1, strlen(k), gfp);
        write_le32(gfp, 8u);          /* string */
        write_le64(gfp, strlen(v));
        fwrite(v, 1, strlen(v), gfp);
        /* Pad to exactly 2 MiB */
        fseek(gfp, (long)(2 * mib - 1), SEEK_SET);
        fputc(0, gfp);
        fclose(gfp);
    }
    in.model_path = p_gguf;
    in.cache_type_k = P36_MEM_KV_Q8_0;
    in.cache_type_v = P36_MEM_KV_Q4_0;
    CHECK(p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "build GGUF plan");
    CHECK(plan.model.kind == P36_MEM_MODEL_GGUF, "detected GGUF file");
    CHECK(plan.model.arch == P36_MEM_ARCH_INKLING2, "detected inkling2_loop arch from GGUF");
    CHECK(plan.model.gpu_weight_bytes == 2ULL * mib, "GGUF weight bytes == file size");
    CHECK(plan.model.host_ple_bytes == 0, "GGUF has 0 PLE bytes");

    /* 5. Nonexistent path fails cleanly */
    in.model_path = "/nonexistent/p36_does_not_exist_model.gguf";
    CHECK(!p36_mem_build_plan(&in, &mem16, &plan, err, sizeof(err)), "nonexistent model fails");
    CHECK(err[0] != '\0', "nonexistent model sets error string");

    /* Cleanup temp files */
    unlink(p_gguf);
    unlink(p_ple);
    unlink(p_mtp);
    unlink(p_head);
    unlink(p_exp);
    unlink(p_trunk);
    unlink(p_json);
    rmdir(bcqdir);
    rmdir(tmpdir);
}

int main(void) {
    test_meminfo_parsing();
    test_guard_threshold_and_routes();
    test_bcq_and_gguf_plan();
    if (g_fails) {
        fprintf(stderr, "test_memguard: %d/%d check(s) failed\n", g_fails, g_total);
        return 1;
    }
    printf("test_memguard: %d/%d checks ok\n", g_total, g_total);
    return 0;
}
