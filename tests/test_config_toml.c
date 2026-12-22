/* Unit tests for src/p36_config.h (CPU-only, zero GPU/engine deps). */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_config.h"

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

static bool write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(text);
    bool ok = fwrite(text, 1, n, fp) == n;
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static void check_toml_err(const char *path, const char *profile, const char *content,
                           const char *expected_substr1, const char *expected_substr2,
                           const char *label) {
    CHECK(write_text(path, content), label);
    p36_config_data cfg = {0};
    char err[512] = {0};
    bool ok = p36_config_load_file(path, profile, &cfg, err, sizeof(err));
    CHECK(!ok, label);
    if (expected_substr1) {
        if (!strstr(err, expected_substr1)) {
            fprintf(stderr, "  err was: '%s' (expected '%s')\n", err, expected_substr1);
        }
        CHECK(strstr(err, expected_substr1) != NULL, label);
    }
    if (expected_substr2) {
        if (!strstr(err, expected_substr2)) {
            fprintf(stderr, "  err was: '%s' (expected '%s')\n", err, expected_substr2);
        }
        CHECK(strstr(err, expected_substr2) != NULL, label);
    }
    p36_config_free(&cfg);
}

static void test_valid_inheritance_and_types(const char *tmpdir) {
    char cfg_path[384];
    snprintf(cfg_path, sizeof(cfg_path), "%s/valid.toml", tmpdir);

    const char *toml =
        "# Top comment\r\n"
        "\r\n"
        "[default]\r\n"
        "model = \"models/base.gguf\"\r\n"
        "host = \"0.0.0.0\"\r\n"
        "port = 8080 # inline comment\r\n"
        "ctx = 32_768\r\n"
        "cache_type_k = \"q8_0\"\r\n"
        "cache_type_v = 'q4_0'\r\n"
        "prefill_chunk = 512\r\n"
        "batched_session = 2\r\n"
        "mtp_draft = 3\r\n"
        "mtp_margin = 2.5\r\n"
        "vision = \"vis/mmproj.gguf\"\r\n"
        "mtp = \"mtp/head.gguf\"\r\n"
        "chat_template = \"tmpl/chat.jinja\"\r\n"
        "kv_disk_dir = \"kv\"\r\n"
        "kv_disk_space_mb = 4096\r\n"
        "kv_system_checkpoint = true\r\n"
        "mem_guard_mib = 512\r\n"
        "ram_kv_pool_mib = 1024\r\n"
        "exit_on_device_loss = true\r\n"
        "cors = true\r\n"
        "cors_origin = \"http://localhost:3000,https://app.example.com\"\r\n"
        "api_key_file = \"keys.txt\"\r\n"
        "metrics = true\r\n"
        "slots = false\r\n"
        "warm_weights = true\r\n"
        "ssd_streaming = false\r\n"
        "threads = 6\r\n"
        "temp = 1\r\n"
        "top_k = 20\r\n"
        "top_p = 0.95\r\n"
        "min_p = 0.05\r\n"
        "repeat_penalty = 1.1\r\n"
        "alias = \"qwen-base,ignored\"\r\n"
        "models_dir = \"catalog\"\r\n"
        "vision_dir = \"clip\"\r\n"
        "trace = \"logs/trace.txt\"\r\n"
        "auto = false\r\n"
        "\r\n"
        "[profile.fast]\r\n"
        "port = 9090\r\n"
        "ctx = \"auto\"\r\n"
        "auto = true\r\n"
        "ssd_streaming = true\r\n"
        "slots = true\r\n"
        "mtp_margin = 4\r\n"
        "alias = \"qwen-fast\"\r\n"
        "mmproj = \"vis/fast-mm.gguf\"\r\n";

    CHECK(write_text(cfg_path, toml), "write valid.toml");

    /* Load [default] without --profile */
    p36_config_data def = {0};
    char err[512] = {0};
    CHECK(p36_config_load_file(cfg_path, NULL, &def, err, sizeof(err)), "load [default]");
    CHECK(def.has_host && !strcmp(def.host, "0.0.0.0"), "default host");
    CHECK(def.has_port && def.port == 8080, "default port");
    CHECK(def.has_ctx && !def.ctx_auto && def.ctx_size == 32768, "default ctx 32_768");
    CHECK(def.has_cache_type_k && !strcmp(def.cache_type_k, "q8_0"), "default ctk");
    CHECK(def.has_cache_type_v && !strcmp(def.cache_type_v, "q4_0"), "default ctv");
    CHECK(def.has_prefill_chunk && def.prefill_chunk == 512u, "default prefill_chunk");
    CHECK(def.has_batched_session && def.batched_session == 2, "default batched_session");
    CHECK(def.has_mtp_draft && def.mtp_draft == 3, "default mtp_draft");
    CHECK(def.has_mtp_margin && def.mtp_margin == 2.5f, "default mtp_margin");
    CHECK(def.has_kv_disk_space_mb && def.kv_disk_space_mb == 4096u, "default kv_disk_space_mb");
    CHECK(def.has_kv_system_checkpoint && def.kv_system_checkpoint, "default kv_system_checkpoint");
    CHECK(def.has_mem_guard_mib && def.mem_guard_mib == 512, "default mem_guard_mib");
    CHECK(def.has_ram_kv_pool_mib && def.ram_kv_pool_mib == 1024, "default ram_kv_pool_mib");
    CHECK(def.has_exit_on_device_loss && def.exit_on_device_loss, "default exit_on_device_loss");
    CHECK(def.has_cors && def.cors, "default cors");
    CHECK(def.has_cors_origin && !strcmp(def.cors_origin, "http://localhost:3000,https://app.example.com"), "default cors_origin");
    CHECK(def.has_metrics && def.metrics, "default metrics");
    CHECK(def.has_slots && !def.slots, "default slots=false");
    CHECK(def.has_warm_weights && def.warm_weights, "default warm_weights");
    CHECK(def.has_ssd_streaming && !def.ssd_streaming, "default ssd_streaming=false");
    CHECK(def.has_threads && def.threads == 6, "default threads");
    CHECK(def.has_temp && def.temp == 1.0f, "default temp integer -> float");
    CHECK(def.has_top_k && def.top_k == 20, "default top_k");
    CHECK(def.has_top_p && def.top_p > 0.94f && def.top_p < 0.96f, "default top_p");
    CHECK(def.has_min_p && def.min_p > 0.049f && def.min_p < 0.051f, "default min_p");
    CHECK(def.has_repeat_penalty && def.repeat_penalty > 1.09f && def.repeat_penalty < 1.11f, "default repeat_penalty");
    CHECK(def.has_alias && !strcmp(def.alias, "qwen-base,ignored"), "default alias");
    CHECK(def.has_auto && !def.auto_plan, "default auto=false");
    p36_config_free(&def);

    /* Load [profile.fast] inheriting [default] */
    p36_config_data fast = {0};
    CHECK(p36_config_load_file(cfg_path, "fast", &fast, err, sizeof(err)), "load [profile.fast]");
    CHECK(fast.has_host && !strcmp(fast.host, "0.0.0.0"), "inherited host");
    CHECK(fast.has_port && fast.port == 9090, "profile overrides port");
    CHECK(fast.has_ctx && fast.ctx_auto, "profile overrides ctx=auto");
    CHECK(fast.has_ssd_streaming && fast.ssd_streaming, "profile overrides ssd_streaming");
    CHECK(fast.has_slots && fast.slots, "profile overrides slots");
    CHECK(fast.has_mtp_margin && fast.mtp_margin == 4.0f, "profile overrides mtp_margin");
    CHECK(fast.has_alias && !strcmp(fast.alias, "qwen-fast"), "profile overrides alias");
    CHECK(fast.has_auto && fast.auto_plan, "profile overrides auto=true");
    CHECK(fast.has_kv_disk_space_mb && fast.kv_disk_space_mb == 4096u, "inherited kv_disk_space_mb");
    CHECK(fast.has_ram_kv_pool_mib && fast.ram_kv_pool_mib == 1024, "inherited ram_kv_pool_mib");
    char exp_vis[512];
    snprintf(exp_vis, sizeof(exp_vis), "%s/vis/fast-mm.gguf", tmpdir);
    CHECK(fast.has_vision && !strcmp(fast.vision, exp_vis), "mmproj overrides vision relative to toml dir");
    p36_config_free(&fast);
}

static void test_relative_paths_not_cwd(const char *tmpdir) {
    char subdir[320], cfg_path[384], old_cwd[512];
    snprintf(subdir, sizeof(subdir), "%s/nested/cfgdir", tmpdir);
    char parent[320];
    snprintf(parent, sizeof(parent), "%s/nested", tmpdir);
    CHECK(mkdir(parent, 0755) == 0, "mkdir nested");
    CHECK(mkdir(subdir, 0755) == 0, "mkdir cfgdir");
    snprintf(cfg_path, sizeof(cfg_path), "%s/preonstar.toml", subdir);

    CHECK(getcwd(old_cwd, sizeof(old_cwd)) != NULL, "save cwd");
    CHECK(chdir("/tmp") == 0, "chdir /tmp to prove resolution uses TOML dir not CWD");

    const char *old_home = getenv("HOME");
    char *saved_home = old_home ? p36_cfg_strdup(old_home) : NULL;
    setenv("HOME", "/tmp/fake-home-p36", 1);

    const char *toml =
        "[default]\n"
        "model = \"./m.gguf\"\n"
        "vision = \"vis/v.gguf\"\n"
        "mtp = \"/opt/abs/mtp.gguf\"\n"
        "chat_template = \"~/templates/qwen.jinja\"\n"
        "kv_disk_dir = \"../kv-store\"\n"
        "api_key_file = \"secrets/keys.txt\"\n"
        "models_dir = \"cat\"\n"
        "vision_dir = \"vcat\"\n"
        "trace = \"trace.log\"\n"
        "\n"
        "[profile.builtin_tmpl]\n"
        "chat_template = \"default\"\n";
    CHECK(write_text(cfg_path, toml), "write path test toml");

    p36_config_data cfg = {0};
    char err[512] = {0};
    CHECK(p36_config_load_file(cfg_path, NULL, &cfg, err, sizeof(err)), "load path test");

    char exp[512];
    snprintf(exp, sizeof(exp), "%s/m.gguf", subdir);
    CHECK(cfg.has_model && !strcmp(cfg.model, exp), "model resolved relative to TOML dir");
    snprintf(exp, sizeof(exp), "%s/vis/v.gguf", subdir);
    CHECK(cfg.has_vision && !strcmp(cfg.vision, exp), "vision resolved relative to TOML dir");
    CHECK(cfg.has_mtp && !strcmp(cfg.mtp, "/opt/abs/mtp.gguf"), "absolute mtp path unchanged");
    CHECK(cfg.has_chat_template && !strcmp(cfg.chat_template, "/tmp/fake-home-p36/templates/qwen.jinja"),
          "~/ chat_template expanded using HOME");
    snprintf(exp, sizeof(exp), "%s/../kv-store", subdir);
    CHECK(cfg.has_kv_disk_dir && !strcmp(cfg.kv_disk_dir, exp), "kv_disk_dir resolved relative to TOML dir");
    snprintf(exp, sizeof(exp), "%s/secrets/keys.txt", subdir);
    CHECK(cfg.has_api_key_file && !strcmp(cfg.api_key_file, exp), "api_key_file resolved relative to TOML dir");
    snprintf(exp, sizeof(exp), "%s/cat", subdir);
    CHECK(cfg.has_models_dir && !strcmp(cfg.models_dir, exp), "models_dir resolved relative to TOML dir");
    snprintf(exp, sizeof(exp), "%s/vcat", subdir);
    CHECK(cfg.has_vision_dir && !strcmp(cfg.vision_dir, exp), "vision_dir resolved relative to TOML dir");
    snprintf(exp, sizeof(exp), "%s/trace.log", subdir);
    CHECK(cfg.has_trace && !strcmp(cfg.trace, exp), "trace resolved relative to TOML dir");
    p36_config_free(&cfg);

    /* Keyword chat_template = "default" stays literal */
    CHECK(p36_config_load_file(cfg_path, "builtin_tmpl", &cfg, err, sizeof(err)), "load builtin_tmpl profile");
    CHECK(cfg.has_chat_template && !strcmp(cfg.chat_template, "default"), "chat_template keyword preserved");
    p36_config_free(&cfg);

    if (saved_home) {
        setenv("HOME", saved_home, 1);
        free(saved_home);
    } else {
        unsetenv("HOME");
    }
    CHECK(chdir(old_cwd) == 0, "restore cwd");
}

static void test_precedence_cli_env_toml_defaults(const char *tmpdir) {
    char cfg_path[384];
    snprintf(cfg_path, sizeof(cfg_path), "%s/prec.toml", tmpdir);
    const char *toml =
        "[default]\n"
        "port = 8100\n"
        "mem_guard_mib = 128\n"
        "threads = 2\n"
        "prefill_chunk = 256\n"
        "chat_template = \"toml.jinja\"\n";
    CHECK(write_text(cfg_path, toml), "write prec.toml");

    p36_config_data toml_cfg = {0};
    char err[512] = {0};
    CHECK(p36_config_load_file(cfg_path, NULL, &toml_cfg, err, sizeof(err)), "load prec.toml");

    unsetenv("P36_MEM_GUARD_MIB");
    unsetenv("P36_THREADS");
    unsetenv("P36_VK_PREFILL_CHUNK");
    unsetenv("P36_CHAT_TEMPLATE");

    /* 1. Defaults when neither CLI, env, nor TOML sets them */
    p36_config_data out = {0};
    p36_config_resolve(&out, NULL, NULL, false);
    CHECK(out.port == 8000 && out.mem_guard_mib == 256 && out.slots == true, "built-in defaults");

    /* 2. TOML overrides defaults */
    p36_config_resolve(&out, NULL, &toml_cfg, false);
    CHECK(out.port == 8100, "TOML overrides default port");
    CHECK(out.mem_guard_mib == 128, "TOML overrides default mem_guard_mib");
    CHECK(out.threads == 2, "TOML sets threads");
    CHECK(out.prefill_chunk == 256u, "TOML sets prefill_chunk");
    char exp_ct[512];
    snprintf(exp_ct, sizeof(exp_ct), "%s/toml.jinja", tmpdir);
    CHECK(out.chat_template && !strcmp(out.chat_template, exp_ct), "TOML sets chat_template");

    /* 3. Env vars override TOML & defaults */
    setenv("P36_MEM_GUARD_MIB", "512", 1);
    setenv("P36_THREADS", "4", 1);
    setenv("P36_VK_PREFILL_CHUNK", "1024", 1);
    setenv("P36_CHAT_TEMPLATE", "/env/chat.jinja", 1);

    p36_config_resolve(&out, NULL, &toml_cfg, false);
    CHECK(out.mem_guard_mib == 512, "P36_MEM_GUARD_MIB overrides TOML");
    CHECK(out.threads == 4, "P36_THREADS overrides TOML");
    CHECK(out.prefill_chunk == 1024u, "P36_VK_PREFILL_CHUNK overrides TOML");
    CHECK(out.chat_template && !strcmp(out.chat_template, "/env/chat.jinja"), "P36_CHAT_TEMPLATE overrides TOML");
    CHECK(out.port == 8100, "non-env TOML value preserved");

    /* 4. Explicit CLI overrides env, TOML, and defaults */
    p36_config_data cli = {0};
    cli.has_port = true; cli.port = 9999;
    cli.has_mem_guard_mib = true; cli.mem_guard_mib = 0;
    cli.has_threads = true; cli.threads = 12;
    cli.has_prefill_chunk = true; cli.prefill_chunk = 64;
    cli.has_chat_template = true; cli.chat_template = "/cli/chat.jinja";

    p36_config_resolve(&out, &cli, &toml_cfg, false);
    CHECK(out.port == 9999, "CLI overrides TOML port");
    CHECK(out.mem_guard_mib == 0, "CLI overrides env mem_guard_mib");
    CHECK(out.threads == 12, "CLI overrides env threads");
    CHECK(out.prefill_chunk == 64u, "CLI overrides env prefill_chunk");
    CHECK(out.chat_template && !strcmp(out.chat_template, "/cli/chat.jinja"), "CLI overrides env chat_template");

    unsetenv("P36_MEM_GUARD_MIB");
    unsetenv("P36_THREADS");
    unsetenv("P36_VK_PREFILL_CHUNK");
    unsetenv("P36_CHAT_TEMPLATE");
    p36_config_free(&out);
    p36_config_free(&toml_cfg);
}

static void test_loud_errors(const char *tmpdir) {
    char cfg_path[384];
    snprintf(cfg_path, sizeof(cfg_path), "%s/bad.toml", tmpdir);

    /* Unreadable file & directory */
    {
        p36_config_data cfg = {0};
        char err[512] = {0};
        char missing[384];
        snprintf(missing, sizeof(missing), "%s/does-not-exist.toml", tmpdir);
        CHECK(!p36_config_load_file(missing, NULL, &cfg, err, sizeof(err)), "missing file fails");
        CHECK(strstr(err, "cannot open") != NULL, "missing file error message");
        CHECK(!p36_config_load_file(tmpdir, NULL, &cfg, err, sizeof(err)), "directory fails");
        CHECK(strstr(err, "directory") != NULL, "directory error message");
    }

    /* Unknown key with line number */
    check_toml_err(cfg_path, NULL, "[default]\nport = 8000\nfrobnicate = 1\n",
                   ":3:", "unknown key", "unknown key reports line 3");

    /* Broken inactive profile is still rejected */
    check_toml_err(cfg_path, "good", "[profile.good]\nport = 8001\n[profile.bad]\nnope = true\n",
                   ":4:", "unknown key", "inactive profile still validated");

    /* Duplicate key */
    check_toml_err(cfg_path, NULL, "[default]\nport = 8000\nport = 8001\n",
                   ":3:", "duplicate key", "duplicate key reports line 3");
    check_toml_err(cfg_path, NULL, "[default]\nvision = \"a.gguf\"\nmmproj = \"b.gguf\"\n",
                   ":3:", "duplicate key", "vision+mmproj in same section rejected");

    /* Duplicate / unknown / nested / array-of-tables sections */
    check_toml_err(cfg_path, NULL, "[default]\n[default]\n",
                   ":2:", "duplicate section", "duplicate [default]");
    check_toml_err(cfg_path, NULL, "[profile.a]\n[profile.a]\n",
                   ":2:", "duplicate section", "duplicate [profile.a]");
    check_toml_err(cfg_path, NULL, "[server]\nport = 8000\n",
                   ":1:", "unknown section", "unknown section [server]");
    check_toml_err(cfg_path, NULL, "[profile.a.b]\nport = 8000\n",
                   ":1:", "nested tables", "nested [profile.a.b]");
    check_toml_err(cfg_path, NULL, "[a.b]\nport = 8000\n",
                   ":1:", "nested tables", "nested [a.b]");
    check_toml_err(cfg_path, NULL, "[[profile]]\nport = 8000\n",
                   ":1:", "arrays of tables", "array of tables [[profile]]");
    check_toml_err(cfg_path, NULL, "[default]\na.b = 1\n",
                   ":2:", "nested", "dotted key a.b");
    check_toml_err(cfg_path, NULL, "port = 8000\n",
                   ":1:", "outside section", "key outside section");

    /* Type & range mismatches */
    check_toml_err(cfg_path, NULL, "[default]\nctx = \"huge\"\n",
                   ":2:", "ctx", "ctx=\"huge\" rejected");
    check_toml_err(cfg_path, NULL, "[default]\nctx = 0\n",
                   ":2:", "out of range", "ctx=0 rejected");
    check_toml_err(cfg_path, NULL, "[default]\nctx = 2000000\n",
                   ":2:", "out of range", "ctx>max rejected");
    check_toml_err(cfg_path, NULL, "[default]\nport = \"8000\"\n",
                   ":2:", "integer", "port string rejected");
    check_toml_err(cfg_path, NULL, "[default]\nport = 8000.5\n",
                   ":2:", "integer", "port float rejected");
    check_toml_err(cfg_path, NULL, "[default]\nport = 70000\n",
                   ":2:", "out of range", "port>65535 rejected");
    check_toml_err(cfg_path, NULL, "[default]\ncors = \"true\"\n",
                   ":2:", "boolean", "cors string rejected");
    check_toml_err(cfg_path, NULL, "[default]\ncors = 1\n",
                   ":2:", "boolean", "cors int rejected");
    check_toml_err(cfg_path, NULL, "[default]\nauto = \"yes\"\n",
                   ":2:", "boolean", "auto string rejected");
    check_toml_err(cfg_path, NULL, "[default]\ntemp = \"warm\"\n",
                   ":2:", "number", "temp string rejected");
    check_toml_err(cfg_path, NULL, "[default]\nrepeat_penalty = 0.1\n",
                   ":2:", "out of range", "repeat_penalty<0.5 rejected");
    check_toml_err(cfg_path, NULL, "[default]\ncache_type_k = \"fp8\"\n",
                   ":2:", "invalid value", "invalid cache_type_k rejected");

    /* Malformed quotes, escapes, multiline strings, trailing garbage, inline arrays */
    check_toml_err(cfg_path, NULL, "[default]\nhost = \"unterminated\n",
                   ":2:", "unterminated", "unterminated quote");
    check_toml_err(cfg_path, NULL, "[default]\nhost = \"bad\\q\"\n",
                   ":2:", "escape", "invalid escape");
    check_toml_err(cfg_path, NULL, "[default]\nmodel = \"\"\"a.gguf\"\"\"\n",
                   ":2:", "multiline", "multiline basic string rejected");
    check_toml_err(cfg_path, NULL, "[default]\nmodel = '''a.gguf'''\n",
                   ":2:", "multiline", "multiline literal string rejected");
    check_toml_err(cfg_path, NULL, "[default]\nmodel = [\"a.gguf\"]\n",
                   ":2:", "arrays", "inline array rejected");
    check_toml_err(cfg_path, NULL, "[default]\nport = 8000 extra\n",
                   ":2:", "trailing", "trailing garbage rejected");
    check_toml_err(cfg_path, NULL, "[default]\nport\n",
                   ":2:", "'='", "missing '=' rejected");

    /* Missing profile name */
    check_toml_err(cfg_path, "missing", "[default]\nport = 8000\n",
                   "missing", "not found", "missing profile name fails");
    check_toml_err(cfg_path, "", "[default]\nport = 8000\n",
                   "empty", NULL, "empty profile name fails");

    /* Oversized line (> 1024 bytes) */
    {
        char *big_line = (char *)malloc(1200);
        CHECK(big_line != NULL, "alloc big line");
        strcpy(big_line, "[default]\n# ");
        memset(big_line + strlen(big_line), 'x', 1050);
        big_line[strlen("[default]\n# ") + 1050] = '\n';
        big_line[strlen("[default]\n# ") + 1051] = '\0';
        check_toml_err(cfg_path, NULL, big_line, ":2:", "1024 byte limit", "oversized line fails");
        free(big_line);
    }

    /* Oversized file (> 64 KiB) */
    {
        size_t sz = P36_CONFIG_MAX_FILE_BYTES + 200u;
        char *big_file = (char *)malloc(sz + 1u);
        CHECK(big_file != NULL, "alloc big file");
        size_t pos = 0;
        pos += (size_t)snprintf(big_file + pos, sz - pos, "[default]\n");
        while (pos + 20 < sz) {
            pos += (size_t)snprintf(big_file + pos, sz - pos, "# padding line\n");
        }
        check_toml_err(cfg_path, NULL, big_file, ":1:", "65536 byte limit", "oversized file fails");
        free(big_file);
    }

    /* Too many sections (> 32) */
    {
        char many[4096];
        size_t pos = 0;
        pos += (size_t)snprintf(many + pos, sizeof(many) - pos, "[default]\n");
        for (int i = 0; i < 32; i++) {
            pos += (size_t)snprintf(many + pos, sizeof(many) - pos, "[profile.p%d]\n", i);
        }
        check_toml_err(cfg_path, NULL, many, "too many sections", "32", "33 sections rejected");
    }
}

int main(void) {
    char tmpdir[] = "/tmp/p36-config-test-XXXXXX";
    CHECK(mkdtemp(tmpdir) != NULL, "create temp dir");

    test_valid_inheritance_and_types(tmpdir);
    test_relative_paths_not_cwd(tmpdir);
    test_precedence_cli_env_toml_defaults(tmpdir);
    test_loud_errors(tmpdir);

    /* Cleanup temp files */
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmpdir);
    (void)system(cmd);

    printf("test_config_toml: %d/%d checks passed\n", g_total - g_fails, g_total);
    return g_fails ? 1 : 0;
}
