#ifndef P36_CLI_ARGS_H
#define P36_CLI_ARGS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int p36_cli_token_is_option(const char *arg) {
    if (!arg || arg[0] != '-' || !arg[1]) return 0;
    /* Preserve negative numeric values used by penalties and steering. */
    return !((arg[1] >= '0' && arg[1] <= '9') || arg[1] == '.');
}

static inline int p36_cli_reject_option_arguments(int argc, char **argv,
                                                  const char *program) {
    for (int i = 1; i < argc; i++) {
        if (p36_cli_token_is_option(argv[i])) {
            fprintf(stderr, "%s: unknown option: %s\n", program, argv[i]);
            return 2;
        }
    }
    return 0;
}

static inline int p36_cli_require_no_arguments(int argc, char **argv,
                                               const char *program) {
    if (argc <= 1) return 0;
    if (p36_cli_token_is_option(argv[1]))
        fprintf(stderr, "%s: unknown option: %s\n", program, argv[1]);
    else
        fprintf(stderr, "%s: unexpected argument: %s\n", program, argv[1]);
    return 2;
}

/*
 * Expand GNU-style --option=value arguments before the existing, deliberately
 * small parsers inspect argv.  Keeping this here gives every executable the
 * same spelling behavior without replacing its option table or positional
 * argument rules.
 *
 * The allocation intentionally lives for the process lifetime.  Configuration
 * structs retain pointers into argv, so freeing it immediately after parsing
 * would make those pointers unsafe.
 */
static inline void p36_cli_expand_long_equals(int *argc, char ***argv,
                                              const char *program) {
    int old_argc = *argc;
    char **old_argv = *argv;
    char **expanded = calloc((size_t)old_argc * 2u + 1u, sizeof(*expanded));
    int out = 0;

    if (!expanded) {
        fprintf(stderr, "%s: out of memory while parsing options\n", program);
        exit(2);
    }

    for (int i = 0; i < old_argc; i++) {
        const char *arg = old_argv[i];
        const char *equal = NULL;
        if (i > 0 && arg && arg[0] == '-' && arg[1] == '-')
            equal = strchr(arg + 2, '=');
        if (!equal) {
            expanded[out++] = old_argv[i];
            continue;
        }
        if (equal == arg + 2) {
            fprintf(stderr, "%s: invalid option: %s\n", program, arg);
            exit(2);
        }
        if (!equal[1]) {
            fprintf(stderr, "%s: missing value for %.*s\n",
                    program, (int)(equal - arg), arg);
            exit(2);
        }

        size_t option_len = (size_t)(equal - arg);
        if ((option_len == strlen("--help") &&
             !strncmp(arg, "--help", option_len)) ||
            (option_len == strlen("--list") &&
             !strncmp(arg, "--list", option_len))) {
            fprintf(stderr, "%s: option does not take a value: %.*s\n",
                    program, (int)option_len, arg);
            exit(2);
        }

        char *option = malloc(option_len + 1u);
        if (!option) {
            fprintf(stderr, "%s: out of memory while parsing options\n", program);
            exit(2);
        }
        memcpy(option, arg, option_len);
        option[option_len] = '\0';
        expanded[out++] = option;
        expanded[out++] = (char *)(equal + 1);
    }

    expanded[out] = NULL;
    *argc = out;
    *argv = expanded;
}

/*
 * BasinKV long-context options.  Dense, full-KV processing stays the default
 * for every executable; these flags only set the P36_BASINKV_* environment
 * variables that the Inkling-2 core reads once at engine init, so each launch
 * can pick its own long-context policy (sparse-KV mode, NVMe pager, RAM budget,
 * block-sparse prefill threshold/top-k) locally on the command line.
 *
 * p36_cli_parse_basinkv_arg returns 1 when arg is a BasinKV option (advancing
 * *i past the value when the flag takes one) and 0 otherwise.  It exits with
 * status 2 on a malformed value.  Install it as one branch of the option
 * loop, e.g.:
 *     } else if (p36_cli_parse_basinkv_arg(arg, &i, argc, argv, "p36")) {
 *     } else if (...
 */
static inline int p36_cli_parse_basinkv_arg(const char *arg, int *i, int argc,
                                            char **argv, const char *program) {
    enum { BK_NONE, BK_INT, BK_FLOAT, BK_STR } kind;
    const char *env = NULL;
    const char *fixed = NULL;

    if (!strcmp(arg, "--basinkv"))              { env = "P36_BASINKV";             kind = BK_NONE; fixed = "1"; }
    else if (!strcmp(arg, "--basinkv-prefill")) { env = "P36_BASINKV_PREFILL";     kind = BK_NONE; fixed = "1"; }
    else if (!strcmp(arg, "--basinkv-nvme"))    { env = "P36_BASINKV_NVME";        kind = BK_NONE; fixed = "1"; }
    else if (!strcmp(arg, "--basinkv-stats"))   { env = "P36_BASINKV_STATS";       kind = BK_NONE; fixed = "1"; }
    else if (!strcmp(arg, "--basinkv-no-cofetch")) { env = "P36_BASINKV_COFETCH";  kind = BK_NONE; fixed = "0"; }
    else if (!strcmp(arg, "--basinkv-no-prefill")) { env = "P36_BASINKV_PREFILL"; kind = BK_NONE; fixed = "0"; }
    else if (!strcmp(arg, "--basinkv-head-fetch")) { env = "P36_BASINKV_HEAD_FETCH"; kind = BK_NONE; fixed = "1"; }
    else if (!strcmp(arg, "--basinkv-nvme-dir"))       { env = "P36_BASINKV_NVME_DIR";       kind = BK_STR; }
    else if (!strcmp(arg, "--basinkv-ram-mb"))         { env = "P36_BASINKV_RAM_MB";         kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-prefetch-cap"))   { env = "P36_BASINKV_PREFETCH_CAP";   kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-prefill-topk"))   { env = "P36_BASINKV_PREFILL_TOPK";   kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-pf-min-ctx"))     { env = "P36_BASINKV_PF_MIN_CTX";     kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-pf-dense-first")) { env = "P36_BASINKV_PF_DENSE_FIRST"; kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-sinks"))          { env = "P36_BASINKV_SINKS";          kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-resident"))       { env = "P36_BASINKV_RESIDENT";       kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-topk"))           { env = "P36_BASINKV_TOPK";           kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-sticky"))         { env = "P36_BASINKV_STICKY";         kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-min-ctx"))        { env = "P36_BASINKV_MIN_CTX";        kind = BK_INT; }
    else if (!strcmp(arg, "--basinkv-alpha"))          { env = "P36_BASINKV_ALPHA";          kind = BK_FLOAT; }
    else return 0;

    if (kind == BK_NONE) {
        setenv(env, fixed, 1);
        return 1;
    }
    if (*i + 1 >= argc) {
        fprintf(stderr, "%s: missing value for %s\n", program, arg);
        exit(2);
    }
    const char *val = argv[++(*i)];
    if (kind == BK_INT || kind == BK_FLOAT) {
        char *end = NULL;
        if (kind == BK_INT) (void)strtol(val, &end, 10);
        else (void)strtof(val, &end);
        if (!end || *end != '\0' || end == val) {
            fprintf(stderr, "%s: invalid value for %s: %s\n", program, arg, val);
            exit(2);
        }
    }
    setenv(env, val, 1);
    return 1;
}

#endif
