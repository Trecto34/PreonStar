/* Fuzz harness for HTTP request-line and header framing logic matching
 * src/server/server_16_generate_job.inc and src/server/server_17_read_http_request.inc. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <sys/types.h>

typedef struct {
    char method[8];
    char path[256];
    char query[256];
    char *body;
    size_t body_len;
    bool chunked;
    bool uri_too_long;
    char api_key[256];
} fuzz_http_request;

static ssize_t header_end(const char *p, size_t n) {
    for (size_t i = 1; i < n; i++) {
        if (p[i - 1] == '\n' && p[i] == '\n') return (ssize_t)(i + 1);
        if (i >= 3 && p[i - 3] == '\r' && p[i - 2] == '\n' &&
            p[i - 1] == '\r' && p[i] == '\n') return (ssize_t)(i + 1);
    }
    return -1;
}

static bool header_expects_continue(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (len >= 7 && strncasecmp(line, "Expect:", 7) == 0) {
            const char *v = line + 7;
            while (v < line + len && isspace((unsigned char)*v)) v++;
            if ((size_t)(line + len - v) >= 12 && strncasecmp(v, "100-continue", 12) == 0)
                return true;
        }
        if (p < end) p++;
    }
    return false;
}

static bool header_is_chunked(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len >= 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            for (size_t i = 18; i + 7 <= len; i++)
                if (strncasecmp(line + i, "chunked", 7) == 0) return true;
        }
        if (p < end) p++;
    }
    return false;
}

static void header_api_key(const char *h, size_t n, char *out, size_t outlen) {
    const char *p = h, *end = h + n;
    out[0] = '\0';
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        const char *v = NULL;
        if (len >= 21 && strncasecmp(line, "Authorization: Bearer", 21) == 0) v = line + 21;
        else if (len >= 10 && strncasecmp(line, "X-Api-Key:", 10) == 0) v = line + 10;
        if (v) {
            const char *lend = line + len;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            while (lend > v && (lend[-1] == ' ' || lend[-1] == '\t')) lend--;
            size_t vl = (size_t)(lend - v);
            if (vl < outlen) { memcpy(out, v, vl); out[vl] = '\0'; }
            return;
        }
        if (p < end) p++;
    }
}

static long content_length(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    bool found = false;
    long value = 0;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (len >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            const char *v = line + 15;
            const char *lend = line + len;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            while (lend > v && (lend[-1] == ' ' || lend[-1] == '\t')) lend--;
            if (v == lend) return -1;
            long parsed = 0;
            for (const char *c = v; c < lend; c++) {
                if (*c < '0' || *c > '9') return -1;
                if (parsed > (LONG_MAX - (*c - '0')) / 10) return -1;
                parsed = parsed * 10 + (*c - '0');
            }
            if (found && parsed != value) return -1;
            found = true;
            value = parsed;
        }
        if (p < end) p++;
    }
    return value;
}

static void parse_http_frame(const char *buf, size_t len) {
    fuzz_http_request r;
    memset(&r, 0, sizeof(r));

    ssize_t hend = header_end(buf, len);
    size_t hlen = hend > 0 ? (size_t)hend : len;

    (void)header_expects_continue(buf, hlen);
    r.chunked = header_is_chunked(buf, hlen);
    header_api_key(buf, hlen, r.api_key, sizeof(r.api_key));
    (void)content_length(buf, hlen);

    if (hend <= 0) return;

    size_t line_len = 0;
    while (line_len < (size_t)hend && buf[line_len] != '\n') line_len++;
    if (line_len >= 512) {
        r.uri_too_long = true;
        return;
    }
    char line[512];
    memcpy(line, buf, line_len);
    line[line_len] = '\0';
    char raw_path[512];
    if (sscanf(line, "%7s %511s", r.method, raw_path) != 2) return;
    char *q = strchr(raw_path, '?');
    if (q) {
        snprintf(r.query, sizeof(r.query), "%s", q + 1);
        *q = '\0';
    }
    size_t plen = strlen(raw_path);
    if (plen >= sizeof(r.path)) {
        r.uri_too_long = true;
        return;
    }
    memcpy(r.path, raw_path, plen + 1);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    parse_http_frame((const char *)data, size);
    return 0;
}

#ifdef FUZZ_STANDALONE
static int run_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 1;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return 1;
    }
    rewind(fp);
    uint8_t *buf = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf) {
        fclose(fp);
        return 1;
    }
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf, (size_t)len);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) return 1;
        }
        return 0;
    }

    static const char *const seeds[] = {
        "",
        "\r\n\r\n",
        "\n\n",
        "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/chat/completions?foo=bar&baz=1 HTTP/1.1\r\n"
        "Authorization: Bearer sk-test-12345\t \r\n"
        "Content-Length: 42\r\n"
        "Expect: 100-continue\r\n\r\n{}",
        "POST /v1/messages HTTP/1.1\n"
        "X-Api-Key:   mykey  \n"
        "Transfer-Encoding: gzip, chunked\n"
        "Content-Length: 10\n"
        "Content-Length: 20\n\n",
        "POST / HTTP/1.1\r\nContent-Length: 9999999999999999999999999\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length:\r\n\r\n",
        "BADLINE_WITHOUT_PATH\r\n\r\n",
    };
    for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
        LLVMFuzzerTestOneInput((const uint8_t *)seeds[i], strlen(seeds[i]));
    }

    /* Oversized request line (>= 512 bytes) and oversized API key (>= 256 bytes). */
    char long_req[1024];
    memset(long_req, 'A', sizeof(long_req));
    memcpy(long_req, "GET /", 5);
    memcpy(long_req + 600, " HTTP/1.1\r\nAuthorization: Bearer ", 33);
    memcpy(long_req + 950, "\r\n\r\n", 4);
    LLVMFuzzerTestOneInput((const uint8_t *)long_req, 954);

    /* Embedded NUL inside header bytes. */
    const uint8_t nul_hdr[] = {
        'G', 'E', 'T', ' ', '/', 0, 'x', '\n', 'X', '-', 'A', 'p', 'i', '-', 'K', 'e', 'y', ':', 'k', '\n', '\n'
    };
    LLVMFuzzerTestOneInput(nul_hdr, sizeof(nul_hdr));

    puts("fuzz_http_header: smoke ok");
    return 0;
}
#endif
