/* Fuzz harness for HTTP Transfer-Encoding: chunked framing and smuggling checks
 * matching src/server/server_17_read_http_request.inc. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <ctype.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/types.h>

#define FUZZ_MAX_BODY (64u * 1024u * 1024u)
#define FUZZ_MAX_CHUNK_LINE 256u
#define FUZZ_MAX_TRAILER_BYTES 8192u
#define FUZZ_MAX_TRAILER_LINES 64u

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} fuzz_buf;

static void fuzz_buf_append(fuzz_buf *b, const void *p, size_t n) {
    if (n == 0) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) {
            if (cap > SIZE_MAX / 2) abort();
            cap *= 2;
        }
        char *np = realloc(b->ptr, cap);
        if (!np) abort();
        b->ptr = np;
        b->cap = cap;
    }
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void fuzz_buf_free(fuzz_buf *b) {
    free(b->ptr);
    memset(b, 0, sizeof(*b));
}

static ssize_t fuzz_header_end(const char *p, size_t n) {
    for (size_t i = 1; i < n; i++) {
        if (p[i - 1] == '\n' && p[i] == '\n') return (ssize_t)(i + 1);
        if (i >= 3 && p[i - 3] == '\r' && p[i - 2] == '\n' &&
            p[i - 1] == '\r' && p[i] == '\n') return (ssize_t)(i + 1);
    }
    return -1;
}

static bool fuzz_ws_before_colon(const char *line, size_t len, const char *name) {
    size_t nlen = strlen(name);
    if (len <= nlen || strncasecmp(line, name, nlen) != 0) return false;
    size_t i = nlen;
    if (line[i] != ' ' && line[i] != '\t') return false;
    while (i < len && (line[i] == ' ' || line[i] == '\t')) i++;
    return i < len && line[i] == ':';
}

static int fuzz_inspect_headers(const char *h, size_t n, bool *is_chunked_out) {
    bool has_te = false;
    bool has_cl = false;
    bool te_malformed = false;
    bool te_unsupported = false;
    size_t te_count = 0;

    const char *p = h;
    const char *end = h + n;
    while (p < end && *p != '\n') p++;
    if (p < end) p++;

    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (p < end) p++;
        if (len == 0) break;

        if (memchr(line, '\0', len) != NULL) return 400;
        if (fuzz_ws_before_colon(line, len, "Transfer-Encoding") ||
            fuzz_ws_before_colon(line, len, "Content-Length")) {
            return 400;
        }
        if (len >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            has_cl = true;
        } else if (len >= 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            has_te = true;
            const char *v = line + 18;
            const char *lend = line + len;
            for (;;) {
                const char *comma = memchr(v, ',', (size_t)(lend - v));
                const char *seg_end = comma ? comma : lend;
                const char *ts = v;
                const char *te = seg_end;
                while (ts < te && (*ts == ' ' || *ts == '\t')) ts++;
                while (te > ts && (te[-1] == ' ' || te[-1] == '\t')) te--;
                if (ts == te) {
                    te_malformed = true;
                } else {
                    te_count++;
                    size_t tlen = (size_t)(te - ts);
                    if (tlen != 7 || strncasecmp(ts, "chunked", 7) != 0 || te_count > 1) {
                        te_unsupported = true;
                    }
                }
                if (!comma) break;
                v = comma + 1;
            }
        }
    }

    if (has_te && has_cl) return 400;
    if (has_te) {
        if (te_malformed) return 400;
        if (te_unsupported || te_count != 1) return 501;
        *is_chunked_out = true;
        return 200;
    }
    *is_chunked_out = false;
    return 200;
}

static int fuzz_read_crlf_line(const char *src, size_t len, size_t *pos,
                               size_t max_line_bytes, const char **line_out,
                               size_t *line_len_out) {
    size_t start = *pos;
    for (size_t i = start; i < len; i++) {
        char c = src[i];
        if (c == '\0') return 400;
        if (c == '\n') {
            if (i == start || src[i - 1] != '\r') return 400;
            size_t llen = (i - 1) - start;
            if (llen > max_line_bytes) return 400;
            *line_out = src + start;
            *line_len_out = llen;
            *pos = i + 1;
            return 200;
        }
        if ((i - start) > max_line_bytes) return 400;
    }
    return 400;
}

static int fuzz_parse_chunk_size(const char *line, size_t line_len, uint64_t *size_out) {
    if (line_len == 0) return 400;
    uint64_t size = 0;
    size_t k = 0;
    while (k < line_len) {
        unsigned char c = (unsigned char)line[k];
        uint64_t d;
        if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
        else break;
        if (size > (UINT64_MAX - d) / 16u) return 400;
        size = size * 16u + d;
        k++;
    }
    if (k == 0) return 400;
    if (k < line_len) {
        while (k < line_len && (line[k] == ' ' || line[k] == '\t')) k++;
        if (k >= line_len || line[k] != ';') return 400;
        for (size_t j = k + 1; j < line_len; j++) {
            unsigned char c = (unsigned char)line[j];
            if ((c < 0x20 && c != '\t') || c == 0x7f) return 400;
        }
    }
    *size_out = size;
    return 200;
}

static int fuzz_decode_chunked_body(const char *src, size_t len, size_t max_body,
                                    char **out_body, size_t *out_len) {
    fuzz_buf decoded = {0};
    size_t pos = 0;

    for (;;) {
        const char *line = NULL;
        size_t line_len = 0;
        int rc = fuzz_read_crlf_line(src, len, &pos, FUZZ_MAX_CHUNK_LINE, &line, &line_len);
        if (rc != 200) {
            fuzz_buf_free(&decoded);
            return rc;
        }
        uint64_t chunk_size = 0;
        rc = fuzz_parse_chunk_size(line, line_len, &chunk_size);
        if (rc != 200) {
            fuzz_buf_free(&decoded);
            return rc;
        }

        if (chunk_size == 0) {
            size_t trailer_bytes = 0;
            size_t trailer_lines = 0;
            for (;;) {
                const char *tline = NULL;
                size_t tline_len = 0;
                rc = fuzz_read_crlf_line(src, len, &pos,
                                         FUZZ_MAX_TRAILER_BYTES - trailer_bytes,
                                         &tline, &tline_len);
                if (rc != 200) {
                    fuzz_buf_free(&decoded);
                    return rc;
                }
                if (tline_len == 0) break;
                trailer_lines++;
                trailer_bytes += tline_len + 2;
                if (trailer_lines > FUZZ_MAX_TRAILER_LINES ||
                    trailer_bytes > FUZZ_MAX_TRAILER_BYTES) {
                    fuzz_buf_free(&decoded);
                    return 400;
                }
                if (!memchr(tline, ':', tline_len) ||
                    fuzz_ws_before_colon(tline, tline_len, "Transfer-Encoding") ||
                    fuzz_ws_before_colon(tline, tline_len, "Content-Length") ||
                    (tline_len >= 18 && strncasecmp(tline, "Transfer-Encoding:", 18) == 0) ||
                    (tline_len >= 15 && strncasecmp(tline, "Content-Length:", 15) == 0)) {
                    fuzz_buf_free(&decoded);
                    return 400;
                }
                for (size_t j = 0; j < tline_len; j++) {
                    unsigned char c = (unsigned char)tline[j];
                    if ((c < 0x20 && c != '\t') || c == 0x7f) {
                        fuzz_buf_free(&decoded);
                        return 400;
                    }
                }
            }
            if (pos < len) {
                fuzz_buf_free(&decoded);
                return 400;
            }
            break;
        }

        if (chunk_size > (uint64_t)(max_body - decoded.len)) {
            fuzz_buf_free(&decoded);
            return 413;
        }
        size_t need = (size_t)chunk_size;
        if (len - pos < need + 2) {
            fuzz_buf_free(&decoded);
            return 400;
        }
        fuzz_buf_append(&decoded, src + pos, need);
        pos += need;
        if (src[pos] != '\r' || src[pos + 1] != '\n') {
            fuzz_buf_free(&decoded);
            return 400;
        }
        pos += 2;
    }

    if (out_len) *out_len = decoded.len;
    if (out_body) {
        *out_body = decoded.ptr ? decoded.ptr : strdup("");
    } else {
        fuzz_buf_free(&decoded);
    }
    return 200;
}

static int fuzz_parse_http_chunked_request(const char *data, size_t size,
                                           char **out_body, size_t *out_len) {
    ssize_t hend = fuzz_header_end(data, size);
    if (hend <= 0) return 400;
    bool is_chunked = false;
    int rc = fuzz_inspect_headers(data, (size_t)hend, &is_chunked);
    if (rc != 200) return rc;
    if (!is_chunked) return 200;
    return fuzz_decode_chunked_body(data + hend, size - (size_t)hend,
                                    FUZZ_MAX_BODY, out_body, out_len);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char *body = NULL;
    size_t body_len = 0;
    (void)fuzz_parse_http_chunked_request((const char *)data, size, &body, &body_len);
    free(body);
    body = NULL;
    (void)fuzz_decode_chunked_body((const char *)data, size, FUZZ_MAX_BODY, &body, &body_len);
    free(body);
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

    struct {
        const char *req;
        int want_rc;
        const char *want_body;
    } cases[] = {
        /* TE + CL smuggling -> 400 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n5\r\nhello\r\n0\r\n\r\n", 400, NULL},
        /* Unsupported / stacked Transfer-Encoding -> 501 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n", 501, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n0\r\n\r\n", 501, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 501, NULL},
        /* Huge hex size overflow -> 400; > 64 MiB -> 413 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nfffffffffffffffff\r\n\r\n", 400, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4000001\r\nhello\r\n0\r\n\r\n", 413, NULL},
        /* Invalid chunk-size syntax -> 400 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n", 400, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\nhello\r\n0\r\n\r\n", 400, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0x5\r\nhello\r\n0\r\n\r\n", 400, NULL},
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n", 400, NULL},
        /* Trailing bytes after 0\r\n\r\n -> 400 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\nGET /smuggled HTTP/1.1\r\n\r\n", 400, NULL},
        /* Truncated chunk -> 400 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel", 400, NULL},
        /* Valid multi-chunk with extension + trailer -> 200 */
        {"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n1;ext=1\r\n \r\n5\r\nworld\r\n0\r\nX-Check: 1\r\n\r\n", 200, "hello world"},
        /* Valid empty body 0\r\n\r\n -> 200 */
        {"GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 200, ""},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char *body = NULL;
        size_t body_len = 0;
        int rc = fuzz_parse_http_chunked_request(cases[i].req, strlen(cases[i].req),
                                                 &body, &body_len);
        assert(rc == cases[i].want_rc);
        if (cases[i].want_body) {
            assert(body && body_len == strlen(cases[i].want_body));
            assert(memcmp(body, cases[i].want_body, body_len) == 0);
        }
        free(body);
        LLVMFuzzerTestOneInput((const uint8_t *)cases[i].req, strlen(cases[i].req));
    }

    /* Oversized chunk extension (> 256 bytes) -> 400 */
    char big_ext[600];
    memset(big_ext, 'a', 300);
    big_ext[300] = '\0';
    char ext_req[800];
    snprintf(ext_req, sizeof(ext_req),
             "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5;%s\r\nhello\r\n0\r\n\r\n",
             big_ext);
    assert(fuzz_parse_http_chunked_request(ext_req, strlen(ext_req), NULL, NULL) == 400);
    LLVMFuzzerTestOneInput((const uint8_t *)ext_req, strlen(ext_req));

    puts("fuzz_http_chunked: smoke ok");
    return 0;
}
#endif
