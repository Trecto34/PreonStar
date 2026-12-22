/* Model-free unit tests for p36_web.c state handling (no browser, no GPU).
 * Includes the .c so static helpers are reachable. */
#include "../src/p36_web.c"

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

/* IO-4: with CDP down, a still-running child recorded in chrome_pid must be
 * stopped, not forgotten (forgetting it lets a second Chrome spawn on the same
 * profile and port while the first keeps running). */
static void test_stale_live_browser_is_stopped(void) {
    p36_web_config cfg = {.port = 1};   /* nothing listens on port 1 */
    p36_web *web = p36_web_create(&cfg);
    pid_t child = fork();
    if (child == 0) { for (;;) pause(); }
    web->chrome_pid = child;
    char err[160] = {0};
    CHECK(!web_ensure_browser(web, err, sizeof(err)));   /* no confirm callback: refuses to spawn */
    CHECK(web->chrome_pid == 0);
    CHECK(kill(child, 0) != 0 && errno == ESRCH);        /* gone and reaped, not merely forgotten */
    if (kill(child, 0) == 0) { kill(child, SIGKILL); waitpid(child, NULL, 0); }
    p36_web_free(web);
}

/* An exited child is still reaped and forgotten. */
static void test_exited_browser_is_reaped(void) {
    p36_web_config cfg = {.port = 1};
    p36_web *web = p36_web_create(&cfg);
    pid_t child = fork();
    if (child == 0) _exit(0);
    usleep(100 * 1000);
    web->chrome_pid = child;
    char err[160] = {0};
    CHECK(!web_ensure_browser(web, err, sizeof(err)));
    CHECK(web->chrome_pid == 0);
    CHECK(waitpid(child, NULL, WNOHANG) == -1 && errno == ECHILD);
    p36_web_free(web);
}

static void test_url_validation(void) {
    char err[256] = {0};
    unsetenv("P36_WEB_ALLOW_PRIVATE");

    /* Public URLs allowed (syntax helper for domains so offline tests need no DNS; full validator for public IP literals). */
    const char *allowed_syntax[] = {
        "https://example.com/a",
        "HTTP://Example.COM:8080/path?x=1#frag",
        "https://docs.python.org/3/",
        "https://93.184.216.34/page",
        "https://[2606:4700:4700::1111]/",
        "https://[2001:4860:4860::8888]:443/dns",
    };
    for (size_t i = 0; i < sizeof(allowed_syntax) / sizeof(allowed_syntax[0]); i++) {
        err[0] = '\0';
        CHECK(p36_web_validate_url_syntax(allowed_syntax[i], err, sizeof(err)));
    }
    CHECK(p36_web_validate_url("https://93.184.216.34/page", err, sizeof(err)));
    CHECK(p36_web_validate_url("https://[2606:4700:4700::1111]/", err, sizeof(err)));

    /* Blocked schemes, malformed URLs, local hostnames, private/loopback/metadata IPv4 (including octal/hex/int/short), IPv6, IPv4-mapped. */
    const char *blocked[] = {
        NULL,
        "",
        "https://example.com/with space",
        "https://example.com/\n",
        "https://example.com/\r",
        "file:///etc/passwd",
        "FILE:///etc/shadow",
        "chrome://settings",
        "about:blank",
        "javascript:alert(1)",
        "data:text/html,<h1>hi</h1>",
        "ftp://example.com/file",
        "view-source:https://example.com",
        "http:///no-host",
        "http://user@/",
        "http://[::1",
        "http://[]/",
        "http://[::1%eth0]/",
        "http://example.com:99999/",
        "http://example.com:0/",
        "http://localhost/",
        "http://LOCALHOST:8080/api",
        "http://localhost./",
        "http://sub.localhost/admin",
        "http://printer.local/status",
        "http://printer.LOCAL./",
        "http://example.com@127.0.0.1/",
        "http://127.0.0.1/",
        "http://127.0.0.1:8080/metrics",
        "http://127.255.255.254/",
        "http://127.1/",
        "http://0177.0.0.1/",
        "http://0x7f.0.0.1/",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://0.0.0.0/",
        "http://0/",
        "http://10.0.0.1/",
        "http://100.64.0.1/",
        "http://100.127.255.254/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0xa9fea9fe/latest/meta-data/",
        "http://2852039166/latest/meta-data/",
        "http://172.16.0.1/",
        "http://172.31.255.254/",
        "http://192.168.1.1/",
        "http://224.0.0.1/",
        "http://255.255.255.255/",
        "http://[::]/",
        "http://[::1]/",
        "http://[::1]:8000/",
        "http://[0:0:0:0:0:0:0:1]/",
        "http://[fc00::1]/",
        "http://[fd12:3456:789a::1]/",
        "http://[fe80::1]/",
        "http://[ff02::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:10.0.0.1]/",
        "http://[::ffff:192.168.1.1]/",
        "http://[::127.0.0.1]/",
        "http://127.0.0.1\\@example.com/",
    };
    for (size_t i = 0; i < sizeof(blocked) / sizeof(blocked[0]); i++) {
        err[0] = '\0';
        CHECK(!p36_web_validate_url_syntax(blocked[i], err, sizeof(err)));
        CHECK(err[0] != '\0');
        err[0] = '\0';
        CHECK(!p36_web_validate_url(blocked[i], err, sizeof(err)));
        CHECK(err[0] != '\0');
    }

    /* Public boundary IPs adjacent to blocked ranges must be allowed. */
    CHECK(p36_web_validate_url("https://100.63.255.255/", err, sizeof(err)));
    CHECK(p36_web_validate_url("https://100.128.0.1/", err, sizeof(err)));
    CHECK(p36_web_validate_url("https://172.15.255.255/", err, sizeof(err)));
    CHECK(p36_web_validate_url("https://172.32.0.1/", err, sizeof(err)));
    CHECK(p36_web_validate_url("https://[::ffff:93.184.216.34]/", err, sizeof(err)));

    /* p36_web_visit_page enforces validation before touching any browser. */
    p36_web_config cfg = {.port = 1};
    p36_web *web = p36_web_create(&cfg);
    err[0] = '\0';
    CHECK(p36_web_visit_page(web, "http://169.254.169.254/latest/meta-data/", err, sizeof(err)) == NULL);
    CHECK(strstr(err, "blocked") != NULL);
    err[0] = '\0';
    CHECK(p36_web_visit_page(web, "file:///etc/passwd", err, sizeof(err)) == NULL);
    CHECK(strstr(err, "http://") != NULL);
    p36_web_free(web);

    /* Explicit opt-in P36_WEB_ALLOW_PRIVATE=1 allows private IPs/localhost, still blocks non-http(s) schemes. */
    setenv("P36_WEB_ALLOW_PRIVATE", "1", 1);
    CHECK(p36_web_validate_url("http://127.0.0.1:8000/", err, sizeof(err)));
    CHECK(p36_web_validate_url("http://localhost:3000/", err, sizeof(err)));
    CHECK(p36_web_validate_url("http://[::1]:8000/", err, sizeof(err)));
    CHECK(!p36_web_validate_url("file:///etc/passwd", err, sizeof(err)));
    CHECK(!p36_web_validate_url("chrome://settings", err, sizeof(err)));
    unsetenv("P36_WEB_ALLOW_PRIVATE");
}

static void test_cdp_fetch_redirect_guard(void) {
    unsetenv("P36_WEB_ALLOW_PRIVATE");
    web_fetch_decision dec;

    /* 1. Non-Fetch event or RPC response is ignored. */
    web_cdp_inspect_fetch_paused("{\"id\":1,\"result\":{}}", &dec);
    CHECK(dec.action == WEB_FETCH_IGNORE);
    web_fetch_decision_free(&dec);

    web_cdp_inspect_fetch_paused("{\"method\":\"Page.loadEventFired\",\"params\":{}}", &dec);
    CHECK(dec.action == WEB_FETCH_IGNORE);
    web_fetch_decision_free(&dec);

    /* 2. Public Document URL is allowed (even when initiator carries a decoy "url" key). */
    const char *public_evt =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-1\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Document\","
        "\"initiator\":{\"type\":\"other\",\"url\":\"http://127.0.0.1:1/decoy\"},"
        "\"request\":{\"headers\":{\"Accept\":\"text/html\"},\"url\":\"https://93.184.216.34/page\"}"
        "}}";
    web_cdp_inspect_fetch_paused(public_evt, &dec);
    CHECK(dec.action == WEB_FETCH_CONTINUE);
    CHECK(dec.request_id && strcmp(dec.request_id, "req-1") == 0);
    CHECK(dec.frame_id && strcmp(dec.frame_id, "frame-main") == 0);
    CHECK(dec.url && strcmp(dec.url, "https://93.184.216.34/page") == 0);
    web_fetch_decision_free(&dec);

    /* 3. 302 redirect to loopback 127.0.0.1:8000 is blocked. */
    const char *redir_loopback =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-2\","
        "\"redirectedRequestId\":\"req-1\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Document\","
        "\"request\":{\"url\":\"http://127.0.0.1:8000/v1/models\",\"method\":\"GET\"}"
        "}}";
    web_cdp_inspect_fetch_paused(redir_loopback, &dec);
    CHECK(dec.action == WEB_FETCH_BLOCK);
    CHECK(dec.request_id && strcmp(dec.request_id, "req-2") == 0);
    CHECK(strstr(dec.err, "blocked") != NULL);
    web_fetch_decision_free(&dec);

    /* 4. Redirect to file:///etc/passwd is blocked. */
    const char *redir_file =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-3\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Document\","
        "\"request\":{\"url\":\"file:///etc/passwd\"}"
        "}}";
    web_cdp_inspect_fetch_paused(redir_file, &dec);
    CHECK(dec.action == WEB_FETCH_BLOCK);
    CHECK(strstr(dec.err, "http://") != NULL);
    web_fetch_decision_free(&dec);

    /* 5. Redirect to cloud metadata 169.254.169.254 is blocked. */
    const char *redir_meta =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-4\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Document\","
        "\"request\":{\"url\":\"http://169.254.169.254/latest/meta-data/\"}"
        "}}";
    web_cdp_inspect_fetch_paused(redir_meta, &dec);
    CHECK(dec.action == WEB_FETCH_BLOCK);
    CHECK(strstr(dec.err, "blocked") != NULL);
    web_fetch_decision_free(&dec);

    /* 6. Redirect to chrome:// is blocked. */
    const char *redir_chrome =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-5\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Document\","
        "\"request\":{\"url\":\"chrome://settings\"}"
        "}}";
    web_cdp_inspect_fetch_paused(redir_chrome, &dec);
    CHECK(dec.action == WEB_FETCH_BLOCK);
    CHECK(strstr(dec.err, "http://") != NULL);
    web_fetch_decision_free(&dec);

    /* 7. Non-Document subresources (e.g. Image) are continued without blocking. */
    const char *img_evt =
        "{\"method\":\"Fetch.requestPaused\",\"params\":{"
        "\"requestId\":\"req-6\","
        "\"frameId\":\"frame-main\","
        "\"resourceType\":\"Image\","
        "\"request\":{\"url\":\"https://cdn.example.invalid/logo.png\"}"
        "}}";
    web_cdp_inspect_fetch_paused(img_evt, &dec);
    CHECK(dec.action == WEB_FETCH_CONTINUE);
    CHECK(dec.request_id && strcmp(dec.request_id, "req-6") == 0);
    web_fetch_decision_free(&dec);
}

/* Pure loopback TCP HTTP 302 -> http://127.0.0.1:<port>/v1/models hop test:
 * reads an actual HTTP 302 Location header from 127.0.0.1 and verifies both
 * p36_web_validate_url() and the CDP Fetch guard reject the redirect target. */
static void test_loopback_http_302_redirect_guard(void) {
    unsetenv("P36_WEB_ALLOW_PRIVATE");
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(lfd >= 0);
    if (lfd < 0) return;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(lfd, (struct sockaddr *)&addr, &alen) == 0);
    CHECK(listen(lfd, 1) == 0);
    unsigned short port = ntohs(addr.sin_port);

    int cfd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(cfd >= 0);
    if (cfd >= 0) {
        CHECK(connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        int sfd = accept(lfd, NULL, NULL);
        CHECK(sfd >= 0);
        if (sfd >= 0) {
            char resp[256];
            int rlen = snprintf(resp, sizeof(resp),
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:%u/v1/models\r\nContent-Length: 0\r\n\r\n",
                (unsigned)port);
            CHECK(send(sfd, resp, (size_t)rlen, 0) == rlen);
            close(sfd);

            char buf[512];
            ssize_t n = recv(cfd, buf, sizeof(buf) - 1, 0);
            CHECK(n > 0);
            if (n > 0) {
                buf[n] = '\0';
                const char *loc_hdr = strstr(buf, "Location:");
                CHECK(loc_hdr != NULL);
                if (loc_hdr) {
                    const char *v = loc_hdr + 9;
                    while (*v == ' ' || *v == '\t') v++;
                    const char *eol = strstr(v, "\r\n");
                    CHECK(eol != NULL);
                    if (eol) {
                        char target[160];
                        size_t tlen = (size_t)(eol - v);
                        CHECK(tlen < sizeof(target));
                        memcpy(target, v, tlen);
                        target[tlen] = '\0';

                        char err[256] = {0};
                        CHECK(!p36_web_validate_url(target, err, sizeof(err)));
                        CHECK(strstr(err, "blocked") != NULL);

                        char evt[384];
                        snprintf(evt, sizeof(evt),
                            "{\"method\":\"Fetch.requestPaused\",\"params\":{"
                            "\"requestId\":\"req-302\",\"redirectedRequestId\":\"req-0\","
                            "\"frameId\":\"frame-main\",\"resourceType\":\"Document\","
                            "\"request\":{\"url\":\"%s\"}}}", target);
                        web_fetch_decision dec;
                        web_cdp_inspect_fetch_paused(evt, &dec);
                        CHECK(dec.action == WEB_FETCH_BLOCK);
                        CHECK(strstr(dec.err, "blocked") != NULL);
                        web_fetch_decision_free(&dec);
                    }
                }
            }
        }
        close(cfd);
    }
    close(lfd);
}

int main(void) {
    test_stale_live_browser_is_stopped();
    test_exited_browser_is_reaped();
    test_url_validation();
    test_cdp_fetch_redirect_guard();
    test_loopback_http_302_redirect_guard();
    if (failures) { fprintf(stderr, "web state tests: %d failure(s)\n", failures); return 1; }
    puts("web state tests: ok");
    return 0;
}
