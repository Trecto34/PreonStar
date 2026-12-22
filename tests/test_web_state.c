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

int main(void) {
    test_stale_live_browser_is_stopped();
    test_exited_browser_is_reaped();
    test_url_validation();
    if (failures) { fprintf(stderr, "web state tests: %d failure(s)\n", failures); return 1; }
    puts("web state tests: ok");
    return 0;
}
