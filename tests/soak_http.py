#!/usr/bin/env python3
"""Stdlib-only HTTP framing, smuggling, keep-alive, and concurrency soak test.

Safe to run against any live p36-server or loopback mock without triggering GPU
inference (uses /health, /slots, /metrics, OPTIONS, and invalid-JSON POSTs).
"""

import argparse
import os
import socket
import struct
import sys
import threading
import time
from urllib.parse import urlparse


def parse_target(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "") or not parsed.hostname:
        raise ValueError(f"invalid --url: {url!r}")
    port = parsed.port or 80
    return parsed.hostname, port


def recv_http_response(sock: socket.socket, buf: bytearray) -> tuple[int, dict[str, str], bytes]:
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("EOF before HTTP response headers")
        buf.extend(chunk)
    hdr_end = buf.index(b"\r\n\r\n") + 4
    raw_hdr = bytes(buf[:hdr_end])
    del buf[:hdr_end]

    lines = raw_hdr.split(b"\r\n")
    status_line = lines[0].decode("latin1")
    parts = status_line.split(" ", 2)
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError(f"malformed HTTP status line: {status_line!r}")
    code = int(parts[1])

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        if b":" not in line:
            continue
        k, v = line.split(b":", 1)
        headers[k.decode("latin1").strip().lower()] = v.decode("latin1").strip()

    if "content-length" in headers:
        clen = int(headers["content-length"])
        while len(buf) < clen:
            chunk = sock.recv(max(4096, clen - len(buf)))
            if not chunk:
                raise ConnectionError("EOF before Content-Length body complete")
            buf.extend(chunk)
        body = bytes(buf[:clen])
        del buf[:clen]
    else:
        body_parts = [bytes(buf)]
        buf.clear()
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            body_parts.append(chunk)
        body = b"".join(body_parts)
    return code, headers, body


def raw_exchange(host: str, port: int, payload: bytes, timeout: float = 5.0) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        buf = bytearray()
        return recv_http_response(sock, buf)


def auth_header_bytes(api_key: str | None) -> bytes:
    if not api_key:
        return b""
    return f"Authorization: Bearer {api_key}\r\n".encode("ascii")


def test_smuggling_and_chunked(host: str, port: int, api_key: str | None) -> None:
    auth = auth_header_bytes(api_key)

    # 1. TE + CL smuggling -> 400
    code, hdrs, _ = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Transfer-Encoding: chunked\r\n"
        b"Content-Length: 5\r\n\r\n"
        b"5\r\nhello\r\n0\r\n\r\n",
    )
    assert code == 400, f"expected 400 for TE+CL, got {code}"
    assert hdrs.get("connection", "").lower() == "close", f"expected Connection: close for TE+CL, got {hdrs}"

    # 2. Unknown Transfer-Encoding: gzip -> 501
    code, hdrs, _ = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Transfer-Encoding: gzip\r\n\r\n"
        b"0\r\n\r\n",
    )
    assert code == 501, f"expected 501 for TE: gzip, got {code}"
    assert hdrs.get("connection", "").lower() == "close"

    # 3. Stacked Transfer-Encoding: chunked, chunked -> 501
    code, _, _ = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Transfer-Encoding: chunked, chunked\r\n\r\n"
        b"0\r\n\r\n",
    )
    assert code == 501, f"expected 501 for stacked TE, got {code}"

    # 4. Trailing garbage after 0\r\n\r\n -> 400
    code, hdrs, _ = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Transfer-Encoding: chunked\r\n\r\n"
        b"5\r\nhello\r\n0\r\n\r\nGET /smuggled HTTP/1.1\r\n\r\n",
    )
    assert code == 400, f"expected 400 for trailing bytes after 0\\r\\n\\r\\n, got {code}"
    assert hdrs.get("connection", "").lower() == "close"

    # 5. Oversize chunked (> 64 MiB) -> 413
    code, hdrs, _ = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Transfer-Encoding: chunked\r\n\r\n"
        b"4000001\r\nhello\r\n0\r\n\r\n",
    )
    assert code == 413, f"expected 413 for oversize chunked body, got {code}"
    assert hdrs.get("connection", "").lower() == "close"

    # 6. Valid chunked GET /health -> 200
    code, _, body = raw_exchange(
        host,
        port,
        b"GET /health HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        b"0\r\n\r\n",
    )
    assert code == 200, f"expected 200 for chunked GET /health, got {code} ({body!r})"

    # 7. Valid multi-chunk POST (invalid JSON so no inference runs) -> 400 JSON from route parser
    code, _, body = raw_exchange(
        host,
        port,
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Content-Type: application/json\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        b"1\r\n{\r\n"
        b"3\r\nbad\r\n"
        b"0\r\n\r\n",
    )
    assert code == 400 and b"error" in body, f"expected 400 JSON from chunked POST, got {code} ({body!r})"


def test_keepalive_cors_and_auth(host: str, port: int, api_key: str | None) -> None:
    auth = auth_header_bytes(api_key)

    # Reuse a single TCP socket across OPTIONS, /health, and /v1/models
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.settimeout(5.0)
        buf = bytearray()

        sock.sendall(
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Origin: http://localhost:3000\r\n\r\n"
        )
        code, hdrs, _ = recv_http_response(sock, buf)
        assert code == 200, f"OPTIONS expected 200, got {code}"
        assert hdrs.get("connection", "").lower() == "keep-alive", f"expected keep-alive on OPTIONS, got {hdrs}"

        sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        code, hdrs, body = recv_http_response(sock, buf)
        assert code == 200 and b"ok" in body, f"/health on reused socket failed: {code} {body!r}"
        assert hdrs.get("connection", "").lower() == "keep-alive"

        sock.sendall(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n" + auth + b"Connection: close\r\n\r\n")
        code, hdrs, _ = recv_http_response(sock, buf)
        assert code == 200, f"/v1/models expected 200, got {code}"
        assert hdrs.get("connection", "").lower() == "close"

    # HTTP/1.0 defaults to Connection: close
    code, hdrs, _ = raw_exchange(host, port, b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
    assert code == 200
    assert hdrs.get("connection", "").lower() == "close"

    if api_key:
        code, _, _ = raw_exchange(host, port, b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert code == 401, f"expected 401 without API key, got {code}"
        code, _, _ = raw_exchange(
            host,
            port,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\n\r\n",
        )
        assert code == 401, f"expected 401 with wrong API key, got {code}"
        code, _, _ = raw_exchange(host, port, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert code == 200, f"/health must bypass API key auth, got {code}"


def test_midstream_disconnects(host: str, port: int, api_key: str | None) -> None:
    auth = auth_header_bytes(api_key)

    # Abrupt RST during partial headers / chunked body
    for payload in (
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" + auth +
        b"Transfer-Encoding: chunked\r\n\r\n5\r\nhe",
    ):
        s = socket.create_connection((host, port), timeout=5.0)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.sendall(payload)
        s.close()

    # Abrupt close right after sending a streaming POST (exercises SIGPIPE/EPIPE safety)
    stream_body = b'{"model":"x","messages":[{"role":"user","content":"hi"}],"stream":true}'
    s = socket.create_connection((host, port), timeout=5.0)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n" + auth +
        b"Content-Type: application/json\r\n" +
        f"Content-Length: {len(stream_body)}\r\n\r\n".encode("ascii") +
        stream_body
    )
    s.close()

    code, _, _ = raw_exchange(host, port, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
    assert code == 200, f"/health unhealthy after mid-stream disconnects: {code}"


def test_concurrent_saturation_and_scrapes(
    host: str,
    port: int,
    api_key: str | None,
    duration: float,
    concurrency: int,
) -> dict[str, float]:
    auth = auth_header_bytes(api_key)
    stop_at = time.monotonic() + max(0.2, duration)
    lock = threading.Lock()
    stats = {"ok": 0, "errors": 0, "health_ok": 0, "max_health_ms": 0.0}
    first_err: list[str] = []

    def record_ok(health_ms: float | None = None) -> None:
        with lock:
            stats["ok"] += 1
            if health_ms is not None:
                stats["health_ok"] += 1
                if health_ms > stats["max_health_ms"]:
                    stats["max_health_ms"] = health_ms

    def record_err(msg: str) -> None:
        with lock:
            stats["errors"] += 1
            if len(first_err) < 5:
                first_err.append(msg)

    def keepalive_worker(idx: int) -> None:
        sock = None
        buf = bytearray()
        try:
            while time.monotonic() < stop_at:
                try:
                    if sock is None:
                        sock = socket.create_connection((host, port), timeout=5.0)
                        sock.settimeout(5.0)
                        buf.clear()
                    t0 = time.monotonic()
                    sock.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    code, hdrs, _ = recv_http_response(sock, buf)
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    if code != 200:
                        record_err(f"keepalive[{idx}] /health -> {code}")
                    else:
                        record_ok(dt_ms)
                    if hdrs.get("connection", "").lower() == "close":
                        sock.close()
                        sock = None
                    else:
                        time.sleep(0.02)
                except Exception as exc:
                    record_err(f"keepalive[{idx}] exception: {exc}")
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                        sock = None
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def scrape_worker(idx: int) -> None:
        paths = [b"/health", b"/slots", b"/metrics"]
        step = 0
        while time.monotonic() < stop_at:
            path = paths[step % len(paths)]
            step += 1
            try:
                t0 = time.monotonic()
                req = b"GET " + path + b" HTTP/1.1\r\nHost: localhost\r\n" + auth + b"Connection: close\r\n\r\n"
                code, _, _ = raw_exchange(host, port, req, timeout=5.0)
                dt_ms = (time.monotonic() - t0) * 1000.0
                if path == b"/health":
                    if code != 200:
                        record_err(f"scrape[{idx}] /health -> {code}")
                    else:
                        record_ok(dt_ms)
                else:
                    if code not in (200, 501):
                        record_err(f"scrape[{idx}] {path.decode()} -> {code}")
                    else:
                        record_ok()
            except Exception as exc:
                record_err(f"scrape[{idx}] {path.decode()} exception: {exc}")

    threads: list[threading.Thread] = []
    n_ka = max(1, concurrency // 2)
    n_sc = max(1, concurrency - n_ka)
    for i in range(n_ka):
        t = threading.Thread(target=keepalive_worker, args=(i,), daemon=True)
        threads.append(t)
    for i in range(n_sc):
        t = threading.Thread(target=scrape_worker, args=(i,), daemon=True)
        threads.append(t)
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if stats["errors"] > 0:
        raise AssertionError(f"soak errors={stats['errors']} sample={first_err}")
    if stats["health_ok"] == 0:
        raise AssertionError("no /health checks completed")
    return stats


def sample_proc_stats(pid: int) -> tuple[int, int]:
    fd_count = len(os.listdir(f"/proc/{pid}/fd"))
    threads = -1
    with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("Threads:"):
                threads = int(line.split(":", 1)[1].strip())
                break
    return fd_count, threads


def main() -> int:
    ap = argparse.ArgumentParser(description="HTTP keep-alive, chunked, and smuggling soak test")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Target server URL")
    ap.add_argument("--api-key", default=None, help="Optional API key for auth checks")
    ap.add_argument("--duration", type=float, default=5.0, help="Concurrent soak duration in seconds")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrent soak worker threads")
    ap.add_argument("--pid", type=int, default=None, help="Optional server PID for /proc fd/thread drift check")
    args = ap.parse_args()

    host, port = parse_target(args.url)
    before = sample_proc_stats(args.pid) if args.pid else None

    test_smuggling_and_chunked(host, port, args.api_key)
    test_keepalive_cors_and_auth(host, port, args.api_key)
    test_midstream_disconnects(host, port, args.api_key)
    stats = test_concurrent_saturation_and_scrapes(
        host, port, args.api_key, args.duration, args.concurrency
    )

    msg = (
        f"soak_http: ok={int(stats['ok'])} health_ok={int(stats['health_ok'])} "
        f"max_health_ms={stats['max_health_ms']:.2f}"
    )
    if args.pid and before is not None:
        time.sleep(0.2)
        after = sample_proc_stats(args.pid)
        fd_delta = after[0] - before[0]
        th_delta = after[1] - before[1]
        msg += f" fd_delta={fd_delta:+d} thread_delta={th_delta:+d}"
        if fd_delta > 16 or th_delta > 16:
            print(f"FAIL: {msg}", file=sys.stderr)
            return 1
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
