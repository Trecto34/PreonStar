#!/usr/bin/env python3
"""SealKV numpy reference (no torch): the codec math of Dao-AILab/sealkv-kv-quant-inference
(codebook.py, codec.py, trellis_ref.py, csrc/rocm/encode.hip) for PreonStar's Qwen4 cache.

A 256-dim head is two independent 128-value trellis rows ("segments").  Everything here is
the golden model the Vulkan kernels are checked against:

  rotate      x @ H, H = WHT128/sqrt(128) * diag(signs), signs from signs_for(layer, kvh, seg)
  block mean  fp32 pairwise tree over 16 tokens, INT4 offset-binary, mus = bf16(max|mu|/7)
  residual    r = x - mu_hat; std = population std (fp32); w = f16(r * (2/std)); scale bf16(std/2)
  encode      two-pass tail-biting Viterbi with fp16 costs (encode.hip), or the exact search
  decode      state[d] = sym[d] | sym[d+1]<<K | ... (mod 128, 10 bits); x = cb[state]*scale + mu_hat

Self-check:  python3 tests/sealkv/sealkv_ref.py [--dump DIR]
"""
import hashlib
import math
import os
import sys

import numpy as np

L = 10
T = 128
BLOCK = 16
SINK = 128
WINDOW = 256
REF_CB_SHA = "508e632a14d78a9bac147662e749bd85015c93f8066dd3d825b413ba4c8c341d"


# ----------------------------------------------------------------------------- bf16 / f16
def bf16_round(x):
    """fp32 -> bf16 (round to nearest even), returned as fp32 values."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> 16).astype(np.uint16)


# ----------------------------------------------------------------------------- codebook
def _icdf(x):
    lo, hi = -32.0, 32.0
    while lo < hi:
        m = (lo + hi) * 0.5
        if m == lo or m == hi:
            break
        mv = 0.5 * math.erfc(-m * math.sqrt(0.5))
        if mv == x:
            return m
        if mv < x:
            lo = m
        else:
            hi = m
    return lo


def _pdf(x):
    return 0.39894228040143267793994605993438 * math.exp(-0.5 * x * x)


def _e2m5_grid():
    a = np.zeros(256, dtype=np.float64)
    for i in range(32, 127):
        e = ((i >> 5) & 3) - 1
        a[i] = math.ldexp(float(32 + (i & 31)), e - 5)
    for i in range(32):
        a[i] = math.ldexp(a[32] * i, -5)
    a[127] = float("nan")
    a[128:] = -a[:128]
    return a


def build_codebook():
    """The L=10 CPTC codebook (fp32 values; every entry is exact in bf16 and in f16)."""
    a0, a1 = 0x39C0, 0x4E00
    w = np.arange(1024, dtype=np.int64)
    h = (((w * a0) & 0xFFFF) >> 10) + (((w * a1) & 0xFFFF) >> 10)
    size, n = 127, 1024.0
    hs = np.sort(h)
    idx = np.arange(size)
    lo = np.searchsorted(hs, idx, side="left") / n
    hi = np.searchsorted(hs, idx, side="right") / n
    for i in range(size // 2):
        j = size - 1 - i
        nl = (lo[i] + 1.0 - hi[j]) * 0.5
        nh = (hi[i] + 1.0 - lo[j]) * 0.5
        lo[i], hi[i] = nl, nh
        lo[j], hi[j] = 1.0 - nh, 1.0 - nl
    grid = _e2m5_grid()
    gv = np.where(np.isnan(grid), np.inf, grid)
    table = np.zeros(64, dtype=np.int64)
    for i in range(64):
        v = (_pdf(_icdf(lo[i])) - _pdf(_icdf(hi[i]))) / (hi[i] - lo[i]) * 2.0
        table[i] = int(np.argmin(np.abs(gv - v)))
    cb = np.where(h < 64, grid[table[np.minimum(h, 63)]], -grid[table[np.clip(126 - h, 0, 63)]])
    return bf16_round(cb.astype(np.float32))


# ----------------------------------------------------------------------------- rotation
M64 = (1 << 64) - 1


def _splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return x, z ^ (z >> 31)


def signs_for(layer, kvh, seg):
    """Balanced +-1 signs (64 of each), Fisher-Yates driven by splitmix64.  Mirrors
    p36_sealkv_signs() in C: seed = 0x5EA1C0DE ^ layer<<16 ^ kvh<<8 ^ seg."""
    st = 0x5EA1C0DE ^ (layer << 16) ^ (kvh << 8) ^ seg
    s = [1.0] * 64 + [-1.0] * 64
    for i in range(127, 0, -1):
        st, r = _splitmix(st)
        j = r % (i + 1)
        s[i], s[j] = s[j], s[i]
    return np.array(s, dtype=np.float32)


def wht(x):
    """Normalised WHT over the last axis (length 128), fp32 butterflies."""
    y = np.array(x, dtype=np.float32, copy=True)
    h = 1
    while h < T:
        y = y.reshape(*y.shape[:-1], T // (2 * h), 2, h)
        a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + b, a - b
        y = y.reshape(*y.shape[:-3], T)
        h *= 2
    return y * np.float32(1.0 / math.sqrt(T))


def rotate(x, s):
    return wht(x) * s          # x @ Hw @ diag(s)


def unrotate(y, s):
    return wht(y * s)          # y @ diag(s) @ Hw


# ----------------------------------------------------------------------------- block mean
def block_mean(xblk):
    """xblk [..., 16, 128] -> (u uint8 [...,128], mus fp32(bf16) [...], mu_hat fp32 [...,128])."""
    x = xblk.astype(np.float32)
    while x.shape[-2] > 1:
        x = x[..., 0::2, :] + x[..., 1::2, :]
    mu = x[..., 0, :] * np.float32(1.0 / BLOCK)
    mus = bf16_round(np.abs(mu).max(axis=-1) / np.float32(7.0))
    q = mu / np.maximum(mus, np.float32(1e-30))[..., None]
    u = np.clip(np.round(q) + 8, 0, 15).astype(np.uint8)
    mu_hat = mus[..., None] * (u.astype(np.float32) - np.float32(8.0))
    return u, mus, mu_hat


def _tree128(v):
    """Sum over the last axis (128) by the halving tree the seal kernel uses."""
    s = v[..., :64] + v[..., 64:]
    while s.shape[-1] > 1:
        h = s.shape[-1] // 2
        s = s[..., :h] + s[..., h:]
    return s[..., 0]


def normalise(r):
    """r [N,128] fp32 -> (w f16 [N,128], scale fp32(bf16) [N], std fp32 [N]).  Same summation
    order as sealkv_seal.comp (halving trees), so std is bit-identical."""
    r = r.astype(np.float32)
    mean = _tree128(r) / np.float32(T)
    e = r - mean[:, None]
    var = _tree128(e * e) / np.float32(T)
    std = np.maximum(np.sqrt(var), np.float32(1e-12))
    w = (r * (np.float32(2.0) / std)[:, None]).astype(np.float16)
    return w, bf16_round(std * np.float32(0.5))


# ----------------------------------------------------------------------------- Viterbi
def viterbi_two_pass(W16, cb16, K):
    """encode.hip's two-pass tail-biting search with fp16 costs.  W16 [N,128] f16 -> sym uint8."""
    N = W16.shape[0]
    P, S = 1 << K, 1024 >> K
    st = np.arange(S)
    p = np.arange(P)
    full = p[:, None] * S + st[None, :]
    cbv = cb16[full].astype(np.float64)                       # [P,S]
    pred = full >> K                                          # [P,S]
    hist = np.zeros((T, N, S), dtype=np.uint8)
    rows = np.arange(N)
    inf16 = np.float16(np.inf)
    selected = np.zeros(N, dtype=np.int64)
    sym = np.zeros((N, T), dtype=np.uint8)
    for ps in range(2):
        if ps == 0:
            cost = np.zeros((N, S), dtype=np.float16)
        else:
            cost = np.where(st[None, :] == selected[:, None], np.float16(0), inf16).astype(np.float16)
        for t in range(T):
            col = 127 - t if ps else ((63 - t) & 127)
            x = W16[:, col].astype(np.float64)
            delta = (x[:, None, None] - cbv[None]).astype(np.float16).astype(np.float64)
            v = (delta * delta + cost[:, pred].astype(np.float64)).astype(np.float16)
            key = (v.view(np.uint16).astype(np.uint32) << K) | p[None, :, None].astype(np.uint32)
            best = key.min(axis=1)
            cost = (best >> K).astype(np.uint16).view(np.float16)
            hist[t] = (best & (P - 1)).astype(np.uint8)
        if ps == 0:
            key = cost.view(np.uint16).astype(np.int64) * S + st[None, :]
            s = key.min(axis=1) & (S - 1)
            for t in range(127, 63, -1):
                s = (hist[t][rows, s].astype(np.int64) * S + s) >> K
            selected = s
        else:
            s = selected.copy()
            for d in range(T):
                sym[:, d] = s & (P - 1)
                s = (hist[127 - d][rows, s].astype(np.int64) * S + s) >> K
    return sym


def viterbi_exact(W, cb, K):
    """trellis_ref.py: exact tail-biting search over every cut state, fp32 costs (small N only)."""
    N = W.shape[0]
    P, S = 1 << K, 1 << (L - K)
    ctx = np.arange(S)
    pp = np.arange(P)
    full = (pp[None, :] | (ctx[:, None] << K)) & 1023          # [S(ctx), P]
    newc = ((ctx[:, None] << K) | pp[None, :]) & (S - 1)
    cbv = cb[full].astype(np.float32)
    flat_new = newc.reshape(-1)
    order = np.argsort(flat_new, kind="stable")
    groups = [order[flat_new[order] == nc] for nc in range(S)]
    a = np.full((N, S, S), np.inf, dtype=np.float32)
    for s0 in range(S):
        a[:, s0, s0] = 0.0
    bctx = np.zeros((T, N, S, S), dtype=np.int16)
    bp = np.zeros((T, N, S, S), dtype=np.int16)
    for i, d in enumerate(range(T - 1, -1, -1)):
        diff = W[:, d].astype(np.float32)[:, None, None, None] - cbv[None, None]
        sc = (diff * diff + a[:, :, :, None]).reshape(N, S, S * P)
        out = np.empty((N, S, S), dtype=np.float32)
        oi = np.empty((N, S, S), dtype=np.int64)
        for nc in range(S):
            g = groups[nc]
            seg = sc[:, :, g]
            loc = seg.argmin(axis=-1)
            out[:, :, nc] = np.take_along_axis(seg, loc[..., None], -1)[..., 0]
            oi[:, :, nc] = g[loc]
        bctx[i], bp[i] = oi // P, oi % P
        a = out
    closed = a[:, np.arange(S), np.arange(S)]
    best = closed.argmin(axis=-1)
    sym = np.zeros((N, T), dtype=np.uint8)
    r, s0, n = best.copy(), best, np.arange(N)
    for i in range(T - 1, -1, -1):
        d = T - 1 - i
        sym[:, d] = bp[i][n, s0, r]
        r = bctx[i][n, s0, r].astype(np.int64)
    return sym


# ----------------------------------------------------------------------------- decode / pack
def states(sym, K):
    st = np.zeros(sym.shape, dtype=np.int64)
    for j in range(-(-L // K)):
        st |= np.roll(sym.astype(np.int64), -j, axis=-1) << (K * j)
    return st & 1023


def dequant(sym, scale, mu_hat, cb, K):
    return cb[states(sym, K)] * scale[:, None] + mu_hat


def pack_codes(sym, K):
    """[N,128] symbols -> [N, 4K] uint32 words, symbol d at word d*K//32, bit (d*K)%32."""
    per = 32 // K
    s = sym.astype(np.uint64).reshape(sym.shape[0], 128 // per, per)
    sh = (np.arange(per, dtype=np.uint64) * K)
    return (s << sh).sum(axis=-1).astype(np.uint32)


def unpack_codes(words, K):
    per = 32 // K
    sh = np.arange(per, dtype=np.uint32) * K
    s = (words[..., None] >> sh) & ((1 << K) - 1)
    return s.reshape(words.shape[0], 128).astype(np.uint8)


# ----------------------------------------------------------------------------- seal a block
def seal_block(xr_f16, cb, K, encoder="two_pass"):
    """xr_f16 [16,128] rotated f16 rows of one segment -> (sym [16,128], scale [16], u, mus, xhat)."""
    x = xr_f16.astype(np.float32)
    u, mus, mu_hat = block_mean(x)
    w, scale = normalise(x - mu_hat[None, :])
    cb16 = cb.astype(np.float16)
    sym = viterbi_two_pass(w, cb16, K) if encoder == "two_pass" else viterbi_exact(w.astype(np.float32), cb, K)
    xhat = dequant(sym, scale, mu_hat[None, :], cb, K)
    return sym, scale, u, mus, xhat


def sqnr_db(x, xh):
    return 10.0 * math.log10(float((x.astype(np.float64) ** 2).sum()) /
                             max(float(((x.astype(np.float64) - xh) ** 2).sum()), 1e-300))


def q_blocks(x, bits):
    """q8_0 / q4_0 round trip over 32-value blocks (the baseline the cache uses today)."""
    xb = x.reshape(-1, 32).astype(np.float32)
    if bits == 8:
        d = np.abs(xb).max(axis=1) / 127.0
        d16 = d.astype(np.float16).astype(np.float32)
        q = np.round(xb / np.where(d16 == 0, 1, d16)[:, None])
        return (np.clip(q, -127, 127) * d16[:, None]).reshape(x.shape)
    idx = np.abs(xb).argmax(axis=1)
    mx = xb[np.arange(xb.shape[0]), idx]
    d = mx / -8.0
    d16 = d.astype(np.float16).astype(np.float32)
    inv = np.where(d16 == 0, 0, 1.0 / np.where(d16 == 0, 1, d16))
    q = np.clip(np.floor(xb * inv[:, None] + 8.5), 0, 15) - 8
    return (q * d16[:, None]).reshape(x.shape)


# ----------------------------------------------------------------------------- self-check
def codec_report(name, X, layer, K, encoder="two_pass", n_blocks=None):
    """X [ntok, n_kv, 256] fp32 real (unrotated) rows -> SQNR of SealKV-K vs q8_0 / q4_0."""
    cb = build_codebook()
    ntok = (X.shape[0] // BLOCK) * BLOCK
    if n_blocks:
        ntok = min(ntok, n_blocks * BLOCK)
    X = X[:ntok]
    rec = np.zeros_like(X)
    for kvh in range(X.shape[1]):
        for seg in range(2):
            s = signs_for(layer, kvh, seg)
            xs = X[:, kvh, seg * 128:(seg + 1) * 128]
            xr = rotate(xs, s).astype(np.float16)
            out = np.zeros((ntok, 128), dtype=np.float32)
            for b in range(ntok // BLOCK):
                _, _, _, _, xh = seal_block(xr[b * BLOCK:(b + 1) * BLOCK], cb, K, encoder)
                out[b * BLOCK:(b + 1) * BLOCK] = xh
            rec[:, kvh, seg * 128:(seg + 1) * 128] = unrotate(out, s)
    assert np.isfinite(rec).all(), f"{name}: NaN/inf in reconstruction"
    r = dict(name=name, K=K, ntok=ntok, sealkv=sqnr_db(X, rec),
             q8=sqnr_db(X, q_blocks(X, 8)), q4=sqnr_db(X, q_blocks(X, 4)),
             mse=float(((X - rec) ** 2).mean()))
    print(f"{name:24s} K{K} tok={ntok:5d}  SealKV {r['sealkv']:6.2f} dB  "
          f"q8_0 {r['q8']:6.2f} dB  q4_0 {r['q4']:6.2f} dB  mse {r['mse']:.3e}")
    return r


def selfcheck():
    cb = build_codebook()
    raw = bf16_bits(cb).astype("<u2").tobytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == REF_CB_SHA, f"codebook sha {sha} != reference {REF_CB_SHA}"
    assert np.array_equal(cb.astype(np.float16).astype(np.float32), cb), "codebook not exact in f16"
    print(f"codebook: sha256 matches reference ({sha[:16]}...), exact in f16, "
          f"range [{cb.min():.4f}, {cb.max():.4f}], std {cb.std():.4f}")
    s = signs_for(3, 1, 0)
    assert s.sum() == 0 and set(np.unique(s)) == {-1.0, 1.0}
    x = np.random.default_rng(0).standard_normal((4, 128)).astype(np.float32)
    assert np.allclose(unrotate(rotate(x, s), s), x, atol=1e-5), "RHT is not orthogonal"
    w = np.array([[0x1234, 0xFEDC]], dtype=np.uint32)
    for K in (2, 4):
        sym = np.random.default_rng(K).integers(0, 1 << K, (3, 128)).astype(np.uint8)
        assert np.array_equal(unpack_codes(pack_codes(sym, K), K), sym)
    del w
    rng = np.random.default_rng(1)
    for K in (4, 2):
        G = rng.standard_normal((48, 128)).astype(np.float32) * 2.0
        g16 = G.astype(np.float16)
        e2 = viterbi_two_pass(g16, cb.astype(np.float16), K)
        nx = 8 if K == 4 else 4
        ex = viterbi_exact(g16[:nx].astype(np.float32), cb, K)
        err2 = ((cb[states(e2[:nx], K)] - G[:nx]) ** 2).mean()
        errx = ((cb[states(ex, K)] - G[:nx]) ** 2).mean()
        print(f"gaussian K{K}: two-pass mse {err2:.4f} vs exact {errx:.4f} "
              f"(rows={nx}); 48-row two-pass mse {((cb[states(e2, K)] - G) ** 2).mean():.4f}")
        assert err2 <= errx * 1.03, "two-pass search far from the exact search"


if __name__ == "__main__":
    selfcheck()
    if "--dump" in sys.argv:
        d = sys.argv[sys.argv.index("--dump") + 1]
        nb = int(os.environ.get("SEALKV_REF_BLOCKS", "24"))
        files = sorted(f for f in os.listdir(d) if f.endswith(".f32") and f.startswith("kv_l"))
        for f in files:
            # kv_l{layer}_{k|v}_p{pos0}_n{ntok}.f32 : [ntok, 2, 256] fp32 after norm + rope
            parts = f[:-4].split("_")
            layer, role = int(parts[1][1:]), parts[2]
            X = np.fromfile(os.path.join(d, f), dtype=np.float32).reshape(-1, 2, 256)
            for K in ((4, 2) if role == "k" else (2,)):
                codec_report(f"{f[:-4]}", X, layer, K, n_blocks=nb)
