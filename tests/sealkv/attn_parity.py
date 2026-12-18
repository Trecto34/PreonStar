#!/usr/bin/env python3
"""Phase B attention parity: the fused SealKV attention kernel (sink/ring f16 rows + in-kernel
trellis decode of sealed blocks, q RHT, output un-RHT, gate) vs a float64 numpy attention over
the same cache decoded by the reference.

  P36_SEALKV_DUMP=1 P36_SEALKV_DUMP_POS=P P36_VK_DUMP_DIR=DIR ./p36-bench ... -ctk sealkv4 -ctv sealkv2
  python3 tests/sealkv/attn_parity.py DIR LAYER P      (P < 2048: QSA keeps every block)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import sealkv_ref as R  # noqa: E402

d, layer, pos = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cb = R.build_codebook()


def load(prefix):
    f = [x for x in os.listdir(d) if x.startswith(prefix)][0]
    return f, np.fromfile(os.path.join(d, f), dtype=np.float32)


def kv_rows(role):
    """Rotated rows [n, kvh, seg, 128] fp32 as the kernel should see them, plus the sealed bound."""
    f = [x for x in os.listdir(d) if x.startswith(f"cache_l{layer}_{role}_") and x.endswith(f"_p{pos}.f32")][0]
    C = np.fromfile(os.path.join(d, f), dtype=np.uint32)
    parts = f[:-4].split("_")
    K = 4 if parts[3] == "sealkv4" else 2
    ring, n = int(parts[4][1:]), int(parts[5][1:])
    row_w, blk_w = 16 * K + 4, 16 * (16 * K + 4) + 68
    blk_off = 1024 + (R.SINK + ring) * 256
    bound = R.SINK if pos < R.SINK + R.WINDOW else R.SINK + (pos - R.WINDOW - R.SINK) // 16 * 16
    out = np.zeros((n, 2, 2, 128), dtype=np.float64)
    for p in range(n):
        if p < R.SINK or p >= bound:
            s = p if p < R.SINK else R.SINK + (p - R.SINK) % ring
            out[p] = C[1024 + s * 256:1024 + s * 256 + 256].view(np.float16).astype(np.float64).reshape(2, 2, 128)
            continue
        rel = p - R.SINK
        base = blk_off + (rel // 16) * blk_w
        row, rec = base + (rel % 16) * row_w, base + 16 * row_w
        for g in range(4):
            sym = R.unpack_codes(C[row + g * 4 * K:row + (g + 1) * 4 * K][None], K)
            sc = C[row + 16 * K + g:row + 16 * K + g + 1].view(np.float32)
            u = R.unpack_codes(C[rec + g * 16:rec + g * 16 + 16][None], 4)[0].astype(np.float32)
            mus = C[rec + 64 + g:rec + 65 + g].view(np.float32)[0]
            out[p, g >> 1, g & 1] = R.dequant(sym, sc, (mus * (u - 8))[None], cb, K)[0]
    return out, bound, K


Kr, bound, kb = kv_rows("k")
Vr, _, vb = kv_rows("v")


def check(q, qg, out, keys):
    ref = np.zeros((16, 256))
    for h in range(16):
        kvh = h // 8
        qr = np.concatenate([R.rotate(q[h, s * 128:(s + 1) * 128] * 0.0625, R.signs_for(layer, kvh, s)) for s in range(2)])
        k = Kr[:keys, kvh].reshape(keys, 256)
        v = Vr[:keys, kvh].reshape(keys, 256)
        sc = k @ qr.astype(np.float64)
        p = np.exp(sc - sc.max())
        o = (p[:, None] * v).sum(0) / p.sum()
        o = np.concatenate([R.unrotate(o[s * 128:(s + 1) * 128].astype(np.float32), R.signs_for(layer, kvh, s)) for s in range(2)])
        ref[h] = o / (1.0 + np.exp(-qg[h, 256:512].astype(np.float64)))
    return np.linalg.norm(out - ref) / np.linalg.norm(ref), float(np.abs(out - ref).max()), ref


fq, q = load(f"attn_l{layer}_q_p{pos}_")
n_tok = int(fq[:-4].split("_n")[-1])
_, qg = load(f"attn_l{layer}_qg_p{pos}_")
_, out = load(f"attn_l{layer}_out_p{pos}_")
q, qg, out = q.reshape(n_tok, 16, 256), qg.reshape(n_tok, 16, 512), out.reshape(n_tok, 16, 256)
worst = 0.0
for t in sorted({0, n_tok // 2, n_tok - 1}):
    keys = pos + t + 1
    rel, err, ref = check(q[t], qg[t], out[t], keys)
    worst = max(worst, rel)
    print(f"layer {layer} pos {pos + t}: keys {keys} (sealed [{R.SINK},{bound}), K{kb}V{vb}); "
          f"max |gpu - ref| {err:.3e}, rel L2 {rel:.3e}, ref rms {np.sqrt((ref ** 2).mean()):.3e}")
ok = worst < 5e-3
print("ATTN PARITY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
