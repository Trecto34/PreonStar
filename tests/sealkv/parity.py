#!/usr/bin/env python3
"""Phase B parity: the Vulkan SealKV cache vs the numpy reference (tests/sealkv/sealkv_ref.py).

  P36_SEALKV_DUMP=1 P36_VK_DUMP_DIR=DIR ./p36-bench ... -ctk sealkv4 -ctv sealkv2 (first chunk n tokens)
  python3 tests/sealkv/parity.py DIR LAYER

Checks, per role: header (codebook, RHT signs), every high-precision row (GPU f16 vs
f16(rotate(x))), and every sealed block re-sealed by the reference from the GPU's own rows
(INT4 means, mus, scales, codes; then the dequantised values)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import sealkv_ref as R  # noqa: E402

d, layer = sys.argv[1], int(sys.argv[2])
cb = R.build_codebook()
fails = 0
for role in ("k", "v"):
    x_name = [f for f in os.listdir(d) if f.startswith(f"kv_l{layer}_{role}_")][0]
    c_name = [f for f in os.listdir(d) if f.startswith(f"cache_l{layer}_{role}_") and f.endswith("_p0.f32")][0]
    X = np.fromfile(os.path.join(d, x_name), dtype=np.float32).reshape(-1, 2, 256)
    n = X.shape[0]
    typ, ring = c_name.split("_")[3], int(c_name.split("_")[4][1:])
    K = 4 if typ == "sealkv4" else 2
    C = np.fromfile(os.path.join(d, c_name), dtype=np.uint32)
    row_w, blk_w = 16 * K + 4, 16 * (16 * K + 4) + 68
    blk_off = 1024 + (R.SINK + ring) * 256

    hdr_cb = C[:512].view(np.float16).astype(np.float32)
    ok_cb = np.array_equal(hdr_cb, cb)
    ok_sg = True
    for g in range(4):
        bits = np.unpackbits(C[512 + g * 4:512 + g * 4 + 4].view(np.uint8), bitorder="little")[:128]
        ok_sg &= np.array_equal(np.where(bits == 1, -1.0, 1.0).astype(np.float32), R.signs_for(layer, g >> 1, g & 1))

    # high-precision rows
    def slot(p):
        return p if p < R.SINK else R.SINK + (p - R.SINK) % ring
    hp = np.stack([C[1024 + slot(p) * 256:1024 + slot(p) * 256 + 256].view(np.float16) for p in range(n)])
    hp = hp.reshape(n, 2, 2, 128)                                   # [pos, kvh, seg, 128] f16
    exp = np.zeros_like(hp)
    for kvh in range(2):
        for seg in range(2):
            exp[:, kvh, seg] = R.rotate(X[:, kvh, seg * 128:(seg + 1) * 128], R.signs_for(layer, kvh, seg)).astype(np.float16)
    hp_bits = hp.view(np.uint16) != exp.view(np.uint16)
    hp_mis = int(hp_bits.sum())
    hp_maxd = float(np.abs(hp.astype(np.float32) - exp.astype(np.float32)).max())

    # sealed blocks
    bound = R.SINK + max(0, (n - R.WINDOW - R.SINK) // 16 * 16)
    nblk = (bound - R.SINK) // 16
    m_u = m_mus = m_sc = m_rows = 0
    sym_mis = tot_rows = 0
    max_dq = 0.0
    for b in range(nblk):
        base = blk_off + b * blk_w
        rec = base + 16 * row_w
        for g in range(4):
            kvh, seg = g >> 1, g & 1
            xr = hp[R.SINK + 16 * b:R.SINK + 16 * b + 16, kvh, seg]       # GPU rows, f16
            sym, scale, u, mus, xhat = R.seal_block(xr, cb, K)
            gu = R.unpack_codes(C[rec + g * 16:rec + g * 16 + 16][None], 4)[0]
            gmus = C[rec + 64 + g:rec + 65 + g].view(np.float32)[0]
            m_u += int((gu != u).sum())
            m_mus += int(gmus != mus)
            for r in range(16):
                row = base + r * row_w
                gs = R.unpack_codes(C[row + g * 4 * K:row + (g + 1) * 4 * K][None], K)[0]
                gsc = C[row + 16 * K + g:row + 16 * K + g + 1].view(np.float32)[0]
                m_sc += int(gsc != scale[r])
                d_rows = int((gs != sym[r]).sum())
                sym_mis += d_rows
                m_rows += int(d_rows > 0)
                tot_rows += 1
                gx = R.dequant(gs[None], np.array([gsc], np.float32), (gmus * (gu.astype(np.float32) - 8))[None], cb, K)[0]
                max_dq = max(max_dq, float(np.abs(gx - xhat[r]).max()))
    print(f"layer {layer} {role} ({typ}, ring {ring}, n {n}): header codebook {'OK' if ok_cb else 'BAD'}, "
          f"signs {'OK' if ok_sg else 'BAD'}; hp rows {n}x512 f16: {hp_mis} bit mismatches (max |d| {hp_maxd:.3g})")
    print(f"  sealed blocks {nblk} x 4 seg: means {m_u} nibble / {m_mus} mus mismatches; scales {m_sc}; "
          f"rows with any code diff {m_rows}/{tot_rows} ({sym_mis} symbols); max |dequant diff| {max_dq:.4g}")
    fails += (not ok_cb) + (not ok_sg) + (m_rows > 0.02 * tot_rows) + (m_u > 0) + (m_mus > 0)
print("PARITY", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
