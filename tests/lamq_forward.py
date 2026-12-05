#!/usr/bin/env python3
"""Loader-driven host forward check for the LookAtMyQuant container.

Builds golden results straight from the container files with numpy (meta +
safetensors keys + cold blob + PLE index), then runs the C binary, which
resolves the same cases *through the loader* and applies the reference codec.
Both must agree within tolerance; a mis-bound tensor name, a transposed shape,
a row scale or sign block read from the wrong place, or a wrong nvfp4r block
rotation shows up here long before any Vulkan kernel exists.

usage: tests/lamq_forward.py MODEL_DIR [--keep GOLDEN]
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lamq_codec as lc  # noqa: E402  (numpy reference codecs, shared)

# codec.py FMT_TO_ID is the numbering the container's `fmt` arrays use.
ID_TO_FMT = {0: "rtr1", 1: "rtr2", 2: "rtr3", 3: "rtr4",
             4: "lm4", 5: "lm5", 6: "lm6", 7: "lm8", 8: "nvfp4r", 9: "fp16"}

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp, mant = (b >> 3) & 0xF, b & 0x7
        if exp == 15 and mant == 7:
            t[b] = 0.0
        elif exp == 0:
            t[b] = sign * (mant / 8.0) * 2.0 ** -6
        else:
            t[b] = sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
    return t


E4M3 = e4m3_table()


def h16():
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < 16:
        h = np.block([[h, h], [h, -h]])
    return (h * 0.25).astype(np.float32)  # normalized, as codec.h16_matrix_np


H16 = h16()


def block16_rht_in(x, s_blk):
    """x_blk @ (H_16/4).T per 16-element block (model._block16_rht_in)."""
    xb = x.reshape(-1, 16) * s_blk.astype(np.float32)
    return (xb @ H16.T).reshape(x.shape).astype(np.float32)


def decode_nvfp4(codes, block_scales, outer, m, n, chunk=1024):
    out = np.empty((m, n), np.float32)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        c = codes[r0:r1].astype(np.int64) & 0xFF
        vals = np.stack((E2M1[c & 0xF], E2M1[c >> 4]), -1).reshape(r1 - r0, n)
        bs = E4M3[block_scales[r0:r1].astype(np.int64) & 0xFF]
        out[r0:r1] = (vals.reshape(-1, n // 16, 16) * bs[..., None]).reshape(r1 - r0, n) \
            * np.float32(outer)
    return out


def gemv(fmt, codes, scales, luts, m, n, xr, chunk=512):
    """y = W @ xr, decoding `chunk` rows at a time to keep the footprint small."""
    y = np.empty(m, np.float32)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        Q = lc.decode(fmt, codes[r0:r1], scales[r0:r1], luts, r1 - r0, n)
        y[r0:r1] = Q @ xr
    return y


def gemv_nvfp4(codes, block_scales, outer, m, n, xr, chunk=1024):
    y = np.empty(m, np.float32)
    for r0 in range(0, m, chunk):
        r1 = min(m, r0 + chunk)
        Q = decode_nvfp4(codes[r0:r1], block_scales[r0:r1], outer, r1 - r0, n)
        y[r0:r1] = Q @ xr
    return y


def apply_packed(fmt, codes, scales, luts, m, n, x, s_in, s_out,
                 block_scales=None, outer=None, s_blk=None):
    """_packed_matvec_or_matmul: rotate in, matvec, rotate out."""
    x = np.asarray(x, np.float32)
    if fmt == "fp16":
        y = gemv_fp16(codes, m, n, x)
    elif fmt == "nvfp4r":
        y = gemv_nvfp4(codes, block_scales, outer, m, n, block16_rht_in(x, s_blk))
    else:
        y = gemv(fmt, codes, scales, luts, m, n, lc.rht_in(x, s_in) if s_in is not None else x)
    if s_out is not None:
        y = lc.rht_out(y, s_out.astype(np.float32))
    return y.astype(np.float32)


def gemv_fp16(dense, m, n, x):
    y = np.empty(m, np.float32)
    for r0 in range(0, m, 1024):
        r1 = min(m, r0 + 1024)
        y[r0:r1] = dense[r0:r1].astype(np.float32) @ x
    return y


class Model:
    def __init__(self, path):
        self.path = path
        st = lc.st_open(os.path.join(path, "luts.safetensors"))
        self.luts = {k: st(k).astype(np.float32) for k in st.meta}
        self.rng = np.random.default_rng(20240607)

    def layer(self, i):
        st = lc.st_open(os.path.join(self.path, f"layer_{i:02d}_packed.safetensors"))
        meta = json.load(open(os.path.join(self.path, f"layer_{i:02d}_meta.json")))
        return st, meta

    def steering(self):
        return lc.st_open(os.path.join(self.path, "steering.safetensors"))

    def x(self, n):
        return (self.rng.standard_normal(n, dtype=np.float32) * 0.5).astype(np.float32)


def linear_case(mdl, st, meta, ste, layer, sub, x):
    """One dense linear exactly as PackedQwen4Linear.__call__ computes it."""
    info = meta["linears"][sub]
    fmt, (m, n) = info["fmt"], info["shape"]
    key = f"lin.{sub}"
    try:
        rs = ste(f"stage4_row_scale.{layer}.{sub}").astype(np.float32)
    except KeyError:
        rs = None
    if fmt == "nvfp4r":
        y = apply_packed(fmt, st(f"{key}.codes"), None, mdl.luts, m, n, x, None, None,
                         block_scales=st(f"{key}.block_scales"),
                         outer=np.float32(st(f"{key}.outer")[0]), s_blk=st(f"{key}.s_blk"))
    elif fmt == "fp16":
        y = apply_packed(fmt, st(f"{key}.dense"), None, mdl.luts, m, n, x, None, None)
    else:
        y = apply_packed(fmt, st(f"{key}.codes"), st(f"{key}.scales").astype(np.float32),
                         mdl.luts, m, n, x, st(f"{key}.s_in"), None)
    if rs is not None:
        y = (y * rs).astype(np.float32)
    rank = info.get("lora_rank")
    if rank:
        A = ste(f"lora.{layer}.{sub}.A").astype(np.float32)
        B = ste(f"lora.{layer}.{sub}.B").astype(np.float32)
        y = (y + lc.lora_apply(x, A, B)).astype(np.float32)
    return y


def expert_side_case(mdl, st, meta, layer, eid, side):
    """One gu/dn matrix of one expert, hot slab or cold blob."""
    exp = meta["experts"]
    H, I = exp["hidden_size"], exp["intermediate_size"]
    gu_rows, gu_cols, dn_rows, dn_cols = 2 * I, H, H, I
    rows, cols = (gu_rows, gu_cols) if side == "gu" else (dn_rows, dn_cols)
    slot = st(f"exp.{side}.hot_slot")[eid]
    x = mdl.x(cols)
    if slot >= 0:
        fmt = ID_TO_FMT[int(st(f"exp.{side}.fmt")[eid])]
        codes = st(f"exp.{side}.{fmt}.codes")[slot]
        scales = st(f"exp.{side}.{fmt}.scales")[slot].astype(np.float32)
        s_out = lc.unpack_signs(st(f"exp.{side}.{fmt}.s_out_bits")[slot], rows)
        if side == "gu":
            s_in = st("exp.gu.s_in").astype(np.int8)
        else:
            s_in = lc.unpack_signs(st(f"exp.{side}.{fmt}.s_in_bits")[slot], cols)
        y = apply_packed(fmt, codes, scales, mdl.luts, rows, cols, x, s_in, s_out)
    else:
        e = exp["cold_index"][str(eid)]
        with open(os.path.join(mdl.path, exp["cold_file"]), "rb") as raw:
            raw.seek(e["offset"])
            blob = raw.read(e["nbytes"])
        pos, parts = 0, {}
        for p in e["parts"]:
            dt = {"uint8": np.uint8, "int8": np.int8, "int32": np.int32,
                  "float16": np.float16, "float32": np.float32}[p["dtype"]]
            parts[(p["side"], p["name"])] = np.frombuffer(
                blob, dt, count=p["nbytes"] // np.dtype(dt).itemsize, offset=pos
            ).reshape(p["shape"]).copy()
            pos += p["nbytes"]
        fmt = e[f"{side}_fmt"]
        codes = parts[(side, "codes")].view(np.uint32)
        scales = parts[(side, "scales")].astype(np.float32)
        s_out = lc.unpack_signs(parts[(side, "s_out_bits")], rows)
        s_in = st("exp.gu.s_in").astype(np.int8) if side == "gu" \
            else lc.unpack_signs(parts[(side, "s_in_bits")], cols)
        y = apply_packed(fmt, codes, scales, mdl.luts, rows, cols, x, s_in, s_out)
    return cols, rows, x, y


def rows_case(mdl, kind, row):
    """Embedding / LM-head row: bucket row, decoded then rotated with b<s>.s_in."""
    name = "embed" if kind == 0 else "head"
    st = lc.st_open(os.path.join(mdl.path, f"{name}_packed.safetensors"))
    meta = json.load(open(os.path.join(mdl.path, f"{name}_meta.json")))
    D = int(meta["shape"][1])
    kb = int(st("row_to_bucket")[row])
    local = int(st("row_to_local")[row])
    fmt = meta["buckets"][kb]["fmt"]
    if fmt == "fp16":
        y = st(f"b{kb}.dense")[local].astype(np.float32)
    else:
        codes = st(f"b{kb}.codes")[local:local + 1]
        scales = st(f"b{kb}.scales")[local:local + 1].astype(np.float32)
        Q = lc.decode(fmt, codes, scales, mdl.luts, 1, D)
        y = lc.rht_out(Q[0], st(f"b{kb}.s_in"))
    return D, y.astype(np.float32)


def ple_case(mdl, row):
    """PLE n-gram row through the index math, decoded then rotated with b<s>.s_in."""
    pm = json.load(open(os.path.join(mdl.path, "ple_ngram_meta.json")))
    st = lc.st_open(os.path.join(mdl.path, "ple_ngram_meta.safetensors"))
    idx = np.memmap(os.path.join(mdl.path, "ple_ngram_index.bin"), np.uint8, "r",
                    shape=(pm["num_rows"],))
    nblk = (pm["num_rows"] + pm["block_rows"] - 1) // pm["block_rows"]
    pre = np.memmap(os.path.join(mdl.path, "ple_ngram_index.bin"), np.uint32, "r",
                    offset=pm["num_rows"], shape=(nblk, pm["n_buckets"]))
    kb = int(idx[row])
    b = pm["buckets"][kb]
    start = (int(row) >> 12) << 12
    loc = int(pre[int(row) >> 12, kb]) + int(np.count_nonzero(np.asarray(idx[start:row]) == kb))
    off = int(b["byte_offset"]) + loc * int(b["row_bytes"])
    fd = os.open(os.path.join(mdl.path, "ple_ngram.bin"), os.O_RDONLY)
    try:
        raw = os.pread(fd, int(b["row_bytes"]), off)
    finally:
        os.close(fd)
    D = int(pm["dim"])
    codes = np.frombuffer(raw[:-2], np.uint8).view(np.uint32).reshape(1, -1)
    scales = np.frombuffer(raw[-2:], np.float16).astype(np.float32)
    Q = lc.decode(b["fmt"], codes, scales, mdl.luts, 1, D)
    y = lc.rht_out(Q[0], st(f"b{kb}.s_in"))
    return D, y.astype(np.float32)


def write_case(f, name, kind, layer, arg0, arg1, x, y):
    f.write(name.encode()[:63].ljust(64, b"\0"))
    f.write(struct.pack("<6I", kind, layer, arg0 & 0xFFFFFFFF, arg1, len(x), len(y)))
    f.write(np.asarray(x, np.float32).tobytes())
    f.write(np.asarray(y, np.float32).tobytes())


def build(mdl, out):
    n = 0
    ste = mdl.steering()
    for layer in (0, 1):
        st, meta = mdl.layer(layer)
        for sub, info in meta["linears"].items():
            m, ncols = info["shape"]
            x = mdl.x(ncols)
            y = linear_case(mdl, st, meta, ste, layer, sub, x)
            write_case(out, sub, 0, layer, 0, 0, x, y)
            n += 1

        exp = meta["experts"]
        gslot, dslot = st("exp.gu.hot_slot"), st("exp.dn.hot_slot")
        hot = [i for i in range(len(gslot)) if gslot[i] >= 0]
        cold = [int(k) for k in exp["cold_index"].keys()]
        picks = hot[:1] + hot[len(hot) // 2:len(hot) // 2 + 1] + cold[:1] + cold[len(cold) // 2:len(cold) // 2 + 1]
        for eid in picks:
            for side in (0, 1):
                ncols, nrows, x, y = expert_side_case(mdl, st, meta, layer, eid, "gu" if side == 0 else "dn")
                write_case(out, f"exp.{'gu' if side == 0 else 'dn'}.e{eid}", 1, layer, eid, side, x, y)
                n += 1

    # rows: the embedding and the LM head, one row per bucket we can reach
    for kind, name in ((0, "embed"), (1, "head")):
        st = lc.st_open(os.path.join(mdl.path, f"{name}_packed.safetensors"))
        r2b = np.asarray(st("row_to_bucket"))
        for kb in sorted(set(r2b.tolist())):
            row = int(np.flatnonzero(r2b == kb)[0])
            D, y = rows_case(mdl, kind, row)
            write_case(out, f"{name}.b{kb}.r{row}", 2, 0, row, kind,
                       np.zeros(0, np.float32), y)
            n += 1

    # PLE: one row per bucket used by the released table
    pm = json.load(open(os.path.join(mdl.path, "ple_ngram_meta.json")))
    idx = np.memmap(os.path.join(mdl.path, "ple_ngram_index.bin"), np.uint8, "r",
                    shape=(pm["num_rows"],))
    for kb in range(pm["n_buckets"]):
        where = np.flatnonzero(np.asarray(idx[: 1 << 22]) == kb)
        if not len(where):
            continue
        row = int(where[len(where) // 2])
        D, y = ple_case(mdl, row)
        write_case(out, f"ple.b{kb}.r{row}", 3, 0, row, 0, np.zeros(0, np.float32), y)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--keep", default="/tmp/opencode/lamq_forward.bin")
    args = ap.parse_args()

    mdl = Model(args.model_dir)
    os.makedirs(os.path.dirname(args.keep), exist_ok=True)
    with open(args.keep, "wb") as f:
        f.write(b"LAMQFWD1" + struct.pack("<II", 1, 0))
        n = build(mdl, f)
        f.seek(12)
        f.write(struct.pack("<I", n))
    print(f"wrote {args.keep} ({n} cases, {os.path.getsize(args.keep) >> 20} MiB)")

    exe = os.path.join(HERE, "lamq_forward")
    if not os.path.exists(exe):
        sys.exit(f"missing {exe}; run: make {os.path.relpath(exe)}")
    sys.exit(subprocess.run([exe, args.model_dir, args.keep]).returncode)


if __name__ == "__main__":
    main()
