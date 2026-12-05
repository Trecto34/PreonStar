#!/usr/bin/env python3
"""Host parity test for the LookAtMyQuant packed codecs.

Decodes real tensors of a `qwen4-packed-1-split` directory with a numpy
reference (the same math as runtime_cuda/qwen4/codec.py and
runtime_cuda/inkling/formats.py), writes them to a flat golden file, then
runs the `make tests/lamq_codec` binary, which decodes the same bytes in C and
must produce bit-identical matvec outputs before any Vulkan kernel is written.

usage: tests/lamq_codec.py MODEL_DIR [--keep GOLDEN]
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


# ---------------------------------------------------------------- container

def st_open(path):
    """Minimal safetensors reader: returns name -> array (copies, files are small)."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    n = int.from_bytes(mm[:8].tobytes(), "little")
    hdr = json.loads(mm[8:8 + n].tobytes())
    base = 8 + n
    dtypes = {"F32": np.float32, "F16": np.float16, "I32": np.int32,
              "I8": np.int8, "U8": np.uint8, "I64": np.int64}
    meta = {k: v for k, v in hdr.items() if k != "__metadata__"}

    def get(name):
        e = meta[name]
        a, b = e["data_offsets"]
        raw = mm[base + a:base + b].tobytes()
        if e["dtype"] == "BF16":   # the dense embed/head bucket packs BF16 rows
            u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(e["shape"]).copy()
        return np.frombuffer(raw, dtype=dtypes[e["dtype"]]).reshape(e["shape"]).copy()
    get.meta = meta
    return get


# -------------------------------------------------- reference decoders (numpy)
# decode_trellis / unpack_lm / fwht / unpack_signs are copied from
# runtime_cuda/qwen4/codec.py (MIT, ShinMegamiBoson/lookatmyquant).

def unpack_signs(bits, n):
    b = np.unpackbits(np.asarray(bits, np.uint8), axis=-1, bitorder="little")
    return np.where(b[..., :n] > 0, np.int8(1), np.int8(-1))


def fwht(x):
    y = np.asarray(x, np.float32).copy()
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], -1, 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2).reshape(x.shape)
        h <<= 1
    return y * np.float32(1.0 / math.sqrt(n))


def decode_trellis(codes, scales, lut, n, k):
    u = np.ascontiguousarray(codes).view(np.uint32).astype(np.uint64)
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), np.uint64)], axis=-1)
    bp = (n - 1 - np.arange(n, dtype=np.int64)) * k
    wi, off = bp >> 5, bp & 31
    pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
    states = ((pair >> off.astype(np.uint64)) & np.uint64(4095)).astype(np.int64)
    return lut[states] * scales.astype(np.float32)[..., None]


def unpack_lm(packed, n, bits):
    if bits == 8:
        return packed.astype(np.int64)
    if bits == 4:
        p = packed.astype(np.int64)
        return np.stack([p & 15, (p >> 4) & 15], -1).reshape(-1, n)
    if bits == 6:
        t = packed.astype(np.int64).reshape(-1, n // 4, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        idx = np.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63], -1)
        return idx.reshape(-1, n)
    if bits == 5:
        u = np.ascontiguousarray(packed).view(np.uint32).astype(np.uint64)
        u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), np.uint64)], axis=-1)
        bp = np.arange(n, dtype=np.int64) * 5
        wi, off = bp >> 5, bp & 31
        pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
        return ((pair >> off.astype(np.uint64)) & np.uint64(31)).astype(np.int64)
    raise ValueError(bits)


def decode(fmt, codes, scales, luts, m, n):
    """codes: uint32 words [m, nw] (trellis/lm) or raw bytes for PLE."""
    if fmt.startswith("rtr"):
        return decode_trellis(codes, scales, luts[fmt], n, int(fmt[3:]))
    bits = int(fmt[2:])
    return luts[fmt][unpack_lm(codes.view(np.uint8), n, bits)] * scales.astype(np.float32)[:, None]


# --------------------------------------------------------------- matvec math

def matvec(Q, x):
    """f32 dot products accumulated in input index order (matches the C loop)."""
    y = np.zeros(Q.shape[0], np.float32)
    for i in range(Q.shape[1]):
        y += x[i] * Q[:, i]
    return y


def lora_apply(x, A, B):
    r = A.shape[0]
    dx = np.zeros(r, np.float32)
    for i in range(A.shape[1]):
        dx += x[i] * A[:, i]
    y = np.zeros(B.shape[0], np.float32)
    for j in range(r):
        y += dx[j] * B[:, j]
    return y


def rht_in(x, signs):
    return fwht(x * signs.astype(np.float32))


def rht_out(y, signs):
    return fwht(y) * signs.astype(np.float32)


# ------------------------------------------------------------------ main test

def build_cases(model_dir, luts, out):
    st_l = st_open(os.path.join(model_dir, "layer_00_packed.safetensors"))
    st_s = st_open(os.path.join(model_dir, "steering.safetensors"))
    meta = json.load(open(os.path.join(model_dir, "layer_00_meta.json")))
    st_l1 = st_open(os.path.join(model_dir, "layer_01_packed.safetensors"))
    meta1 = json.load(open(os.path.join(model_dir, "layer_01_meta.json")))
    rng = np.random.default_rng(1234)

    cases = []
    f16 = lambda *s: rng.standard_normal(s, dtype=np.float32) * 0.5

    def golden(name, fmt, codes, scales, sin=None, sout=None, x=None, lora=None, rs=None, n=None):
        m = scales.shape[0]
        if x is None:                       # PLE row: rotate, sign, done
            Q = decode(fmt, codes, scales, luts, m, n)
            y = rht_out(Q[0], sin)
            x = np.zeros(0, np.float32)
        else:
            n = x.shape[0]
            Q = decode(fmt, codes, scales, luts, m, n)
            xr = rht_in(x, sin) if sin is not None else x
            y = matvec(Q, xr)
            if sout is not None:
                y = rht_out(y, sout)
            if rs is not None:
                y *= rs
            if lora is not None:
                y += lora_apply(x, lora[0].astype(np.float32), lora[1].astype(np.float32))
        cases.append((name, fmt, codes, scales, sin, sout, x, lora, rs, y))
        return y

    def lin(sub, x, lora=False, layer=0):
        stx, meta_l = (st_l, meta) if layer == 0 else (st_l1, meta1)
        info = meta_l["linears"][sub]
        fmt, (m, n) = info["fmt"], info["shape"]
        c = stx(f"lin.{sub}.codes")
        s = stx(f"lin.{sub}.scales").astype(np.float32)
        sin = stx(f"lin.{sub}.s_in")
        LB = None
        if lora and info.get("lora_rank"):
            A = st_s(f"lora.{layer}.{sub}.A").astype(np.float32)
            B = st_s(f"lora.{layer}.{sub}.B").astype(np.float32)
            LB = (A, B)
        return golden(f"lin.{sub}", fmt, c, s, sin=sin, x=x, lora=LB)

    big = f16(2048)
    lin("mlp.shared_expert.gate_proj", big, lora=True)          # lm8 + LoRA
    lin("mlp.shared_expert.down_proj", f16(512), lora=True)     # lm8, n=512
    lin("linear_attn.in_proj_qkv", big)                         # rtr3
    lin("mlp_hyper_connection.input_mix_weight_down", f16(8192))  # lm5
    lin("linear_attn.out_proj", f16(4096), lora=True)           # lm6
    lin("mlp_hyper_connection.input_mix_weight_up", f16(256))   # lm8, n=256
    lin("linear_attn.in_proj_z", big, lora=True, layer=1)       # rtr4 + LoRA

    # hot experts: slab 0 of each format, plus the shared gu input rotation
    gu_sin = st_l("exp.gu.s_in")
    gu_fmt = "rtr2"
    c = st_l(f"exp.gu.{gu_fmt}.codes")[0]
    s = st_l(f"exp.gu.{gu_fmt}.scales")[0].astype(np.float32)
    so = unpack_signs(st_l(f"exp.gu.{gu_fmt}.s_out_bits")[0], 1024)
    golden("exp.hot.gu.rtr2", gu_fmt, c, s, sin=gu_sin, sout=so, x=big)

    for df in ("rtr2", "rtr3"):
        c = st_l(f"exp.dn.{df}.codes")[0]
        s = st_l(f"exp.dn.{df}.scales")[0].astype(np.float32)
        si = unpack_signs(st_l(f"exp.dn.{df}.s_in_bits")[0], 512)
        so = unpack_signs(st_l(f"exp.dn.{df}.s_out_bits")[0], 2048)
        golden(f"exp.hot.dn.{df}", df, c, s, sin=si, sout=so, x=f16(512))

    # cold expert 0 straight out of cold.bin
    exp = meta["experts"]
    e = exp["cold_index"]["0"]
    with open(os.path.join(model_dir, exp["cold_file"]), "rb") as raw:
        raw.seek(e["offset"])
        blob = raw.read(e["nbytes"])
    pos = 0
    parts = {}
    for p in e["parts"]:
        dt = {"uint8": np.uint8, "int8": np.int8, "int32": np.int32,
              "float16": np.float16, "float32": np.float32}[p["dtype"]]
        parts[(p["side"], p["name"])] = np.frombuffer(blob, dt, count=p["nbytes"] // np.dtype(dt).itemsize,
                                                      offset=pos).reshape(p["shape"]).copy()
        pos += p["nbytes"]
    gu = parts[("gu", "codes")].view(np.uint32)
    golden(f"exp.cold.gu.{e['gu_fmt']}", e["gu_fmt"], gu, parts[("gu", "scales")].astype(np.float32),
           sin=st_l("exp.gu.s_in"),
           sout=unpack_signs(parts[("gu", "s_out_bits")], 1024), x=big)
    dn = parts[("dn", "codes")].view(np.uint32)
    golden(f"exp.cold.dn.{e['dn_fmt']}", e["dn_fmt"], dn, parts[("dn", "scales")].astype(np.float32),
           sin=unpack_signs(parts[("dn", "s_in_bits")], 512),
           sout=unpack_signs(parts[("dn", "s_out_bits")], 2048), x=f16(512))

    # PLE rows: one lm4 bucket, one trellis bucket, through the index math
    pm = json.load(open(os.path.join(model_dir, "ple_ngram_meta.json")))
    st_p = st_open(os.path.join(model_dir, "ple_ngram_meta.safetensors"))
    idx = np.memmap(os.path.join(model_dir, "ple_ngram_index.bin"), np.uint8, "r",
                    shape=(pm["num_rows"],))
    nblk = (pm["num_rows"] + pm["block_rows"] - 1) // pm["block_rows"]
    pre = np.memmap(os.path.join(model_dir, "ple_ngram_index.bin"), np.uint32, "r",
                    offset=pm["num_rows"], shape=(nblk, pm["n_buckets"]))
    bin_fd = os.open(os.path.join(model_dir, "ple_ngram.bin"), os.O_RDONLY)
    for kb in (0, 8):
        bid = np.flatnonzero(np.asarray(idx) == kb)
        r = int(bid[len(bid) // 2])                              # an arbitrary row of this bucket
        b = pm["buckets"][kb]
        start = (r >> 12) << 12
        loc = int(pre[r >> 12, kb]) + int(np.count_nonzero(np.asarray(idx[start:r]) == kb))
        off = int(b["byte_offset"]) + loc * int(b["row_bytes"])
        row = os.pread(bin_fd, int(b["row_bytes"]), off)
        fmt = b["fmt"]
        codes = np.frombuffer(row[:-2], np.uint8).view(np.uint32).reshape(1, -1)
        scale = np.frombuffer(row[-2:], np.float16).reshape(1)
        sin = st_p(f"b{kb}.s_in")
        golden(f"ple.bucket{kb}.{fmt}", fmt, codes, scale.astype(np.float32),
               sin=sin, x=None, n=128)
    os.close(bin_fd)

    for name, fmt, codes, scales, sin, sout, x, lora, rs, y in cases:
        m = scales.shape[0]
        kind = 2 if x.size == 0 else 0
        n = 128 if kind == 2 else x.shape[0]
        if len(y) != (n if kind == 2 else m):
            raise AssertionError(f"{name}: expected length {len(y)}")
        k = int(fmt[3:]) if fmt.startswith("rtr") else int(fmt[2:])
        flags = (1 if sout is not None else 0) | (2 if sin is not None else 0) | \
                (4 if lora is not None else 0) | (8 if rs is not None else 0) | \
                (16 if fmt.startswith("rtr") else 0)
        rank = 0 if lora is None else lora[0].shape[0]
        cb = np.ascontiguousarray(codes)
        cb = cb.view(np.uint32) if cb.dtype == np.uint8 else np.ascontiguousarray(cb, np.uint32)
        if cb.size != m * (n * k // 32):
            raise AssertionError(f"{name}: {cb.size} words != {m * (n * k // 32)}")
        out.write(name.encode()[:31].ljust(32, b"\0") +
                  struct.pack("<8I", kind, m, n, k, flags, rank, 0, 0))
        out.write(cb.view(np.uint8).tobytes())
        out.write(np.asarray(scales, np.float16).tobytes())
        if sin is not None:
            out.write(np.asarray(sin, np.int8).tobytes())
        if sout is not None:
            out.write(np.asarray(sout, np.int8).tobytes())
        out.write(np.asarray(x if x.size else np.zeros(n, np.float32), np.float32).tobytes())
        if lora is not None:
            out.write(np.asarray(lora[0], np.float32).tobytes())
            out.write(np.asarray(lora[1], np.float32).tobytes())
        if rs is not None:
            out.write(np.asarray(rs, np.float32).tobytes())
        out.write(np.asarray(y, np.float32).tobytes())
    return len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--keep", default="/tmp/opencode/lamq_golden.bin")
    args = ap.parse_args()

    st = st_open(os.path.join(args.model_dir, "luts.safetensors"))
    luts = {k: st(k).astype(np.float32) for k in st.meta}

    os.makedirs(os.path.dirname(args.keep), exist_ok=True)
    with open(args.keep, "wb") as f:
        f.write(b"LAMQPAR1" + struct.pack("<II", 1, 0))
        for name in ("lm4", "lm5", "lm6", "lm8", "rtr1", "rtr2", "rtr3", "rtr4"):
            t = np.ascontiguousarray(luts[name], np.float32)
            f.write(struct.pack("<I", t.size))
            f.write(t.tobytes())
        n = build_cases(args.model_dir, luts, f)
        f.seek(12)
        f.write(struct.pack("<I", n))
    print(f"wrote {args.keep} ({n} cases, {os.path.getsize(args.keep) >> 20} MiB)")

    exe = os.path.join(HERE, "lamq_codec")
    if not os.path.exists(exe):
        sys.exit(f"missing {exe}; run: make {os.path.relpath(exe)}")
    sys.exit(subprocess.run([exe, args.keep]).returncode)


if __name__ == "__main__":
    main()
