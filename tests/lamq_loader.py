#!/usr/bin/env python3
"""Independent manifest for a LookAtMyQuant container, to diff against p36_lamq.

Rebuilds the tensor table, resolved linears and per-expert descriptors straight
from the JSON metas and safetensors headers (no C code, no torch) and compares
the text with tests/lamq_loader output.

usage: tests/lamq_loader.py MODEL_DIR [--binary PATH]
"""
import json
import math
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FMT_ID = {"rtr1": 0, "rtr2": 1, "rtr3": 2, "rtr4": 3, "lm4": 4, "lm5": 5,
          "lm6": 6, "lm8": 7, "nvfp4r": 8, "fp16": 9, "mean": 10, "zero": 11}
ID_FMT = {v: k for k, v in FMT_ID.items()}
BITS = {"rtr1": 1, "rtr2": 2, "rtr3": 3, "rtr4": 4, "lm4": 4, "lm5": 5,
        "lm6": 6, "lm8": 8, "nvfp4r": 4, "fp16": 16}


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def st_array(path, header, base, name):
    import numpy as np
    e = header[name]
    dt = {"U8": np.uint8, "I8": np.int8, "F16": np.float16, "BF16": np.uint16,
          "F32": np.float32, "I32": np.int32, "I64": np.int64}[e["dtype"]]
    a, b = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    return np.frombuffer(raw, dt).reshape(e["shape"])


def fmt_name(fmt_id):
    return ID_FMT.get(fmt_id, "?")


def code_bytes(fmt, rows, cols):
    if fmt == "fp16":
        return rows * cols * 2
    words = (cols * BITS[fmt] + 31) // 32
    return words * 4 * rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0]
    binary = os.path.join(HERE, "lamq_loader")
    if "--binary" in sys.argv:
        binary = sys.argv[sys.argv.index("--binary") + 1]

    cfg = json.load(open(os.path.join(model, "config.json")))
    tc = cfg.get("text_config", cfg)
    H = tc["hidden_size"]
    I = tc["moe_intermediate_size"]
    E = tc["num_experts"]
    V = tc["vocab_size"]
    lines = [f"LAMQ {tc['num_hidden_layers']} {H} {I} {E} {V}"]
    steam, _ = st_header(os.path.join(model, "steering.safetensors"))

    for li in range(tc["num_hidden_layers"]):
        meta = json.load(open(os.path.join(model, f"layer_{li:02d}_meta.json")))
        pack = os.path.join(model, f"layer_{li:02d}_packed.safetensors")
        hdr, base = st_header(pack)

        tensors = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        linears = list(meta["linears"].keys())
        lines.append(f"L{li:02d} N {len(tensors)} {len(linears)}")
        for name, t in tensors:
            shape = ",".join(str(s) for s in t["shape"])
            nbytes = t["data_offsets"][1] - t["data_offsets"][0]
            lines.append(f"L{li:02d} T {name} {t['dtype']} {shape} {nbytes} "
                         f"{base + t['data_offsets'][0]}")
        for sub, info in meta["linears"].items():
            fmt = info["fmt"]
            m, n = info["shape"]
            key = "dense" if fmt == "fp16" else "codes"
            codes_off = base + hdr[f"lin.{sub}.{key}"]["data_offsets"][0]
            sc = hdr.get(f"lin.{sub}.scales")
            scale_off = base + sc["data_offsets"][0] if sc else -1
            ta = steam.get(f"lora.{li}.{sub}.A")
            lora = ta["shape"][0] if ta else 0
            rs = int(f"stage4_row_scale.{li}.{sub}" in steam)
            lines.append(f"L{li:02d} W {sub} {fmt} {m} {n} {lora} {rs} {codes_off} {scale_off}")

        # Experts: hot slots from the pack, cold blobs from the meta.
        gslot = st_array(pack, hdr, base, "exp.gu.hot_slot")
        dslot = st_array(pack, hdr, base, "exp.dn.hot_slot")
        gfmt = st_array(pack, hdr, base, "exp.gu.fmt")
        dfmt = st_array(pack, hdr, base, "exp.dn.fmt")
        em = meta["experts"]
        gu_rows, gu_cols = 2 * I, H
        dn_rows, dn_cols = H, I
        per = gu_rows + dn_cols + dn_rows
        cold = em.get("cold_index", {})

        for eid in range(E):
            gs, ds = int(gslot[eid]), int(dslot[eid])
            hot = (1 if gs >= 0 else 0) | (2 if ds >= 0 else 0)
            if hot:
                gfmt_s = fmt_name(int(gfmt[eid]))
                dfmt_s = fmt_name(int(dfmt[eid]))
                # Hot slabs are per-format arrays inside the packed file, so the
                # offset is that tensor's file offset plus the slot stride.
                gc = base + hdr[f"exp.gu.{gfmt_s}.codes"]["data_offsets"][0] \
                    + gs * code_bytes(gfmt_s, gu_rows, gu_cols)
                gsc = base + hdr[f"exp.gu.{gfmt_s}.scales"]["data_offsets"][0] + gs * gu_rows * 2
                dc = base + hdr[f"exp.dn.{dfmt_s}.codes"]["data_offsets"][0] \
                    + ds * code_bytes(dfmt_s, dn_rows, dn_cols)
                dsc = base + hdr[f"exp.dn.{dfmt_s}.scales"]["data_offsets"][0] + ds * dn_rows * 2
            else:
                entry = cold[str(eid)]
                pos, part = 0, {}
                for p in entry["parts"]:
                    part[(p["side"], p["name"])] = pos
                    pos += p["nbytes"]
                gfmt_s, dfmt_s = entry["gu_fmt"], entry["dn_fmt"]
                off = entry["offset"]
                gc = off + part[("gu", "codes")]
                gsc = off + part[("gu", "scales")]
                dc = off + part[("dn", "codes")]
                dsc = off + part[("dn", "scales")]
            gsin = 0
            gsout = H + eid * per
            dsin = gsout + gu_rows
            dsout = dsin + dn_cols
            lines.append(f"L{li:02d} X {eid} {hot} {gfmt_s} {dfmt_s} "
                         f"{gc} {gsc} {gsin} {gsout} {dc} {dsc} {dsin} {dsout}")

    # PLE buckets and the two row maps.
    pm = json.load(open(os.path.join(model, "ple_ngram_meta.json")))
    for i, b in enumerate(pm["buckets"]):
        lines.append(f"P {i} {b['fmt']} {b['rows']} {b['row_bytes']} {b['byte_offset']}")

    maps = {}
    for pack, tag in (("embed_packed.safetensors", "E"), ("head_packed.safetensors", "H")):
        hdr, base = st_header(os.path.join(model, pack))
        maps[tag] = (st_array(os.path.join(model, pack), hdr, base, "row_to_bucket"),
                     st_array(os.path.join(model, pack), hdr, base, "row_to_local"))
    for r in range(0, V, 4093):
        for tag in ("E", "H"):
            rtb, rtl = maps[tag]
            lines.append(f"{tag} {r} {int(rtb[r])} {int(rtl[r])}")

    num_rows = pm["num_rows"]
    blk = pm["block_rows"]
    nb = pm["n_buckets"]
    ib = os.path.join(model, "ple_ngram_index.bin")
    with open(ib, "rb") as f:
        ids = f.read(num_rows)
        pre = f.read()
    for r in (0, num_rows // 2, num_rows - 1):
        b = ids[r]
        block = r // blk
        val = struct.unpack_from("<I", pre, (block * nb + b) * 4)[0]
        prev = sum(1 for x in ids[block * blk:r] if x == b)
        lines.append(f"R {r} {b} {val + prev}")

    lines.append(f"OK layers={tc['num_hidden_layers']} luts=67008B")

    got = subprocess.run([binary, model], capture_output=True, text=True)
    if got.returncode != 0:
        sys.stderr.write(got.stderr[-4000:])
        return 1
    want = lines
    have = got.stdout.splitlines()
    for i in range(max(len(want), len(have))):
        w = want[i] if i < len(want) else "<missing>"
        h = have[i] if i < len(have) else "<missing>"
        if w != h:
            print(f"line {i+1} differs:\n  py   {w}\n  c    {h}")
            return 1
    print(f"manifest matches ({len(want)} lines, {tc['num_hidden_layers']} layers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
