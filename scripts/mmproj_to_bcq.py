#!/usr/bin/env python3
"""Convert a CLIP/Qwen3-VL/Inkling-2-Mini mmproj GGUF into a BCQ-native q8r safetensors sidecar.

Why this helps on Qwen4-35B-A3B:
  - In llama.cpp's mmproj-Qwen4-35B-A3B-Q8_0.gguf (585.7 MiB), all 27
    v.blk.*.ffn_down.weight tensors (4304 x 1152) stay in F16 (255.3 MiB, 43.6%)
    because 4304 % 32 != 0, and run on the naive scalar-F32 vision_matmul_f16 shader.
  - Zero-padding ffn_up out_dim / bias and ffn_down in_dim from 4304 -> 4352 (+1.1%)
    lets every 2D projection use BCQ q8r (K % 128 == 0) and execute on PreonStar's
    128x64x32 LDS-tiled f16vec2 bcq_dense_q8r_mm shader (direct F32 input, no wht32).
  - v.patch_embd.weight* are converted to F16 (lossless enough for RGB conv filters,
    saves 3.4 MiB); 1D biases/norms and v.position_embd.weight remain F32.

Usage:
  python3 scripts/mmproj_to_bcq.py <input.gguf> <output.safetensors>
"""

import argparse
import json
import math
import os
import struct
import sys
import numpy as np


GGUF_READ_TYPES = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30

CODEC_Q6R = 7
CODEC_Q8R = 8


def read_gguf_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_gguf_val(f, t):
    if t == 8:
        return read_gguf_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        return [read_gguf_val(f, et) for _ in range(cnt)]
    fmt = GGUF_READ_TYPES[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def load_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        kv = {}
        for _ in range(nkv):
            k = read_gguf_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = read_gguf_val(f, t)
        tensors = []
        for _ in range(nt):
            name = read_gguf_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, dims, tt, off))
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_base = (pos + align - 1) & ~(align - 1)
    return kv, tensors, data_base


def read_tensor_f32(f, data_base, dims, tt, off):
    ne = 1
    for d in dims:
        ne *= d
    f.seek(data_base + off)
    if tt == GGML_F32:
        arr = np.frombuffer(f.read(ne * 4), dtype=np.float32).copy()
    elif tt == GGML_F16:
        arr = np.frombuffer(f.read(ne * 2), dtype=np.float16).astype(np.float32)
    elif tt == GGML_BF16:
        u16 = np.frombuffer(f.read(ne * 2), dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
    elif tt == GGML_Q8_0:
        if ne % 32 != 0:
            raise ValueError(f"Q8_0 element count {ne} not divisible by 32")
        nb = ne // 32
        raw = np.frombuffer(f.read(nb * 34), dtype=np.uint8).reshape(nb, 34)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
        q = raw[:, 2:].copy().view(np.int8).astype(np.float32)     # [nb, 32]
        arr = (d * q).reshape(-1)
    else:
        raise ValueError(f"unsupported GGML tensor type {tt}")
    # GGUF dims are innermost-first (in_dim, out_dim); reshape to [out_dim, in_dim] for 2D.
    if len(dims) == 2:
        in_dim, out_dim = dims
        return arr.reshape(out_dim, in_dim)
    if len(dims) == 1:
        return arr
    # Keep patch_embd [out, c, h, w] flattened logically as [out, c*h*w]
    return arr


def pad128(n):
    return (n + 127) & ~127


def pack_q8r(w_f32):
    """Pack [N, K] float32 matrix into BCQ q8r layout matching bcq_pack.py & bcq_dense_q8r_mm.comp.

    Returns (blob_bytes, sc_off_words, rel_l2).
    """
    N, K = w_f32.shape
    if K % 128 != 0:
        raise ValueError(f"q8r requires K % 128 == 0, got K={K}")
    ng = K // 128
    wg = w_f32.reshape(N, ng, 128)
    amax = np.max(np.abs(wg), axis=2)
    scales_f16 = (amax / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe = np.where(scales_f32 > 0.0, scales_f32, 1.0)
    q = np.rint(wg / safe[:, :, None])
    q = np.where(scales_f32[:, :, None] > 0.0, q, 0.0)
    q_i8 = np.clip(q, -127.0, 127.0).astype(np.int8)

    # Measure reconstruction error
    recon = q_i8.astype(np.float32) * scales_f32[:, :, None]
    num = np.linalg.norm((recon - wg).reshape(-1))
    den = np.linalg.norm(wg.reshape(-1)) + 1e-12
    rel_l2 = float(num / den)

    codes_bytes = np.ascontiguousarray(q_i8).view(np.uint8).tobytes()
    scales_bytes = np.ascontiguousarray(scales_f16).view(np.uint16).tobytes()
    assert len(codes_bytes) % 4 == 0
    sc_off_words = len(codes_bytes) // 4
    blob = codes_bytes + scales_bytes
    if len(blob) % 4:
        blob += b"\x00" * (4 - len(blob) % 4)
    return blob, sc_off_words, 0, 1, rel_l2


def xcoal_k_map_32(K):
    """Exact match to bcq_pack.py xcoal_k_map(K, 'q6r') (W=32, ppw=4, xpl=4)."""
    W, ppw, xpl = 32, 4, 4
    nl = K // W
    lpr = math.gcd(32, nl)
    xcoal = (K % (lpr * W) == 0)
    li = np.arange(nl, dtype=np.int64)[:, None, None]
    q = np.arange(4, dtype=np.int64)[None, :, None]
    p = np.arange(ppw, dtype=np.int64)[None, None, :]
    e = q
    sp = p
    if xcoal:
        G = ((li // lpr) * xpl + e) * lpr + (li % lpr)
    else:
        G = li * xpl + e
    k0 = G * 8 + 2 * sp
    k1 = k0 + 1
    return k0, k1, (lpr if xcoal else 1)


def xcoal_groups_32(K):
    """Exact match to bcq_pack.py xcoal_groups(K, 'q6r') (W=32, XPL=4)."""
    W, XPL = 32, 4
    nl = K // W
    lpr = math.gcd(32, nl)
    if K % (lpr * W):
        return np.arange(K, dtype=np.int64) // 128
    T = K // (lpr * W)
    g = np.empty(K, dtype=np.int64)
    for t in range(T):
        for j in range(lpr):
            li = t * lpr + j
            for e in range(XPL):
                xg = (t * XPL + e) * lpr + j
                g[xg * 8:(xg + 1) * 8] = li * W // 128
    return g


def pack_q6r(w_f32):
    """Pack [N, K] float32 matrix into BCQ XCOAL q6r layout matching bcq_pack.py & bcq_dense_q6r_mm.comp.

    Uses XCOAL scale grouping (xcoal_groups_32) so every 4 consecutive li lanes share one f16 scale.
    Returns (blob_bytes, sc_off_words, hi_off_words, lpr, rel_l2).
    """
    N, K = w_f32.shape
    if K % 128 != 0:
        raise ValueError(f"q6r requires K % 128 == 0, got K={K}")
    ng = K // 128
    grp = xcoal_groups_32(K)
    k0, k1, lpr = xcoal_k_map_32(K)
    nl = k0.shape[0]

    # Group weights by their XCOAL scale group (4 consecutive li lanes -> 128 elems -> 1 scale).
    g_cols = np.concatenate([k0, k1], axis=-1).reshape(nl, 32).reshape(ng, 128)
    wg = w_f32[:, g_cols]  # [N, ng, 128]
    amax = np.max(np.abs(wg), axis=2)
    scales_f16 = (amax / 31.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)  # [N, ng]

    sc_per_col = scales_f32[:, grp]  # [N, K]
    safe = np.where(sc_per_col > 0.0, sc_per_col, 1.0)
    q_s = np.rint(w_f32 / safe)
    q_s = np.where(sc_per_col > 0.0, q_s, 0.0)
    q_s = np.clip(q_s, -31.0, 31.0)
    codes_u8 = (q_s.astype(np.int16) + 32).astype(np.uint8)

    recon = (codes_u8.astype(np.float32) - 32.0) * sc_per_col
    num = np.linalg.norm((recon - w_f32).reshape(-1))
    den = np.linalg.norm(w_f32.reshape(-1)) + 1e-12
    rel_l2 = float(num / den)

    c0 = codes_u8[:, k0].astype(np.uint32)
    c1 = codes_u8[:, k1].astype(np.uint32)
    s_lo = (np.arange(4, dtype=np.uint32) * 4)[None, None, None, :]
    w_lo = np.bitwise_or.reduce(((c0 & 15) << s_lo) | ((c1 & 15) << (16 + s_lo)), axis=-1)
    code_u32 = np.ascontiguousarray(w_lo, dtype=np.uint32).reshape(-1)
    hi_off = len(code_u32)

    h0 = (c0 >> 4) & 3
    h1 = (c1 >> 4) & 3
    h_pair = np.zeros((N, nl, 2), dtype=np.uint32)
    for q in range(4):
        widx = q // 2
        qoff = (q % 2) * 8
        for p in range(4):
            sh = qoff + 2 * p
            h_pair[:, :, widx] |= (h0[:, :, q, p] << sh) | (h1[:, :, q, p] << (16 + sh))
    hi_u32 = np.ascontiguousarray(h_pair, dtype=np.uint32).reshape(-1)
    sc_off = hi_off + len(hi_u32)

    sc_u16 = np.ascontiguousarray(scales_f16, dtype=np.float16).view(np.uint16).reshape(-1)
    if len(sc_u16) & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype=np.uint16)])
    sc_u32 = sc_u16.view(np.uint32)

    blob_u32 = np.concatenate([code_u32, hi_u32, sc_u32])
    rem = len(blob_u32) % 16
    if rem:
        blob_u32 = np.concatenate([blob_u32, np.zeros(16 - rem, dtype=np.uint32)])
    return blob_u32.tobytes(), int(sc_off), int(hi_off), int(lpr), rel_l2


def should_quantize_q8r(name, dims):
    if not name.endswith(".weight") and not name.startswith("v.patch_embd.weight"):
        return False
    if name == "v.position_embd.weight":
        return False
    if len(dims) == 4 and name.startswith("v.patch_embd.weight"):
        return (int(dims[0]) * int(dims[1]) * int(dims[2])) % 128 == 0
    if len(dims) != 2:
        return False
    return (
        name.startswith("v.blk.") and (
            ".attn_" in name or ".ffn_up." in name or ".ffn_down." in name
        )
    ) or name.startswith("mm.")


def write_safetensors(out_path, metadata, items):
    """Write safetensors with 64-byte-aligned header end and 64-byte-aligned tensor offsets."""
    # items: list of (name, dtype_str, shape_list, raw_bytes)
    header = {"__metadata__": metadata}
    cur = 0
    aligned_chunks = []
    for name, dtype, shape, raw in items:
        pad = (64 - (cur % 64)) % 64
        if pad:
            aligned_chunks.append(b"\x00" * pad)
            cur += pad
        start = cur
        end = cur + len(raw)
        aligned_chunks.append(raw)
        cur = end
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header so (8 + len(hdr_bytes)) is a multiple of 64 bytes (valid JSON whitespace).
    rem = (8 + len(hdr_bytes)) % 64
    if rem:
        hdr_bytes += b" " * (64 - rem)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in aligned_chunks:
            f.write(ch)
    os.replace(tmp_path, out_path)


def convert(in_path, out_path, codec="q8r"):
    kv, tensors, data_base = load_gguf(in_path)
    proj = kv.get("clip.projector_type") or kv.get("clip.vision.projector_type") or ""
    if kv.get("general.architecture") != "clip" or proj not in ("qwen3vl_merger", "inkling2v"):
        raise ValueError(f"unsupported arch/projector: {kv.get('general.architecture')} / {proj}")

    v_embd = int(kv["clip.vision.embedding_length"])
    v_ff = int(kv["clip.vision.feed_forward_length"])
    v_ff_pad = pad128(v_ff)
    v_layers = int(kv["clip.vision.block_count"])
    v_heads = int(kv["clip.vision.attention.head_count"])
    v_patch = int(kv["clip.vision.patch_size"])
    v_merge = int(kv["clip.vision.spatial_merge_size"])
    v_img = int(kv.get("clip.vision.image_size", 768))
    v_proj_dim = int(kv.get("clip.vision.projection_dim", 2048))
    v_eps = float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    use_gelu = bool(kv.get("clip.use_gelu", True))

    print(f"Converting {in_path} ({os.path.getsize(in_path)/(1024*1024):.1f} MiB) codec={codec}")
    print(f"  projector={proj} layers={v_layers} embd={v_embd} ff={v_ff}->{v_ff_pad} heads={v_heads} proj_dim={v_proj_dim}")

    items = []
    bcq_specs = {}
    q_errs = []
    f16_errs = []
    bytes_by_cat = {"q8r": 0, "q6r": 0, "f16": 0, "f32": 0}

    with open(in_path, "rb") as f:
        for name, dims, tt, off in tensors:
            arr = read_tensor_f32(f, data_base, dims, tt, off)

            if should_quantize_q8r(name, dims):
                if len(dims) == 4:
                    in_dim = int(dims[0] * dims[1] * dims[2])
                    out_dim = int(dims[3])
                    w = arr.reshape(out_dim, in_dim)
                else:
                    in_dim, out_dim = int(dims[0]), int(dims[1])
                    w = arr  # [out_dim, in_dim]
                if ".ffn_up.weight" in name and out_dim != v_ff_pad:
                    wp = np.zeros((v_ff_pad, in_dim), dtype=np.float32)
                    wp[:out_dim, :] = w
                    w = wp
                    out_dim = v_ff_pad
                elif ".ffn_down.weight" in name and in_dim != v_ff_pad:
                    wp = np.zeros((out_dim, v_ff_pad), dtype=np.float32)
                    wp[:, :in_dim] = w
                    w = wp
                    in_dim = v_ff_pad
                if in_dim % 128 != 0:
                    raise ValueError(f"{name}: padded in_dim={in_dim} not multiple of 128")
                use_q6 = (codec == "q6r" and not name.startswith("v.patch_embd.")) or (
                    codec == "hybrid" and (".ffn_up." in name or ".ffn_down." in name)
                )
                if use_q6:
                    blob, sc_off_w, hi_off_w, lpr, rel_l2 = pack_q6r(w)
                    cid = CODEC_Q6R
                    bcq_specs[name] = [cid, in_dim, out_dim, sc_off_w, hi_off_w, lpr]
                    bytes_by_cat["q6r"] += len(blob)
                else:
                    blob, sc_off_w, _hi, _lpr, rel_l2 = pack_q8r(w)
                    cid = CODEC_Q8R
                    bcq_specs[name] = [cid, in_dim, out_dim, sc_off_w]
                    bytes_by_cat["q8r"] += len(blob)
                q_errs.append((rel_l2, name, tt, cid))
                if tt == GGML_F16:
                    f16_errs.append(rel_l2)
                items.append((name, "U8", [len(blob)], blob))
            elif name.startswith("v.patch_embd.weight"):
                # Store patch conv filters in F16 when not divisible by 128 (e.g. Inkling-2-Mini).
                raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
                shape = list(reversed(dims))
                items.append((name, "F16", shape, raw))
                bytes_by_cat["f16"] += len(raw)
            else:
                # 1D biases/norms + v.position_embd.weight stay F32.
                if name.endswith(".ffn_up.bias") and len(arr) != v_ff_pad:
                    bp = np.zeros(v_ff_pad, dtype=np.float32)
                    bp[:len(arr)] = arr
                    arr = bp
                    shape = [v_ff_pad]
                else:
                    shape = list(reversed(dims))
                raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                items.append((name, "F32", shape, raw))
                bytes_by_cat["f32"] += len(raw)

    metadata = {
        "bcq_vision_format": "1",
        "codec": codec,
        "general.architecture": "clip",
        "general.source": os.path.basename(in_path),
        "clip.projector_type": proj,
        "clip.use_gelu": "1" if use_gelu else "0",
        "clip.vision.embedding_length": str(v_embd),
        "clip.vision.feed_forward_length": str(v_ff),
        "clip.vision.feed_forward_padded": str(v_ff_pad),
        "clip.vision.block_count": str(v_layers),
        "clip.vision.attention.head_count": str(v_heads),
        "clip.vision.patch_size": str(v_patch),
        "clip.vision.spatial_merge_size": str(v_merge),
        "clip.vision.image_size": str(v_img),
        "clip.vision.projection_dim": str(v_proj_dim),
        "clip.vision.attention.layer_norm_epsilon": f"{v_eps:.9g}",
        "bcq_specs": json.dumps(bcq_specs, separators=(",", ":")),
    }

    write_safetensors(out_path, metadata, items)
    out_mib = os.path.getsize(out_path) / (1024 * 1024)
    in_mib = os.path.getsize(in_path) / (1024 * 1024)
    q_errs.sort(reverse=True)
    print(f"Wrote {out_path}: {out_mib:.1f} MiB (vs {in_mib:.1f} MiB, {out_mib - in_mib:+.1f} MiB)")
    print(f"  q8r={bytes_by_cat['q8r']/(1024*1024):.1f} MiB, q6r={bytes_by_cat['q6r']/(1024*1024):.1f} MiB, f16={bytes_by_cat['f16']/(1024*1024):.1f} MiB, f32={bytes_by_cat['f32']/(1024*1024):.1f} MiB")
    if q_errs:
        mean_err = sum(e[0] for e in q_errs) / len(q_errs)
        print(f"  relL2: mean={mean_err:.5f}, worst={q_errs[0][0]:.5f} ({q_errs[0][1]}, cid={q_errs[0][3]})")
    if f16_errs:
        print(f"  f16->bcq (ffn_down) relL2: mean={sum(f16_errs)/len(f16_errs):.5f}, max={max(f16_errs):.5f}")


def main():
    ap = argparse.ArgumentParser(description="Convert mmproj GGUF to BCQ-native safetensors.")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--codec", choices=("q8r", "q6r", "hybrid"), default="q8r")
    args = ap.parse_args()
    convert(args.input, args.output, args.codec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
