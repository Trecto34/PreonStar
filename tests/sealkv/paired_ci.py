#!/usr/bin/env python3
"""Paired eval6 deltas vs the reference model that wrote REF (here Q8/Q4 of the same pack).
usage: paired_ci.py META REF TOKENS NAME=FILE.kl [NAME=FILE.kl ...]
Per config, on all tokens and on assistant-turn tokens (report.py's mask): mean KL(ref||x), top-1
agreement, and dNLL = nll_x - nll_ref with a 95% CI over chunks (chunk means, so the CI respects
in-chunk correlation). Stdlib only."""
import array, json, math, struct, sys

meta, ref, tokens = sys.argv[1:4]
m = json.load(open(meta))
ctx, first = m["ctx"], m["first"]
per = ctx - first
with open(ref, "rb") as f:
    assert f.read(8) == b"BCQREF1\0"
    K, nv, nrec = struct.unpack("<iii", f.read(12))
    rs = 8 * K + 4
    raw = f.read()
NREF = [-struct.unpack_from("<f", raw, i * rs + 8 * K)[0] for i in range(len(raw) // rs)]

tj = json.load(open(m.get("tokenizer", "/home/server/bcq-models/qwen4-35b-bcq-short-v3/tokenizer.json")))
sp = {t["content"]: t["id"] for t in tj["added_tokens"]}
IMS, IME, AS = sp["<|im_start|>"], sp["<|im_end|>"], tj["model"]["vocab"]["assistant"]
tb = open(tokens, "rb").read()
T = array.array("i"); T.frombytes(tb[20:])
nch = len(NREF) // per
mask = set()
for c in range(nch):
    t, on = T[c * ctx:(c + 1) * ctx], -1
    for p in range(1, ctx):
        if t[p - 1] == IMS:
            on = p + 2 if t[p] == AS else -1
        elif on >= 0 and p >= on:
            if p >= first:
                mask.add(c * per + p - first)
            if t[p] == IME:
                on = -1


def ci(xs):
    n = len(xs); mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return mu, 1.96 * sd / math.sqrt(n)


def summarize(kl, nll, fl, sel):
    chunks = {}
    for i in sel:
        chunks.setdefault(i // per, []).append(nll[i] - NREF[i])
    d_mu, d_hw = ci([sum(v) / len(v) for v in chunks.values()])
    k_mu, k_hw = ci([sum(kl[i] for i in sel if i // per == c) / len(v) for c, v in chunks.items()])
    return (f"{len(sel):>7,} | {sum(kl[i] for i in sel) / len(sel):.5f} (chunk CI ±{k_hw:.5f}) | "
            f"{100 * sum(fl[i] & 1 for i in sel) / len(sel):.2f}% | {d_mu:+.5f} ± {d_hw:.5f} | "
            f"{math.exp(sum(nll[i] for i in sel) / len(sel)) / math.exp(sum(NREF[i] for i in sel) / len(sel)) - 1:+.3%}")


print("| Config | Set | Tokens | KL vs Q8/Q4 | Top-1 agree | dNLL (95% CI) | PPL ratio-1 |")
print("|---|---|---|---|---|---|---|")
for arg in sys.argv[4:]:
    name, path = arg.split("=", 1)
    d = open(path, "rb").read(); n = len(d) // 16
    v = struct.unpack(f"<{4 * n}f", d[:16 * n]); fl = struct.unpack(f"<{4 * n}i", d[:16 * n])[3::4]
    kl, nll = v[0::4], v[1::4]
    print(f"| {name} | all | " + summarize(kl, nll, fl, range(n)) + " |")
    print(f"| {name} | assistant | " + summarize(kl, nll, fl, sorted(i for i in mask if i < n)) + " |")
