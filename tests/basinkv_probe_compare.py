#!/usr/bin/env python3
"""Decode-fidelity probe for BasinKV: dense vs a sparse config on identical context.

    p36 ... --dump-logprobs dense.json --logprobs-top-k 64 -n 300            # dense, greedy
    basinkv_probe_compare.py ids dense.json > ids.txt                        # its tokens
    p36 ... --basinkv ... --force-tokens ids.txt --dump-logprobs cand.json --logprobs-top-k 64
    basinkv_probe_compare.py compare dense.json cand.json

Both runs see the same prompt and the same fed-back tokens, so every difference
in cand's distribution comes from its decode path alone (use --basinkv-no-prefill
so the KV is the same). Metrics per step, all from the top-k lists:
  top1       cand's argmax == dense's argmax
  dnll       -log p_cand(dense token) + log p_dense(dense token); the cost of the
             sparse path for the token dense chose (lower bound if outside cand's top-k)
  kl         KL(dense || cand) restricted to dense's top-k ids (cand-missing ids get
             cand's smallest listed logprob, so this is a lower bound)
  margin     dense logit gap top1-top2; tiny margins make a flip benign
"""
import json
import math
import statistics as st
import sys


def load(path):
    with open(path) as f:
        return json.load(f)["steps"]


def lp_map(step):
    return {e["token"]["id"]: e["logprob"] for e in step["top_logprobs"]}


def compare(dense, cand):
    n = min(len(dense), len(cand))
    rows = []
    for i in range(n):
        d, c = lp_map(dense[i]), lp_map(cand[i])
        d_top = dense[i]["top_logprobs"]
        c_top = cand[i]["top_logprobs"]
        floor = min(c.values())
        tok = dense[i]["selected"]["id"]
        dnll = (d[tok] - c.get(tok, floor))
        ids = list(d)
        lse = lambda xs: math.log(sum(math.exp(x) for x in xs))
        ld = [d[t] for t in ids]
        lc = [c.get(t, floor) for t in ids]
        zd, zc = lse(ld), lse(lc)
        kl = sum(math.exp(a - zd) * ((a - zd) - (b - zc)) for a, b in zip(ld, lc))
        rows.append({
            "i": i, "tok": dense[i]["selected"]["text"],
            "top1": c_top[0]["token"]["id"] == d_top[0]["token"]["id"],
            "dnll": dnll, "kl": kl,
            "margin": d_top[0]["logit"] - d_top[1]["logit"],
            "cand_tok": c_top[0]["token"]["text"], "in_topk": tok in c,
        })
    return rows


def summarize(rows, label):
    if not rows:
        return
    dn = [r["dnll"] for r in rows]
    print(f"{label:>10}: steps={len(rows):3d}  top1={sum(r['top1'] for r in rows)/len(rows):6.1%}  "
          f"dnll mean={st.mean(dn):+.3f} med={st.median(dn):+.3f} p90={sorted(dn)[int(.9*(len(dn)-1))]:+.3f}  "
          f"kl mean={st.mean(r['kl'] for r in rows):.3f}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "ids":
        print(" ".join(str(s["selected"]["id"]) for s in load(sys.argv[2])))
        return
    if len(sys.argv) != 4 or sys.argv[1] != "compare":
        sys.exit(__doc__)
    rows = compare(load(sys.argv[2]), load(sys.argv[3]))
    first = next((r["i"] for r in rows if not r["top1"]), None)
    print(f"first top-1 flip: step {first}")
    summarize(rows, "all")
    for lo, hi in ((0, 50), (50, 150), (150, 10**9)):
        summarize([r for r in rows if lo <= r["i"] < hi], f"{lo}-{min(hi, len(rows))}")
    print("\nflips (step, dense token -> cand token, dense margin, dnll):")
    for r in [r for r in rows if not r["top1"]][:25]:
        print(f"  {r['i']:4d}  {r['tok']!r:>18} -> {r['cand_tok']!r:<18} margin={r['margin']:5.2f} dnll={r['dnll']:+.2f}")
    big = sum(1 for r in rows if not r["top1"] and r["margin"] > 2.0)
    print(f"\nflips with dense margin > 2.0 (not near-ties): {big}")


if __name__ == "__main__":
    main()
