import json, os, re, sys, statistics as st
import numpy as np

S = sys.argv[1]
tok = json.loads(open(S + "/tokens.json").readline())


def load(d, n):
    return np.array(json.load(open(f"{d}/frontier_{n:06d}.logits.json"))["logits"], dtype=np.float64)


def lsm(x):
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


frontiers = sorted(int(re.match(r"frontier_(\d+)", f).group(1)) for f in os.listdir(S + "/nll_ctl"))
rows, d = [], []
for n in frontiers:
    a = lsm(load(S + "/nll_ctl", n))
    b = lsm(load(S + "/" + (sys.argv[2] if len(sys.argv) > 2 else "nll_cand"), n))
    t = tok[n]
    kl = float((np.exp(a) * (a - b)).sum())
    d.append(float(a[t] - b[t]))  # NLL_cand - NLL_ctl
    rows.append((n, round(float(-a[t]), 3), round(float(-b[t]), 3), round(d[-1], 3), round(kl, 4), int(a.argmax() == b.argmax())))
for r in rows:
    print("frontier=%d nll_ctl=%.3f nll_cand=%.3f dNLL=%+.3f KL=%.4f top1_same=%d" % r)
md = st.median(d)
print("dNLL mean %.4f median %.4f MAD %.4f worse/better %d/%d top1-same %d/%d meanKL %.4f" % (
    st.mean(d), md, st.median([abs(x - md) for x in d]), sum(x > 0 for x in d), sum(x < 0 for x in d),
    sum(r[5] for r in rows), len(rows), st.mean(r[4] for r in rows)))
