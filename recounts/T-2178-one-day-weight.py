"""Recount of #2178 (the seven older S19A tags) and one added question. 23 December 2026, @sergey-nechaev with Claude Code.

Written from experiments/opening-gap-plan.md; the author's program was not read.
    python3 -I T-2178-one-day-weight.py FILE     FILE: S19A dswp-2014-2016-retagged-maor-2025.csv. Needs NumPy.

Part 1: rebuild ticks, both rules' counts and the matched scores (at equal click count, within a tag).

Part 2, written before its first run, with the page's table by tag already seen (so its direction is known to me):
the page pools by pair, and 103a holds 2,180 of 4,429 pairs. How much does "I loses to O" rest on that weight?
Shown: I minus O pooled by pair, equal tags, and equal tags among those with at least 100 pairs; and for each
2.5-97.5% over 5,000 resamples of whole tags (one tag is one date).
Known answer: replace the O decision by a copy of I in which a random share of ticks is swapped for a coin flip,
so that I is truly better by about .05 pooled, and count in how many of 200 such worlds the pooled resampling
range lies above 0. That tells whether seven tags can show the planned lead at all.
Reading: the failure is firm only if the pooled range lies below +.05 and the three weightings agree in sign.
If not, the older panel does not decide between the two gaps. The planned verdict (retire) is not questioned.
"""
import csv, sys
from collections import Counter, defaultdict
import numpy as np

TAGS = ("091a", "097a", "100a", "103a", "115b", "133a", "134a")
us = lambda v: round(float(v)*1_000_000)
R = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    tag = r["Tag"].strip()[2:]
    if tag not in TAGS: continue
    t = [us(r["TsTo"])]
    for k in range(1, min(int(float(r["nClicks"])), 40)):
        v = r.get(f"ICI{k}") or ""
        if not v or v.lower() == "nan" or float(v) <= 0: break
        t.append(t[-1]+us(v))
    f = float(r["Focal"]); assert f in (0, 1)
    R[tag].append((t, int(f)))
S = 1_000_000; ticks = targets = 0; E = []
for tag in TAGS:
    m = np.array(sorted({x for t, _ in R[tag] for x in t}))
    Bo = np.array(sorted({t[0] for t, f in R[tag] if f == 1})); Ao = np.array(sorted({t[0] for t, f in R[tag] if f == 0}))
    cnt = lambda a, lo, hi, side: int(np.searchsorted(a, hi, side)-np.searchsorted(a, lo, side))   # left: [lo,hi)   right: (lo,hi]
    for t in range(0, int(Bo[-1])+8*S+1, 200_000):
        i = np.searchsorted(Bo, t, "right")-1
        if i < 0 or not S <= t-Bo[i] <= 8*S: continue
        ticks += 1; b = cnt(Bo, t, t+200_000, "right") > 0; targets += b
        n = cnt(m, t-800_000, t-200_000, "right")
        if not n: continue
        u = int(m[np.searchsorted(m, t-800_000, "right")])
        if u < S: continue
        E.append((tag, n, cnt(Ao, t-800_000, t-200_000, "right") > 0, cnt(m, u-500_000, u, "left") == 0, cnt(m, u-1_000_000, u-500_000, "left") == 0))
print("ticks", ticks, "B targets", targets, "| eligible", len(E), "with an outside opening", sum(e[2] for e in E))
y, I, O = (np.array([e[k] for e in E]) for k in (2, 3, 4)); tg = np.array([e[0] for e in E]); n = np.array([e[1] for e in E])
for name, p in (("I", I), ("O", O)):
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum(); print(name, tp, fp, fn, tn, "balanced %.3f" % ((tp/(tp+fn)+tn/(tn+fp))/2))
def per_tag(p):
    out = []
    for tag in TAGS:
        w = c = 0.
        for k in set(n[tg == tag]):
            a = (tg == tag) & (n == k); P, N = p[a & y], p[a & ~y]
            if len(P) and len(N): w += len(P)*len(N); c += (P[:, None].astype(int)-N[None].astype(int)+1).sum()/2
        out.append((w, c))
    return np.array(out)
a, b = per_tag(I), per_tag(O); w = a[:, 0]; d = (a[:, 1]-b[:, 1])
for k, t in enumerate(TAGS): print(f"  {t} pairs {int(w[k]):5d} I {a[k,1]/w[k]:.3f} O {b[k,1]/w[k]:.3f} difference {d[k]/w[k]:+.3f}")
print(f"pooled {int(w.sum())} pairs: I {a[:,1].sum()/w.sum():.3f} O {b[:,1].sum()/w.sum():.3f}")
rng = np.random.default_rng(2178); J = rng.integers(7, size=(5000, 7))
def rngs(d, w): x = d[J].sum(1)/w[J].sum(1); return np.percentile(x, [2.5, 97.5])
lo, hi = rngs(d, w); print(f"I minus O, by pair: {d.sum()/w.sum():+.3f} (tags resampled {lo:+.3f} to {hi:+.3f})")
q = d/w; lo, hi = np.percentile(q[J].mean(1), [2.5, 97.5]); print(f"I minus O, equal tags: {q.mean():+.3f} ({lo:+.3f} to {hi:+.3f}), above 0 on {(q > 0).sum()} of 7")
z = q[w >= 100]; x = z[rng.integers(len(z), size=(5000, len(z)))].mean(1); print(f"I minus O, equal tags with 100+ pairs ({len(z)}): {z.mean():+.3f} ({np.percentile(x,2.5):+.3f} to {np.percentile(x,97.5):+.3f}), above 0 on {(z > 0).sum()}")
print(f"without 103a, by pair: {(d.sum()-d[3])/(w.sum()-w[3]):+.3f}")
def world(share):
    o = I.copy(); f = rng.random(len(o)) < share; o[f] = rng.random(f.sum()) < I.mean(); c = per_tag(o); return a[:, 1]-c[:, 1]
for share in (.1, .2, .3):
    W = [world(share) for _ in range(100)]; m = np.mean([v.sum()/w.sum() for v in W]); ok = np.mean([rngs(v, w)[0] > 0 for v in W])
    print(f"planted: O is I with {share:.0%} coin flips, true lead {m:+.3f}, range above 0 in {ok:.0%} of 100")
