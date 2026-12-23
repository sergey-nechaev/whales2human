"""Recount of #2125 (S01 part) and one added question. 23 December 2026, @sergey-nechaev with Claude Code.

Written from experiments/end-lock/plan.md and carry.md; the author's program was read as text and not run.
    python3 -I T-2125-how-much-compensation.py FILE     FILE: S01 sperm-whale-dialogues.csv. Needs NumPy.

Part 1: rebuild the 182 quartets, the errors of repeat and half-step, and the closer / not closer table.

Part 2, written before its first run: how much compensation do these recordings exclude, and would the test
have seen it? For a share k of the change in lag s taken back by B, the best k in [-0.5, 1] minimises the
equal-group mean absolute error of max(0, pB - k s). 2,000 resamples of whole groups give its 2.5-97.5% range.
Known answer: plant a true share (.1, .25, .5) by using max(0, b - k s) as the actual duration of B, and see
whether the best k comes back and whether the half-step then passes the planned 5 ms.
Reading: compensation of a share K is excluded here if K lies above the 97.5% point and planting K gives a
best k within .05 of K. Exploratory; the author's result was known. Groups are few and unequal (several hold
one case), so a second row uses only groups with at least 5 cases.
"""
import csv, sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import numpy as np

MAIN = "106a 114b 119a 061b 078a 085a 090a 091b 097a 100b 115b 133b 134a".split()
GROUP = {"085a": "078a", "134a": "133b"}
us = lambda v: round(Decimal(str(v))*1_000_000)
rec = defaultdict(list)
for line, r in enumerate(csv.DictReader(open(Path(sys.argv[1]), encoding="utf-8-sig")), 2):
    if r["REC"][2:6] not in MAIN: continue
    n = int(Decimal(r["nClicks"])); t = [us(r["TsTo"])]; ok = True
    for j in range(1, n):
        v = r.get(f"ICI{j}")
        if not v or v.lower() in ("nan", "na") or us(v) <= 0: ok = False; break
        t.append(t[-1]+us(v))
    rec[r["REC"]].append((t[0], line, int(r["Whale"]), t, ok and len(t) == n))
def good(t): return len(t) >= 3 and all(20_000 <= y-x <= 600_000 for x, y in zip(t, t[1:]))
Q = []; no = Counter()
for name, m in rec.items():
    m.sort(key=lambda x: x[:2]); starts = Counter(x[0] for x in m)
    for i in range(len(m)-3):
        w = m[i:i+4]; P, q, A, B = w
        if any(starts[x[0]] > 1 for x in w): no["tie"] += 1; continue
        if P[2] == q[2] or {P[2], q[2]} != {A[2], B[2]}: no["roles"] += 1; continue
        if not all(20_000 <= y[0]-x[0] <= 500_000 for x, y in ((P, q), (A, B))): no["lag"] += 1; continue
        if not 1_000_000 <= A[0]-q[0] <= 8_000_000: no["between"] += 1; continue
        seen = {x[2]: [t for t in x[3] if t <= B[0]] for x in (P, q)}
        if not all(good(t) and t[-1] <= B[0]-600_000 for t in seen.values()): no["history"] += 1; continue
        if not (B[4] and good(B[3])): no["B bad"] += 1; continue
        L = B[0]-A[0]; L0 = seen[B[2]][0]-seen[A[2]][0]
        a = A[3][-1]-A[0] if A[4] and good(A[3]) else None
        Q.append(dict(g=GROUP.get(name[2:6], name[2:6]), pA=seen[A[2]][-1]-seen[A[2]][0], pB=seen[B[2]][-1]-seen[B[2]][0], L=L, s=L-L0, a=a, b=B[3][-1]-B[0]))
print("rejected", dict(no), "| scored", len(Q), "groups", len({q["g"] for q in Q}))
g = np.array([q["g"] for q in Q]); pB, s, b = (np.array([q[k] for q in Q], float)/1000 for k in ("pB", "s", "b")); names = sorted(set(g))
def mae(e, use=names): return np.mean([np.abs(e[g == x]).mean() for x in use])
h = np.maximum(0, pB-s/2); e0, e1 = np.abs(b-pB), np.abs(b-h)
print(f"repeat {mae(b-pB):.3f} ms, half-step {mae(b-h):.3f} ms; better {int((e1<e0).sum())}, worse {int((e1>e0).sum())}")
D = [q for q in Q if q["a"] is not None]
hit = [(abs(q["L"]+q["pB"]-q["pA"]) < q["L"], abs(q["L"]+q["b"]-q["a"]) < q["L"]) for q in D]
print("closer table (both, predicted only, actual only, neither):", [sum(x == y for x in hit) for y in ((True, True), (True, False), (False, True), (False, False))], "of", len(D))
grid = np.round(np.arange(-.5, 1.0001, .01), 2); rng = np.random.default_rng(2125)
def table(actual, use): return np.array([[np.abs(actual[g == x]-np.maximum(0, pB[g == x]-k*s[g == x])).mean() for x in use] for k in grid])
def best(T): return grid[np.argmin(T.mean(1))]
for label, use in (("all groups", names), ("groups of 5 or more", [x for x in names if (g == x).sum() >= 5])):
    T = table(b, use); n = len(use); bs = [best(T[:, rng.integers(n, size=n)]) for _ in range(2000)]
    print(f"{label} ({n}): best share {best(T):+.2f}, group resamples 2.5-97.5% {np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}")
    for k in (.1, .25, .5):
        y = np.maximum(0, b-k*s); U = table(y, use)
        print(f"   planted {k:.2f}: best share {best(U):+.2f}; half-step gain {U[grid == 0].mean()-U[grid == .5].mean():+.1f} ms")
print("median |s| %.0f ms, 90%% below %.0f ms" % (np.median(np.abs(s)), np.percentile(np.abs(s), 90)))
