"""Recount of #2108 (a middle-click shift toward C forecasts C's return) with a known-answer test.
23 December 2026, @sergey-nechaev with Claude Code. Written from the plan; the author's program was
read as text and not run.   python3 -I T-2108-third-role.py DIALOGUES.csv RETAGGED.csv     NumPy

A  The first question again for S01 and S19A: issues, C events, votes, equal-date Brier losses.
B  Direct: does C come more often after a shift toward it? Common odds ratio per vote step (+1, 0, -1)
   from a logistic model with an own level for every date group x order (A-B-A, B-B-A, C-B-A), fitted
   conditionally by weights from 20,000 exchanges of votes inside those cells; exact-type 95% range by
   shifting the odds in the same exchange distribution.
C  Known answers. C events are drawn with a chance equal to the pooled rate of the order (A-B-A 4/95 ...)
   with odds multiplied by r per vote step, r = 1, 2, 4, 8, and 2,000 draws each. How often does the main
   gate hold (gain >= .005, better than activity, reversed, proximity, past only, tempo, swap, rotation),
   and how often does B find it (two-sided p < .05)?
READING, fixed before the first run
   gate held in >= 80% at r = 2, the size built into the forecast: the failure excludes that size.
   gate held in < 50% at r = 2: the gate could not have shown its own effect, and what is excluded
   has to be read from the range in B."""
import csv, sys
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction as Q
import numpy as np
rng = np.random.default_rng(2108); S = 10**6
TAGS = "106a 114b 119a 061b 078a 085a 090a 091b 097a 100b 115b 133b 134a".split(); sg = lambda x: (x > 0)-(x < 0)
def load(path):
    d = defaultdict(list)
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8-sig", newline="")), 2):
        if r["REC"][2:6] in TAGS: d[r["REC"]].append((round(Decimal(r["TsTo"])*S), i, int(r["Whale"]), round(Decimal(r["ICI1"])*S), round(Decimal(r["ICI2"])*S)))
    return d
good = lambda m: all(20000 <= x <= 600000 for x in m[3:5]); end = lambda m: m[0]+m[3]+m[4]; z = lambda m: Q(m[3]-m[4], m[3]+m[4]); L = lambda m: m[3]+m[4]
D = lambda u, b, c: abs(u-b)-abs(u-c); tilt = lambda p, v: 2*p/(1+p) if v > 0 else p/(2-p) if v < 0 else p
def build(path):
    out, rej = [], Counter()
    for rec, m in load(path).items():
        m.sort(); segs, k = [], 0
        for j in range(1, len(m)+1):
            if j == len(m) or m[j][0]-m[j-1][0] > 8*S: segs.append(m[k:j]); k = j
        for si, s in enumerate(segs):
            for i, a in enumerate(s):
                if not good(a): rej["opening"] += 1; continue
                if (i and s[i-1][0] == a[0]) or (i+1 < len(s) and s[i+1][0] <= end(a)): rej["busy"] += 1; continue
                h = [x for x in s[:i] if x[0] >= a[0]-30*S]
                if len({x[0] for x in h}) < len(h): rej["tie"] += 1; continue
                if not h or h[-1][2] == a[2]: rej["no B"] += 1; continue
                b = h[-1]; p = [x for x in h if x[2] == a[2]][-1:]; c = [x for x in h if x[2] not in (a[2], b[2])][-1:]
                if not p or not c: rej["history"] += 1; continue
                p, c = p[0], c[0]
                if any(not good(x) or end(x) >= a[0] for x in (p, b, c)): rej["reference"] += 1; continue
                w = [(x[2], 2 if x[0] >= a[0]-8*S else 1) for x in h]; f = [y[2] for x, y in zip(h, h[1:]) if x[2] == a[2]]
                w += [(x, 1) for x in f] + [(x, 2) for x in f[-1:]]
                act = Q(1+sum(x[2] == c[2] for x in h), 3+len(h)); his = Q(1+sum(n for x, n in w if x == c[2]), 3+sum(n for _, n in w))
                sh = lambda u, p=p, b=b, c=c: sg(D(u, z(b), z(c))-D(z(p), z(b), z(c))); n = s[i+1] if i+1 < len(s) else None
                y = bool(n and n[0] <= a[0]+8*S and n[0]-end(a) >= 100000 and n[2] == c[2] and not (i+2 < len(s) and s[i+2][0] == n[0]))
                g = rec[2:6]; g = "133+134" if g in ("133b", "134a") else g; o = {a[2]: "A-B-A", b[2]: "B-B-A", c[2]: "C-B-A"}.get(h[-2][2])
                out.append(dict(g=g, y=y, act=float(act), his=his, o=o, sh=sh, za=z(a), pool=(rec, si, a[2], b[2], c[2]),
                    v=[sh(z(a)), -sh(z(a)), sg(D(z(a), z(b), z(c))), -sg(D(z(p), z(b), z(c))), sg(D(L(a), L(b), L(c))-D(L(p), L(b), L(c))), sh(-z(a))]))
    pools = defaultdict(list)
    for r in out: pools[r["pool"]].append(r["za"])
    for r in out: r["rot"] = [float(tilt(r["his"], r["sh"](u))) for u in pools[r["pool"]]]
    return out, rej
def arrays(rows):
    g = np.array([r["g"] for r in rows]); W = np.array([(g == x)/(g == x).sum() for x in sorted(set(g))]).mean(0)
    P = np.array([[r["act"], float(r["his"]), *(float(tilt(r["his"], v)) for v in r["v"])] for r in rows]).T
    rm = np.array([np.mean(r["rot"]) for r in rows]); r2 = np.array([np.mean(np.square(r["rot"])) for r in rows])
    return g, W, P, rm, r2
def losses(ar, y):
    _, W, P, rm, r2 = ar; return np.append(((P-y)**2)@W, (r2-2*y*rm+y)@W)   # activity history shift reversed near past tempo swap rotated
gate = lambda l: l[1]-l[2] >= .005 and l[2] < min(l[0], l[1], *l[3:])
for nm, path in (("S01", sys.argv[1]), ("S19A", sys.argv[2])):
    rows, rej = build(path); ar = arrays(rows); g = ar[0]; y = np.array([r["y"] for r in rows], float); v = np.array([r["v"][0] for r in rows]); o = np.array([r["o"] for r in rows])
    l = losses(ar, y); print(nm, "issues", len(y), "events", int(y.sum()), "dates", len(set(g)), dict(rej)); print("   losses", l.round(7), "gain", round(l[1]-l[2], 7), "gate", bool(gate(l)))
    print("   C by vote +/0/-:", *(f"{int(y[v == k].sum())}/{(v == k).sum()}" for k in (1, 0, -1)), " by order:", *(f"{k} {int(y[o == k].sum())}/{(o == k).sum()}" for k in sorted(set(o))))
    for k in sorted(set(o)): print("     ", k, "C by vote +/0/-:", *(f"{int(y[(v == q)&(o == k)].sum())}/{((v == q)&(o == k)).sum()}" for q in (1, 0, -1)))
    cell = np.array([f"{a} {b}" for a, b in zip(g, o)]); ix = [np.flatnonzero(cell == c) for c in sorted(set(cell))]
    V = np.tile(v, (20000, 1))
    for q in ix: V[:, q] = v[q][rng.random((20000, len(q))).argsort(1)]
    T = V@y; t = v@y; lr = np.linspace(-3, 3, 601)
    def tails(b): w = np.exp(b*(T-T.mean())); w /= w.sum(); return w[T >= t].sum(), w[T <= t].sum()
    tl = np.array([tails(b) for b in lr]); k = np.flatnonzero(tl.min(1) >= .025); e = np.array([(np.exp(b*(T-T.mean()))*T).sum()/np.exp(b*(T-T.mean())).sum() for b in lr])
    print("B. odds per vote step", round(float(np.exp(lr[abs(e-t).argmin()])), 2), "95%", np.exp(lr[k[[0, -1]]]).round(2), "p two-sided", round(min(1, 2*min((T >= t).mean(), (T <= t).mean())), 3), " cells", len(ix), "informative", sum(len(set(v[q])) > 1 and 0 < y[q].sum() < len(q) for q in ix))
    if nm != "S01": break
    base = np.array([y[o == k].mean() for k in o]); 
    def test(yy):
        s = m = 0
        for q in ix:
            n = len(q)
            if n > 1: s += v[q]@yy[q]-v[q].mean()*yy[q].sum(); m += v[q].var()*n/(n-1)*yy[q].var()*n
        return abs(s)/m**.5 > 1.96 if m else False
    print("C. planted odds per vote step: gate / found by B (normal approximation)")
    for r in (1, 1.5, 2, 3, 4, 8):
        od = base/(1-base)*float(r)**v; p = od/(1+od); a = np.zeros(2); gg = []
        for _ in range(2000):
            yy = (rng.random(len(p)) < p).astype(float); q = losses(ar, yy); gg.append(q[1]-q[2]); a += gate(q), test(yy)
        print(f"   {r}: {a[0]/2000:.2f} / {a[1]/2000:.2f}   mean gain {np.mean(gg):+.4f}, 95% of draws {np.quantile(gg, .025):+.4f} to {np.quantile(gg, .975):+.4f}")
    # --- added after the first full run, exploratory: a forecast from the order alone; 2 March alone ---
    print("D. exploratory: order alone, its rate learned on the other dates"); pr = np.zeros(len(y))
    for d in set(g):
        for k in set(o): q = (g != d) & (o == k); pr[(g == d)&(o == k)] = (y[q].sum()+.5)/(q.sum()+1)
    W = ar[1]; print("   equal-date loss order", round(((pr-y)**2)@W, 4), "history", round(l[1], 4), "shift", round(l[2], 4), "| each issue equal", *(round(np.mean((x-y)**2), 4) for x in (pr, ar[2][1], ar[2][2])))
    m = g == "061b"; print("   weight of dates with at most five issues in the score:", round(sum(W[g == d].sum() for d in set(g) if (g == d).sum() <= 5), 3), "| issues", int(sum((g == d).sum() for d in set(g) if (g == d).sum() <= 5)))
