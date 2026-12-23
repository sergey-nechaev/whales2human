"""Recount of #2105 (do clicks from a second direction break off when a slow bout begins?) and a check
of its comparison. 23 December 2026, @sergey-nechaev with Claude Code. Written from the plan; the
author's program was read as text and not run.      python3 -I T-2105-streak-bias.py DATA      NumPy

The page compares each case with the mean of EARLIER windows of the same recording that have the same
recent activity. In a short record such a mean is too low even when nothing happens: a share of
successes after a streak, taken inside one finite sequence and averaged over sequences, falls below the
true chance (Miller & Sanjurjo 2018, "hot hand"). A comparison that is too low hides a drop.
A  Recount: cases, continued, expected, D, whole-week interval.
B  The same score at times when no slow bout begins. For every matched case take all other bins of the
   same recording and direction which pass the same rules (35 s clear of all bouts, two active bins of
   three, an earlier match at least seven bins back) and average their D. Own history class where there
   is one, else any. Mean over cases = the D the method gives for nothing. Corrected D = D minus it,
   with whole weeks drawn again.
C  Pure form of the fault: two-state chains with the persistence and length of the real records and no
   effect at all, same score at a random bin.
READING, fixed before the first run
   B and C both above +2 points: the page's +2.75 is not evidence against a drop, and the corrected D
   is the number to read. B within 2 points of zero: the page's comparison is fair.
   Corrected lower limit above -5: the predicted drop is excluded after all. Otherwise it stays open."""
import csv, sys
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); rng = np.random.default_rng(2105)
def read(s):
    f = lambda t: csv.DictReader(open(R/f"{s}-{t}.csv", newline=""))
    T = {r["recording"]: int(r["seconds"]) for r in f("recordings")}; b, l = defaultdict(list), defaultdict(list)
    for r in f("bouts"): b[r["recording"]].append((int(100*Decimal(r["begin"])), int(100*Decimal(r["end"]))))
    for r in f("listeners"):
        if r["who"] == "listener": l[r["recording"]].append(np.array([int(c, 36) >= 2 for c in r["clicks_in_5s"]]))
    return [(s, n, T[n], sorted(b[n]), l[n]) for n in sorted(b)]
def table(x, T, bouts):
    """history word (0 if under two active), outcome, clear of every bout, for each bin"""
    n = len(x); h = np.zeros(n, int); y = np.zeros(n, bool); c = np.zeros(n, bool)
    for k in range(3, n-3):
        w = x[k-3:k]
        if 5*(k+4) <= T and w.sum() >= 2: h[k] = 4*w[0]+2*w[1]+w[2]
        y[k] = x[k+1:k+4].any(); c[k] = all(e < 500*(k-3) or b >= 500*(k+4) for b, e in bouts)
    return h, y, c
def score(k, h, y, ok): j = np.flatnonzero(ok[:max(0, k-6)] & (h[:max(0, k-6)] == h[k])); return y[k]-y[j].mean() if len(j) else None
def run(seasons):
    out, un = [], 0
    for s, n, T, bouts, ls in (r for q in seasons for r in read(q)):
        tb = [table(x, T, bouts) for x in ls]; last = None
        for b, e in bouts:
            gap = last is None or b-last > 9000; last = b
            if not 6000 <= b <= (T-60)*100 or not gap: continue
            k = b//500
            if not all(q == (b, e) or q[1] < 500*(k-3) or q[0] >= 500*(k+4) for q in bouts): continue
            for i, (h, y, c) in enumerate(tb):
                if k+4 > len(h) or not h[k]: continue
                ok = c & (h > 0) & (np.arange(len(h)) >= 12) & (5*np.arange(len(h)) <= T-60)
                d = score(k, h, y, ok)
                if d is None: un += 1; continue
                z = [(h[j] == h[k], q) for j in np.flatnonzero(ok) if (q := score(j, h, y, ok)) is not None]
                same = [q for a, q in z if a]; day = date.fromisoformat("-".join((n.split(".")[1][:4], n.split(".")[1][4:6], n.split(".")[1][6:8])))
                out.append((d, np.mean(same) if same else np.nan, np.mean([q for _, q in z]) if z else np.nan, (day-date(1970, 1, 1)).days//7, y[k], len(h), i, s))
    return out, un
def ci(v, w):
    u = np.unique(w); a = np.array([v[w == q].sum() for q in u]); m = np.array([(w == q).sum() for q in u]); d = rng.integers(0, len(u), (10000, len(u)))
    return f"{100*v.mean():+.2f} ({100*np.quantile(a[d].sum(1)/m[d].sum(1), .025):+.2f} to {100*np.quantile(a[d].sum(1)/m[d].sum(1), .975):+.2f}) n {len(v)}"
for nm, q in (("AMAR511 + AMAR370", ("2022", "2024")), ("AMAR511", ("2022",)), ("AMAR370", ("2024",)), ("AMAR700", ("2023",))):
    r, un = run(q); d, same, anyh, w, y = (np.array([x[k] for x in r], float) for k in range(5))
    print(f"A. {nm}: continued {int(y.sum())}/{len(y)}, expected {y.sum()-d.sum():.2f}, unmatched {un}; D {ci(d, w)}")
    print("B.   without a bout, same history", ci(same[~np.isnan(same)], w[~np.isnan(same)]), "| any history", ci(anyh[~np.isnan(anyh)], w[~np.isnan(anyh)]))
    best = np.where(np.isnan(same), anyh, same); m = ~np.isnan(best); print("     D on these cases", ci(d[m], w[m]), "| corrected", ci((d-best)[m], w[m]), "| any history", ci((d-anyh)[~np.isnan(anyh)], w[~np.isnan(anyh)]))
xs = [x for q in ("2022", "2024") for r in read(q) for x in r[4]]
print("C. chains without any effect; each direction keeps its own persistence and length")
res = []
for x in xs:
    a, b = x[:-1], x[1:]; p1 = (b[a].sum()+.5)/(a.sum()+1); p0 = (b[~a].sum()+.5)/((~a).sum()+1); n = len(x); ds = []
    for _ in range(12):
        u = rng.random(n); s = np.zeros(n, bool); s[0] = u[0] < p0/(p0+1-p1)
        for i in range(1, n): s[i] = u[i] < (p1 if s[i-1] else p0)
        h, y, c = table(s, 5*n, []); ok = (h > 0) & (np.arange(n) >= 12) & (np.arange(n) <= n-12)
        for k in rng.permutation(np.flatnonzero(ok))[:3]:
            d = score(k, h, y, ok)
            if d is not None: ds.append(d)
    res += ds
res = np.array(res); print(f"   mean D {100*res.mean():+.2f} points, standard error {100*res.std()/len(res)**.5:.2f}, {len(res)} scores, {len(xs)} directions")
