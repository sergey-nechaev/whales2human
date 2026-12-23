"""Recount of #2072 (a shorter call predicts banking before turning) with a known-answer test.
23 December 2026, @sergey-nechaev with Claude Code. Written from the plan; the author's program was
read as text and not run.      python3 -I T-2072-bank-lead.py RETAGGED.csv S06_DIR      NumPy, SciPy

A  The plan again: linked five-click pairs, the last linked one within 60 s, score R, spacing, errors.
B  Without any forecast: mean R in the five seconds after B's mark plus 1 s, shorter calls minus the
   others, inside each B tag, averaged over dates; flags dealt again inside each B tag 9,999 times.
   How steady is R: its correlation with the next, not overlapping window, over the whole dives.
C  Known answers. Flags are dealt again inside each B tag (no true effect left), then the outcome of
   the shorter calls is raised by d. 2,000 draws. How often would the plan's main conditions hold
   (gain >= .01, error under plain b, zero and the always-raised forecast), how often is it "retire"
   (gain <= 0 or not under always raised), and how often does test B give p < .05, one-sided?
READING, fixed before the first run
   If "retire" comes in < 20% of draws at the planned d = .04, the verdict excludes the planned effect.
   If in > 50%, the rule would have dropped a true effect of the planned size, and "retire this
   forecast" may stand for the formula but not for the question.
   The 95% range of B says what size the data themselves exclude."""
import csv, sys
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path
import numpy as np
from scipy.io import loadmat
ret, s06 = map(Path, sys.argv[1:3]); rng = np.random.default_rng(2072)
PAIRS = (("078a", "078c", -2466.838), ("090a", "090b", -1449.715), ("091a", "091b", -2000.202)); STOP = {"078a": 355700, "090b": 324550}
calls = defaultdict(list)
for i, r in enumerate(csv.DictReader(open(ret, encoding="utf-8-sig", newline="")), 2):
    tag, n = r["Tag"][-4:], int(r["nClicks"])
    if not any(tag in p for p in PAIRS): continue
    g = [float(r[f"ICI{j}"] or 0) for j in range(1, n)] if 3 <= n <= 41 else []
    w, f = r["Whale"].strip(), r["Focal"].strip()
    role = "A" if f in ("1", "1.0") and w in ("1", "1.0") else "B" if f in ("0", "0.0") and w not in ("", "1", "1.0") else "-"
    t = float(r["TsTo"]); calls[tag].append((i, t, t+sum(g), tuple(g), role))
def sensor(tag):
    d = loadmat(s06/f"sw15_{tag}prh10.mat", squeeze_me=True, variable_names=["p", "pitch", "head", "roll"]); s = STOP.get(tag)
    h, p, r = (np.asarray(d[k][:s], float) for k in ("head", "pitch", "roll"))
    return np.c_[np.cos(p)*np.cos(h), np.cos(p)*np.sin(h), np.sin(p), np.cos(p)*np.sin(r)]
D = {t: sensor(t) for p in PAIRS for t in p[:2]}
def R(tag, e):
    if e < 59 or e >= len(D[tag]): return None
    w = D[tag][e-59:e+1]
    if not np.isfinite(w).all(): return None
    m = w.reshape(6, 10, 4).mean(1); u = m[:, :3]; L = np.linalg.norm(u, axis=1)
    if (L < .5).any(): return None
    u = u/L[:, None]; x = np.abs(np.diff(m[:, 3])); y = np.arccos(np.clip((u[1:]*u[:-1]).sum(1), -1, 1))
    return float((x[:-1]*y[1:]-y[:-1]*x[1:]).sum()/(x.sum()*y.sum())) if x.sum() and y.sum() else None
cases, cnt = [], Counter()
for a, b, off in PAIRS:
    ok = [(x, y) for x in calls[a] for y in calls[b] if x[3] and len(x[3]) == len(y[3]) and min(x[3]+y[3]) > 0 and max(abs(p-q) for p, q in zip(x[3], y[3])) <= .002000000001]
    bad = {z[0:1]+(t,) for x, y in ok if x[4] == y[4] == "A" for z, t in ((x, a), (y, b))}
    ed = [(x, y) for x, y in ok if max(abs(y[1]-x[1]-off), abs(y[2]-x[2]-off)) <= .5]
    dx, dy = Counter(x[0] for x, _ in ed), Counter(y[0] for _, y in ed); good = []
    for x, y in ed:
        why = "ambiguous" if max(dx[x[0]], dy[y[0]]) > 1 else "roles" if {x[4], y[4]} != {"A", "B"} else "disputed" if (x[0], a) in bad or (y[0], b) in bad else "clicks" if len(x[3]) != 4 else "five"
        cnt[why] += 1
        if why == "five": good.append((x, y))
    for A, B, prs in ((a, b, [(x, y) for x, y in good if x[4] == "A"]), (b, a, [(y, x) for x, y in good if y[4] == "A"])):
        kept = []
        for u, v in sorted(prs, key=lambda z: (floor(10*(z[1][2]+1)), z[1][0])):
            c = [(x, y) for x, y in prs if 0 <= u[1]-x[2] <= 60 and y[2] <= v[1]]
            if not c: cnt["no prior"] += 1; continue
            x, y = max(c, key=lambda z: (z[0][2], z[0][0], z[1][0])); s, t = floor(10*u[2]), floor(10*(v[2]+1))
            h = R(A, s-50), R(B, t-50), R(A, s), R(B, t)
            if None in h: cnt["history"] += 1; continue
            if kept and t-kept[-1][0] < 50: cnt["spacing"] += 1; continue
            kept.append((t, sum(u[3]) < sum(x[3]), h[2], h[3], u[0], v[0]))
        for t, f, ra, rb, l, m in kept:
            y = R(B, t+50); cnt["missing" if y is None else "scored"] += 1
            if y is not None: cases.append((B[:3], B, f, ra, rb, y, l, m))
day = np.array([c[0] for c in cases]); tag = np.array([c[1] for c in cases]); F = np.array([c[2] for c in cases]); a, b, Y = (np.array([c[k] for c in cases]) for k in (3, 4, 5))
u = sorted(set(day)); W = np.array([(day == d)/(day == d).sum() for d in u]); w = W.mean(0); m0 = (a+3*b)/4; up = np.minimum(1, m0+.04)
err = lambda f, y: np.array([w@abs(y-z) for z in (m0, np.where(f, up, m0), b, up, 0*b)])
E = err(F, Y); g = abs(Y-m0)-abs(Y-np.where(F, up, m0))
print("A.", dict(cnt), "| scored", len(Y), "shorter", F.sum(), "better/tied/worse", (g > 0).sum(), (g == 0).sum(), (g < 0).sum())
print("   history, cue, b, always, zero", E.round(5), "gain by date", dict(zip(u, (W@g).round(5))))
print("   zero + .04 on shorter:", round(w@abs(Y-.04*F), 5), " SD of the outcome", round(Y.std(), 4), " correlation of outcome with history", round(np.corrcoef(m0, Y)[0, 1], 3), "with b", round(np.corrcoef(b, Y)[0, 1], 3))
def diff(f, y):
    v = []
    for d in u:
        s = n = 0
        for t in sorted(set(tag[day == d])):
            k = tag == t; p, q = y[k & f], y[k & ~f]
            if len(p) and len(q): h = len(p)*len(q)/(len(p)+len(q)); s += h*(p.mean()-q.mean()); n += h
        v.append(s/n if n else np.nan)
    return np.array(v)
def deal(): 
    f = F.copy()
    for t in set(tag): f[tag == t] = rng.permutation(F[tag == t])
    return f
dv = diff(F, Y); null = np.array([np.nanmean(diff(deal(), Y)) for _ in range(9999)]); d0 = np.nanmean(dv); q = np.quantile(null, [.025, .975])
print("B. mean R, shorter:", round(Y[F].mean(), 4), "others:", round(Y[~F].mean(), 4), " difference by date", dict(zip(u, dv.round(4))), "mean", round(d0, 4), "p one-sided", (1+(null >= d0-1e-12).sum())/10000, " range not excluded", (d0-q[::-1]).round(3))
nd = np.array([np.nansum(diff(f, Y)*[(day == d).sum() for d in u])/len(Y) for f in (F,)]); print("   each call equal", nd.round(4))
for t in D:
    z = [(R(t, e), R(t, e+60)) for e in range(59, len(D[t])-60, 600)]; z = np.array([p for p in z if None not in p]); print("   steadiness", t, len(z), "corr", round(np.corrcoef(z.T)[0, 1], 3), "mean", round(z[:, 0].mean(), 4), "SD", round(z[:, 0].std(), 3))
crit = np.quantile(null, .95); print("C. flags dealt again, outcome of shorter calls raised by d: main conditions / retire / test B")
for d in (0, .02, .04, .06, .08, .12, .16):
    k = np.zeros(3)
    for _ in range(2000):
        f = deal(); y = Y+d*f; e = err(f, y); k += (e[0]-e[1] >= .01 and e[1] < min(e[2], e[3], e[4]), e[0]-e[1] <= 0 or e[1] >= e[3], np.nanmean(diff(f, y)) >= crit)
    print(f"   d {d:.2f}  {k[0]/2000:.2f} / {k[1]/2000:.2f} / {k[2]/2000:.2f}")
