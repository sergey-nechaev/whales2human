"""Recount of #2100 (a swimming cycle as forecast of the next coda) with a known-answer test.
23 December 2026, @sergey-nechaev with Claude Code. Written from the plan and page of the PR; the
author's programs were read as text and not run.
    python3 -I T-2100-body-beat.py REPO RETAGGED.csv DIALOGUES.csv S06_DIR      NumPy, SciPy

A  The first question of the plan again: 95 scored returns outside 2 March 2015, errors of P (mean of
   the last two gaps), H (body period), their mean, (P+5)/2 and the mean with H of other calls.
B  How much weight does H deserve? Error of P + w(H-P) for w = 0 to 1, whole dates drawn again 2,000 times.
C  Known answers. On the same 95 rows a share q of the next gaps is replaced by
     one:  H itself, or
     many: the whole multiple of H (1, 2, 3...) nearest to the real gap,
   both with a normal jitter of 0.3 s. 300 draws. How often is the plan's rule met (error 5% under P,
   under the fixed and the rotated mix, gain after leaving out any date)? How often does the page's
   other measure, the mean of cos(2 pi gap/H), beat H exchanged within tag and vertical class (p<.05)?
READING, fixed before the first run
   rule met in >= 80% of "one" at q = .5: a beat of one call per cycle that strong would have been seen.
   rule met in < 20% of "many" at q = 1: the lost forecast says nothing about calls locked to every
   second or third cycle, and only the cosine can speak on that.
   cosine finds "many" in >= 80% at some q: that q is what the cosine can exclude, if the real one
   shows nothing."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.io import loadmat
repo, ret, dia, s06 = map(Path, sys.argv[1:5]); rng = np.random.default_rng(2100)
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
M = repo/"experiments/galapagos-ocean/extensions/dominica"
day = {r["tag"][-4:]: r["date"] for r in rd(M/"deployments.csv")}
wear = {r["tag"][-4:]: (float(r["on_whale_s"]), float(r["off_whale_s"])) for r in rd(repo/"experiments/behaviour-labels/deployments.csv")}
sec = [(float(r["TsTo"]), r["REC"][6:9]) for r in rd(dia) if r["REC"].startswith("sw061b")]
blocks = defaultdict(list)
for i, (r, c) in enumerate(zip(rd(ret), rd(M/"retag_context.csv")), 2):
    if r["Whale"] != "1": continue
    t, rec = float(r["TsTo"]), r["REC"]
    if rec == "sw061b00": rec += {v for u, v in sec if abs(u-t) <= 1.01e-4}.pop()
    blocks[r["Tag"][-4:], rec].append((t, i, r["Focal"] == "1.0" and c["dual_credit"] == "0"))
F = np.arange(125, 351, 5)/1000; cache, mats = {}, {}
def design(hz):
    if hz not in cache:
        t = np.arange(round(20*hz))/hz; t0 = np.c_[np.ones(len(t)), t-10]; cache[hz] = (t0, [np.c_[t0, np.sin(2*np.pi*f*t), np.cos(2*np.pi*f*t)] for f in F])
    return cache[hz]
def rss(D, x): return ((x - D@np.linalg.lstsq(D, x, rcond=None)[0])**2).sum(0)
def body(tag, t):
    on, off = wear[tag]
    if t-20 < on or t >= off or (tag == "078c" and t >= 16316) or (tag == "091a" and t-20 < 6432 <= t): return None
    if tag not in mats:
        mats.clear(); m = loadmat(next(s06.glob(f"sw*_{tag}prh*.mat")), variable_names=["p", "A", "M", "pitch", "fs"])
        mats[tag] = float(m["fs"].item()), np.column_stack([m[k] for k in ("A", "M", "pitch", "p")])
    hz, x = mats[tag]; e = int(np.ceil(round(t*hz, 6))); w = x[e-round(20*hz):e]
    if len(w) != round(20*hz) or not np.isfinite(w).all(): return None
    t0, Ds = design(hz); base = rss(t0, w[:, :7]); R = np.array([rss(D, w[:, :7]) for D in Ds])
    fr = lambda s: 1 - R[:, s].sum(1)/base[s].sum()
    a, mm = fr(slice(0, 3)), fr(slice(3, 6)); j, k = a.argmax(), mm.argmax()
    ok = a[j] >= .3 and np.sqrt(base[:3].sum()/len(w)) >= .02
    n = round(hz); s = len(w)-round(11*hz); v = (np.median(w[-n:, 7]) - np.median(w[s:s+n, 7]))/10
    return 1/F[j], ok, ok and mm[k] >= .2 and abs(F[k]-F[j]) <= .0301, 1 if v >= .5 else -1 if v <= -.5 else 0
cnt = defaultdict(int); rows = []
for (tag, rec), b in sorted(blocks.items()):
    b.sort()
    for j, (t, i, own) in enumerate(b):
        g = [b[j-1][0]-b[j-2][0], t-b[j-1][0]] if j > 1 else [0, 0]
        if not all(1.25 <= x <= 10 for x in g): cnt["history"] += 1; continue
        if not all(z[2] for z in b[j-2:j+1]): cnt["credit"] += 1; continue
        z = body(tag, t)
        if z is None: cnt["no window"] += 1; continue
        why = "last" if j+1 == len(b) else "return not credited" if not b[j+1][2] else "late" if not 0 < b[j+1][0]-t <= 15 else "scored"
        cnt[why] += 1
        if why == "scored": rows.append((day[tag], tag, z[3], sum(g)/2, z[0], b[j+1][0]-t, z[1], z[2]))
print("A.", sum(map(len, blocks.values())), "role 1 starts", dict(cnt))
def pack(rr):
    d = np.array([r[0] for r in rr]); u = sorted(set(d)); W = np.array([(d == x)/(d == x).sum() for x in u])
    k = [r[1:3] for r in rr]; G = np.array([[a == b for b in k] for a in k], float); G /= G.sum(1, keepdims=True)
    return u, W, k, G, *(np.array([r[c] for r in rr], float) for c in (3, 4, 5))
def errs(q, y):
    u, W, k, G, P, H, _ = q; mix = (P+H)/2
    rot = (G*np.abs(y[:, None]-(P[:, None]+H[None])/2)).sum(1)
    return np.array([W@np.abs(y-z) for z in (P, H, mix, (P+5)/2, np.full(len(y), 5.))] + [W@rot])
def rule(E):
    g = E[0]-E[2]; m = E.mean(1); return m[2] <= .95*m[0] and m[2] < m[3] and m[2] < m[5] and min((g.sum()-g)/(len(g)-1)) > 0
for nm, c in (("both sensors", 7), ("acceleration only", 6)):
    for mar in (0, 1):
        q = pack([r for r in rows if r[c] and (r[0] == "2015-03-02") == bool(mar)]); E = errs(q, q[6])
        print(f"   {nm}{', 2 March' if mar else ''}: {len(q[6])} on {len(q[0])} dates; P H mix fixed five rotated", *E.mean(1).round(3), "rule met:", rule(E) if not mar else "-")
q = pack([r for r in rows if r[7] and r[0] != "2015-03-02"]); u, W, k, G, P, H, Y = q; n = len(u)
print("   correlation of H with P", round(np.corrcoef(H, P)[0, 1], 3), " of H with the next gap", round(np.corrcoef(H, Y)[0, 1], 3), " of P with it", round(np.corrcoef(P, Y)[0, 1], 3))
ws = np.arange(0, 1.01, .05); T = np.array([W@np.abs(Y-P-w*(H-P)) for w in ws]); C = np.array([W@np.abs(Y-P-w*(5-P)) for w in ws])
print("B. weight of H, error:", *(f"{w:.2f}:{e:.3f}" for w, e in zip(ws[::2], T.mean(1)[::2])))
print("   same with five seconds:", *(f"{w:.2f}:{e:.3f}" for w, e in zip(ws[::2], C.mean(1)[::2])))
dr = rng.integers(0, n, (2000, n)); bw = ws[T[:, dr].mean(2).argmin(0)]; g = (T[0]-T[10])[dr].mean(1)
print("   best weight", ws[T.mean(1).argmin()], "95%", np.quantile(bw, [.025, .975]), " gain of the equal mix 95%", np.quantile(g, [.025, .975]).round(3))
dh = (C[10]-T[10])[dr].mean(1); print("   equal mix with H against with 5 s, 95%", np.quantile(dh, [.025, .975]).round(3))
print("   share of the P error from 24 April 2016, one return:", round(errs(q, Y)[0][u.index("2016-04-24")]/errs(q, Y)[0].sum(), 3))
def perm(m):
    out = np.tile(np.arange(len(H)), (m, 1))
    for key in set(k):
        ix = np.array([j for j, z in enumerate(k) if z == key]); out[:, ix] = ix[rng.random((m, len(ix))).argsort(1)]
    return H[out]
w1 = W.mean(0); HP = perm(999)
def cosp(y): c = (w1*np.cos(2*np.pi*y/H)).sum(); z = (w1*np.cos(2*np.pi*y/HP)).sum(1); return c, z.mean(), (1+(z >= c-1e-12).sum())/1000
c = cosp(Y); print("   cosine, real", round(c[0], 3), "exchanged", round(c[1], 3), "p", c[2])
print("C. planted, 300 draws: share where the rule is met / where the cosine gives p<.05")
for kind in ("one", "many"):
    for s in (0, .1, .2, .3, .4, .5, .75, 1):
        a = b = 0
        for _ in range(300):
            z = H if kind == "one" else H*np.maximum(1, np.round(Y/H))
            y = np.where(rng.random(len(Y)) < s, np.maximum(.2, z+rng.normal(0, .3, len(Y))), Y)
            a += rule(errs(q, y)); b += cosp(y)[2] < .05
        print(f"   {kind:5s} q {s:.2f}  rule {a/300:.2f}  cosine {b/300:.2f}")
