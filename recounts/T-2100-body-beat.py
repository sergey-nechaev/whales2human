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
# --- added after the first run, exploratory: looser beats, half cycles, and the cosine on 2 March ---
print("D. exploratory: whole multiples with looser jitter, and half cycles (gap = nearest k*H/2)")
for kind, sd in (("many", .6), ("many", 1.), ("half", .3)):
    for s in (.3, .5, 1):
        a = b = b2 = 0
        for _ in range(200):
            h = H if kind == "many" else H/2
            y = np.where(rng.random(len(Y)) < s, np.maximum(.2, h*np.maximum(1, np.round(Y/h))+rng.normal(0, sd, len(Y))), Y)
            a += rule(errs(q, y)); b += cosp(y)[2] < .05
        print(f"   {kind:5s} jitter {sd} q {s:.2f}  rule {a/200:.2f}  cosine {b/200:.2f}")
print("E. exploratory: cosine on 2 March, H exchanged within tag and class, p one-sided")
for nm, c in (("both sensors", 7), ("acceleration only", 6), ("any window", None)):
    rr = [r for r in rows if r[0] == "2015-03-02" and (c is None or r[c])]
    u, W, k, G, P, H, Y = pack(rr); w1 = W.mean(0); HP = perm(9999)
    v = (w1*np.cos(2*np.pi*Y/H)).sum(); z = (w1*np.cos(2*np.pi*Y/HP)).sum(1)
    print("  ", nm, len(Y), round(v, 3), round(z.mean(), 3), "p", (1+(z >= v-1e-12).sum())/10000, " by tag", {t: (sum(x[0] == t for x in k), round(np.mean([np.cos(2*np.pi*a/b) for a, b, x in zip(Y, H, k) if x[0] == t]), 2)) for t in sorted({x[0] for x in k})})
    rec = [r for r in rows if r[0] != "2015-03-02" and (c is None or r[c])]; u, W, k, G, P, H, Y = pack(rec); w1 = W.mean(0); HP = perm(9999)
    v = (w1*np.cos(2*np.pi*Y/H)).sum(); z = (w1*np.cos(2*np.pi*Y/HP)).sum(1); pv = np.cos(2*np.pi*Y/H).mean(); pz = np.cos(2*np.pi*Y/HP).mean(1)
    print("     other dates", len(Y), round(v, 3), round(z.mean(), 3), "p", (1+(z >= v-1e-12).sum())/10000, " each return equal", round(pv, 3), round(pz.mean(), 3), "p", (1+(pz >= pv-1e-12).sum())/10000)
# --- second addition, exploratory: what could make the 2 March cosine without a beat? ---
print("F. exploratory: 2 March. Drift: H exchanged only among neighbours in time. Disturbance: samples within 0.8 s of any listed call left out of the fit")
calls = defaultdict(list)
for r in rd(ret): calls[r["Tag"][-4:]].append((float(r["TsTo"]), float(r["TsTo"]) + sum(float(r[f"ICI{j}"] or 0) for j in range(1, 41) if f"ICI{j}" in r)))
def body2(tag, t, shift=0.):
    hz, x = mats[tag]; e = int(np.ceil(round(t*hz, 6))); a = e-round(20*hz); w = x[a:e]; T = np.arange(a, e)/hz
    keep = np.ones(len(T), bool)
    for s, f in calls[tag]:
        if s+shift < t: keep &= ~((T >= s+shift-.8) & (T <= f+shift+.8))
    if keep.sum() < 80: return None
    t0, Ds = design(hz); w = w[keep]; base = rss(t0[keep], w[:, :7]); R = np.array([rss(D[keep], w[:, :7]) for D in Ds])
    a_ = 1-R[:, :3].sum(1)/base[:3].sum(); m_ = 1-R[:, 3:6].sum(1)/base[3:6].sum(); j, k = a_.argmax(), m_.argmax()
    ok = a_[j] >= .3 and np.sqrt(base[:3].sum()/keep.sum()) >= .02
    return 1/F[j], ok, ok and m_[k] >= .2 and abs(F[k]-F[j]) <= .0301, keep.sum()
R3 = []; body("061b", 5000.)
for (tag, rec), b in sorted(blocks.items()):
    if tag != "061b": continue
    for j, (t, i, own) in enumerate(b):
        if j < 2 or j+1 == len(b) or not all(z[2] for z in b[j-2:j+2]): continue
        g = [b[j-1][0]-b[j-2][0], t-b[j-1][0]]; y = b[j+1][0]-t
        if not all(1.25 <= z <= 10 for z in g) or not 0 < y <= 15: continue
        z = body(tag, t)
        if z: R3.append((t, rec, z[0], z[1], z[2], sum(g)/2, y, body2(tag, t), body2(tag, t, 2.2)))
def show(nm, t, H, P, Y):
    n = len(H); v = np.cos(2*np.pi*Y/H).mean(); far = np.abs(t[:, None]-t[None]); C = np.cos(2*np.pi*Y[:, None]/H[None])
    f = lambda lo, hi: [C[i][(far[i] >= lo) & (far[i] < hi)].mean() for i in range(n) if ((far[i] >= lo) & (far[i] < hi)).any()]
    out = [round(v, 3)]
    for w in (4, 6, 8):  # exchange inside runs of w returns next to each other in time
        o = t.argsort(); z = np.empty(4999)
        for m in range(4999):
            HH = H.copy(); s = rng.integers(w)
            for a in range(-s, n, w): ix = o[max(a, 0):a+w]; HH[ix] = H[rng.permutation(ix)]
            z[m] = np.cos(2*np.pi*Y/HH).mean()
        out.append(f"runs of {w}: {z.mean():.3f} p {(1+(z >= v-1e-12).sum())/5000:.4f}")
    print("  ", nm, n, *out, "| H of calls at 1-20, 20-60, 60-300, >300 s:", *(round(float(np.mean(f(a, b))), 3) for a, b in ((1, 20), (20, 60), (60, 300), (300, 1e9))), "| cos with P for the gap", round(np.cos(2*np.pi*P/H).mean(), 3), "| corr H,gap", round(np.corrcoef(H, Y)[0, 1], 2), "H,P", round(np.corrcoef(H, P)[0, 1], 2))
arr = lambda L: map(np.array, zip(*L))
show("both sensors", *arr([(r[0], r[2], r[5], r[6]) for r in R3 if r[4]]))
show("acceleration only", *arr([(r[0], r[2], r[5], r[6]) for r in R3 if r[3]]))
for nm, c in (("calls left out", 7), ("sham, same gaps 2.2 s later", 8)):
    show(nm+", both sensors", *arr([(r[0], r[c][0], r[5], r[6]) for r in R3 if r[c] and r[c][2]]))
    show(nm+", rows of the page", *arr([(r[0], r[c][0], r[5], r[6]) for r in R3 if r[4] and r[c]]))
t = np.array([r[0] for r in R3 if r[4]]); print("   the 37 returns span", round((t.max()-t.min())/60), "min; runs with gaps over 60 s:", 1+int((np.diff(np.sort(t)) > 60).sum()))
# --- third addition, exploratory, 23 December, after the comment was posted: the p of E treats 37 returns as independent ---
print("G. exploratory: 2 March, whole runs exchanged (a new run after 60 s without a return) and the whole series turned")
def runs(nm, t, H, P, Y):
    o = t.argsort(); t, H, Y = t[o], H[o], Y[o]; n = len(t); r = np.r_[0, np.cumsum(np.diff(t) > 60)]; m = r[-1]+1; size = np.bincount(r)
    C = np.cos(2*np.pi*Y[:, None]/H[None]); M = np.array([[C[np.ix_(r == a, r == b)].mean() for b in range(m)] for a in range(m)])
    st = lambda q: (size*M[np.arange(m), q]).sum()/n
    v = st(np.arange(m)); z = np.array([st(rng.permutation(m)) for _ in range(9999)])
    turn = np.array([C[np.arange(n), (np.arange(n)+s) % n].mean() for s in range(n)])
    print("  ", nm, n, "returns in", m, "runs, sizes", *size, "| own run", round(v, 3), "other runs", round(z.mean(), 3), "p", round((1+(z >= v-1e-12).sum())/10000, 4),
          "| own call", round(turn[0], 3), "turned", round(turn[1:].mean(), 3), "p", round((turn >= turn[0]-1e-12).mean(), 3))
runs("both sensors", *arr([(r[0], r[2], r[5], r[6]) for r in R3 if r[4]]))
runs("acceleration only", *arr([(r[0], r[2], r[5], r[6]) for r in R3 if r[3]]))
