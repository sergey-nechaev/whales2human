"""Recount of #2123 and one question it leaves open. 23 December 2026, @sergey-nechaev with Claude Code.

Written from experiments/paired-quiet-plan.md; the author's program was read as text and not run.
    python3 -I T-2123-call-samples.py DIR     DIR/retag.csv (S19A), DIR/S06/*prh10.mat (S06 v2)

Part 1: rebuild the 102 calls and the errors of history, cue, always-lower and B alone.

Part 2, written before its first run. Why does "quieter after every call" win? In S06 the acceleration is
disturbed from about 0.6 s before to 1 s after marked calls (#2042). The recent window of B ends one second
after B's last click, so it always holds the call. The next window need not. Score again with every step that
lies within 0.8 s of any S19A call on the same tag left out of all windows (at least 15 of 49 steps must stay;
both versions on the same calls). Control: leave out as many steps, at the same places in the window, but
shifted to a random circular position inside it (200 draws).
Reading: the win of always-lower comes from the call samples if its gain over history is at most 0 on the clean
steps and stays above 0 in at least 95% of the controls. If it stays positive on clean steps, movement really
falls after the call or regresses to the mean, and the samples during calls do not explain it.
Whether the cue then beats always-lower is shown too; the frozen verdict of the page does not depend on it.
Part 2 is exploratory: three used dates, results of the page known.
"""
import csv, math, sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.io import loadmat

D = Path(sys.argv[1]); rows = defaultdict(list)
for line, r in enumerate(csv.DictReader(open(D/"retag.csv", encoding="utf-8-sig")), 2):
    tag = r["Tag"].strip()[2:]
    if tag not in ("078a", "078c", "090a", "090b", "091a", "091b"): continue
    try: n, t, f = int(float(r["nClicks"])), float(r["TsTo"]), float(r["Focal"])
    except ValueError: continue
    g = [r[f"ICI{k}"] for k in range(1, min(n, 41))]
    if not 3 <= n <= 41: continue
    x = [float(v or "nan") for v in g]
    w = (r.get("Whale") or "").strip()
    role = "A" if f == 1 and w and float(w) == 1 else "B" if f == 0 and w and float(w) != 1 else "?"
    rows[tag].append(dict(line=line, n=n, t=t, e=t+sum(x), x=x, g=[Fraction(v or "0") for v in g], role=role))
def same(u, v): return u["n"] == v["n"] and min(u["x"]+v["x"]) > 0 and all(abs(p-q) <= .002000000001 for p, q in zip(u["x"], v["x"]))
S = {}
for tag in rows:
    m = loadmat(D/f"S06/sw15_{tag}prh10.mat", variable_names=["A"]); stop = {"078a": 355700, "090b": 324550}.get(tag)
    S[tag] = np.linalg.norm(m["A"][:stop].astype(float), axis=1)
near = {}
for tag in rows:
    b = np.zeros(len(S[tag]), bool)
    for c in rows[tag]:
        if c["e"] == c["e"]: b[max(0, int((c["t"]-.8)*10)):max(0, math.ceil((c["e"]+.8)*10)+1)] = 1
    near[tag] = b[1:] | b[:-1]                                             # step k joins samples k and k+1
def quiet(tag, end, skip=None):
    if end < 49 or end >= len(S[tag]): return None
    st = np.abs(np.diff(S[tag][end-49:end+1]))
    if not np.isfinite(st).all(): return None
    if skip is None: return st.mean()
    return st[~skip].mean() if (~skip).sum() >= 15 else None
def mask(tag, end): return near[tag][end-49:end]
calls, lost = [], Counter()
for a, b, off in (("078a", "078c", -2466.838), ("090a", "090b", -1449.715), ("091a", "091b", -2000.202)):
    comp = [(u, v) for u in rows[a] for v in rows[b] if same(u, v)]
    bad = {id(m) for u, v in comp if u["role"] == v["role"] == "A" for m in (u, v)}
    ed = [(u, v) for u, v in comp if abs(v["t"]-u["t"]-off) <= .5 and abs(v["e"]-u["e"]-off) <= .5]
    deg = Counter(id(m) for e in ed for m in e)
    for u, v in ed:
        why = "several" if max(deg[id(u)], deg[id(v)]) > 1 else "roles" if {u["role"], v["role"]} != {"A", "B"} else "wearers" if id(u) in bad or id(v) in bad else "clicks" if u["n"] != 5 else "ok"
        lost[why] += 1
        if why == "ok": calls.append((a[:3], *((a, u, b, v) if u["role"] == "A" else (b, v, a, u))))
irr = lambda c: (max(c["g"])-min(c["g"]))/sum(c["g"])
K = []
for day, ta, u, tb, v in calls:
    pr = [(p["e"], p["line"], q["line"], p) for d, x, p, y, q in calls if x == ta and y == tb and 0 <= u["t"]-p["e"] <= 60 and q["e"] <= v["t"]]
    if not pr: lost["no predecessor"] += 1; continue
    K.append(dict(day=day, ta=ta, tb=tb, s=math.floor(10*u["e"]), t=math.floor(10*(v["e"]+1)), line=v["line"], even=irr(u) < irr(max(pr, key=lambda z: z[:3])[3])))
K.sort(key=lambda k: (k["tb"], k["t"], k["line"])); last = None
for i, k in enumerate(K):
    if last is None or last["tb"] != k["tb"] or k["t"]-last["t"] >= 50: burst = i
    k["burst"] = burst; last = k
print("links", dict(lost), "| calls", len(K), "bursts", len({k["burst"] for k in K}), "more even", sum(k["even"] for k in K))
NAMES = ("history", "cue", "always", "B alone")
def score(K, val):
    g = defaultdict(lambda: defaultdict(list))
    for k, (a, b, y) in zip(K, val):
        m = (a+3*b)/4; g[k["day"]][k["burst"]].append([abs(y-p) for p in (m, .8*m if k["even"] else m, .8*m, b)])
    d = {q: np.mean([np.mean(z, 0) for z in x.values()], 0)*1000 for q, x in g.items()}
    return np.mean(list(d.values()), 0), d
def show(name, K, val):
    e, d = score(K, val); r = np.array([y/((a+3*b)/4) for a, b, y in val])
    print(f"{name:26s}", len(K), " ".join(f"{n} {x:.3f}" for n, x in zip(NAMES, e)), f"| always gains {e[0]-e[2]:+.3f}, cue over always {e[2]-e[1]:+.3f} | median next/recent {np.median(r):.2f} |", " ".join(f"{q} {x[0]-x[2]:+.3f}" for q, x in d.items()))
raw = [(quiet(k["ta"], k["s"]), quiet(k["tb"], k["t"]), quiet(k["tb"], k["t"]+50)) for k in K]
show("published measure", K, raw)
M = [(mask(k["ta"], k["s"]), mask(k["tb"], k["t"]), mask(k["tb"], k["t"]+50)) for k in K]
print("share of steps within 0.8 s of a call: A recent %.2f, B recent %.2f, B next %.2f" % tuple(np.mean([[x.mean() for x in m] for m in M], 0)))
E3 = lambda k: ((k["ta"], k["s"]), (k["tb"], k["t"]), (k["tb"], k["t"]+50))
cl = [tuple(quiet(*w, m) for w, m in zip(E3(k), ms)) for k, ms in zip(K, M)]
ok = [i for i, c in enumerate(cl) if None not in c]; KK = [K[i] for i in ok]
show("same calls, published", KK, [raw[i] for i in ok]); show("same calls, clean steps", KK, [cl[i] for i in ok])
rng = np.random.default_rng(2123); G = []; C = []; R = []
for _ in range(200):
    val = [tuple(quiet(*w, np.roll(m, rng.integers(49))) for w, m in zip(E3(K[i]), M[i])) for i in ok]
    e, _d = score(KK, val); G.append(e[0]-e[2]); C.append(e[2]-e[1]); R.append(np.median([y/((a+3*b)/4) for a, b, y in val]))
print(f"control, 200 draws: always gains {np.mean(G):+.3f} (2.5-97.5% {np.percentile(G,2.5):+.3f} to {np.percentile(G,97.5):+.3f}), above 0 in {np.mean(np.array(G)>0):.0%}; cue over always {np.mean(C):+.3f}; median next/recent {np.mean(R):.2f}")
