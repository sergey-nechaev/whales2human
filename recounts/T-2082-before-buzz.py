"""Recount of the forecast in #2082 (does a buzz of one tag foretell that the other whale moves away in depth?), own code from the plan's text.

  python3 T-2082-before-buzz.py FOLDER      FOLDER/S429C/by-tag/TAG.txt (time, depth), FOLDER/S160W/Supplementary_data.Rdata

Added, exploratory, #2082's result known, none of these scores seen before writing:
  power    Against "repeat the last minute": extra metres toward the buzzer's depth at the forecasts, less the mean of the other ticks.
           Chance: the forecasts moved along the ticks of their direction, all steps. One-sided p for "away".
           A withdrawal of D metres is planted at the forecasts after they were moved; share of moves with p <= .05.
  all      The same for every buzz, without asking for a matched click sequence before it.
Reading: a withdrawal of D is ruled out only if it is found in at least 80% of the moves.
Needs NumPy and rdata.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
at = np.searchsorted
ZERO = {"sw18_140a": 0., "sw18_140b": 2093.46, "sw19_241a": 1567067565.2, "sw19_241b": 1567071795.2}
PAIRS = [("sw18_140a", "sw18_140b"), ("sw19_241a", "sw19_241b")]
root = Path(sys.argv[1])
import rdata  # noqa: E402
r = rdata.read_rda(root / "S160W" / "Supplementary_data.Rdata")
good, tab = np.asarray(r["fitBool_baseline"], bool), r["mtab"]
name, when = tab["ind"].astype(str).to_numpy(), tab["datetime"].to_numpy(float)


class Tag:
    def __init__(self, k):
        x = np.loadtxt(root / "S429C" / "by-tag" / f"{k}.txt")
        x = x[np.lexsort((x[:, 1], x[:, 0]))]
        self.k, own = k, x[:, 0]
        self.t, self.z = own + ZERO[k], x[:, 1]
        self.min = (when[name == k], good[name == k]) if k.startswith("sw19") else None
        g = np.diff(own)
        self.usual = self.t[(np.r_[9, g] > .2) & (np.r_[g, 9] > .2)]
        short = np.r_[False, np.diff(self.t) < .1, False]
        runs, n = [], 0
        while n < len(short) - 1:                       # runs of ten or more gaps, joined when up to 1 s apart
            if short[n + 1] and not short[n]:
                m = n + 1
                while short[m]:
                    m += 1
                if m - 1 - n >= 10:
                    if runs and self.t[n] - runs[-1][1] <= 1:
                        runs[-1][1] = self.t[m - 1]
                    else:
                        runs.append([self.t[n], self.t[m - 1]])
                n = m - 1
            n += 1
        self.buzz = np.array(runs)

    def depth(self, q):
        i = at(self.t, q, "right") - 1
        return np.where((i >= 0) & (q - self.t[i] <= 10), self.z[i], np.nan)

    def base(self, q):
        if self.min is None:
            return np.ones(len(q), bool)
        i = at(self.min[0], q, "right") - 1
        return (i >= 0) & self.min[1][i] & (q - self.min[0][i] < 60)


def matches(x, y):
    """(earliest and latest marked time, completion) for five usual clicks on both lists, four gaps equal within 2 ms, starts within 2.5 s"""
    out, gx, gy = [], np.diff(x), np.diff(y)
    lo, hi = at(y, x - 2.5, "right"), at(y, x + 2.5)
    for i in np.flatnonzero(hi[:-4] > lo[:-4]):
        for j in range(lo[i], min(hi[i], len(gy) - 3)):
            if (abs(gx[i:i + 4] - gy[j:j + 4]) < .002).all():
                out.append((*x[i:i + 5], *y[j:j + 5], max(x[i + 4], y[j + 4]) + .2))
    return np.array(out)


def rows(a, b, m):
    g = np.arange(max(a.t[0], b.t[0]) + 70, min(a.t[-1], b.t[-1]) + 1, 5)
    g = g[g <= min(a.t[-1], b.t[-1])]
    z, z0, w, w0, w1 = a.depth(g - 5), a.depth(g - 65), b.depth(g), b.depth(g - 60), b.depth(g - 20)
    x = np.c_[np.ones(len(g)), z, w, z - z0, w - w0, w - w1, np.sign(z - w)]
    y = b.depth(g + 60) - w
    ok = np.isfinite(x).all(1) & (z >= 200) & (w >= 200) & (abs(z - w) >= 30) & a.base(g - 5) & b.base(g)
    ok &= np.isfinite(y) & b.base(g + 60)
    i = at(a.buzz[:, 1], g - 5, "right") - 1
    buzz = (i >= 0) & (a.buzz[i, 1] > g - 10)
    start = np.full(len(g), np.inf)                      # completion of the first match with a mark within 300 s of g
    for k in np.flatnonzero(ok):
        near = (abs(m[:, :10] - g[k]) <= 300).any(1)
        if near.any():
            start[k] = m[near, 10].min()
    fire = buzz & (start < a.buzz[i, 0])
    return x[ok], y[ok], fire[ok], (start < g)[ok], buzz[ok]


T = {k: Tag(k) for k in ZERO}
data = []
for a, b in PAIRS:
    m = matches(T[a].usual, T[b].usual)
    data.append([(a[2:] + " to " + b[-1], *rows(T[a], T[b], m)), (b[2:] + " to " + a[-1], *rows(T[b], T[a], m))])
print("forecast fitted on the other encounter, moved 5 m away from the buzzer's depth; mean absolute error in m")
for test, train in (data, data[::-1]):
    beta = np.linalg.lstsq(np.concatenate([d[1] for d in train]), np.concatenate([d[2] for d in train]), rcond=None)[0]
    e, held, back, move = [], [], [], []
    for _, x, y, fire, use, _ in test:
        s = x[:, 6]
        r = s * (y - x @ beta)
        e.append(r[fire])
        held.append((s * y)[fire])
        back.append((s * (y - x[:, 4]))[fire])
        gain = (abs(r) - abs(r + 5))[use]
        f = fire[use]
        move += [(gain.sum() - v) / (len(gain) - 1) for v in gain[f]]
    e, held, back = map(np.concatenate, (e, held, back))
    print(f"  {test[0][0][:6]}: {len(e)} forecasts, " + ", ".join(f"{n} {abs(v).mean():.2f} -> {abs(v + 5).mean():.2f}" for n, v in
          (("context", e), ("hold depth", held), ("repeat last minute", back))) + f"; gain {(abs(e) - abs(e + 5)).mean():+.2f}, moved {np.mean(move):+.2f}")

rng = np.random.default_rng(1)
for label, col in (("matched before the buzz", 3), ("all buzzes", 5)):
    for pairs, title in ((data, "both"), (data[:1], "Dominica"), (data[1:], "Norway")):
        sets = []
        for d in (d for p in pairs for d in p):
            keep = d[4] if col == 3 else np.ones(len(d[2]), bool)
            v, f = (d[1][:, 6] * (d[2] - d[1][:, 4]))[keep], d[col][keep]
            if f.any():
                sets.append((v, np.flatnonzero(f)))
        n = sum(len(f) for _, f in sets)
        mean = sum(v.mean() * len(f) for v, f in sets) / n

        def moved(k):
            return sum(v[(f[None] + rng.integers(24, len(v) - 24, k)[:, None]) % len(v)].sum(1) for v, f in sets) / n - mean

        real, null = sum(v[f].sum() for v, f in sets) / n - mean, moved(20000)
        cut = np.quantile(null, .05)
        need = [f"{D} m {np.mean(moved(4000) - D <= cut):.0%}" for D in (5, 10, 15, 20, 30)]
        print(f"{label}, {title}: {n} cases, {real:+.2f} m toward, p away {(1 + (null <= real).sum()) / (len(null) + 1):.3f}; "
              f"95% of moves {np.quantile(null, .025):+.1f} to {np.quantile(null, .975):+.1f}; withdrawal found: {', '.join(need)}", flush=True)
