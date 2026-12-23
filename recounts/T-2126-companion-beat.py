"""Recount of #2126 (does the change in one whale's search beat tell how deep the other will hunt?). Own code from the plan's text.

  python3 T-2126-companion-beat.py clall.txt

Question added, written before running: could the planned rule have kept a true effect of the size it assumes? Keep the real cases, baselines
and cues, shuffle the misses of the baseline (Y - F) among the cases of one date, add S metres per second of A's change, S known, and score
as planned: gain of 50 * cue, and "kept" = gain >= 1 m, sign-flip tail <= .05 and a gain under every date deletion.
Reading: if S = 50, the planned guess, is kept in fewer than 80% of worlds, the loss does not retire a link of that size.
Second, a more sensitive score of the same cases: the slope of the baseline's miss on the cue, both centred by date, against the same
shuffles; its power at each S beside it.
Needs NumPy.
"""
import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np

PAIRS = {"2010-08-10": ("pm10_222a", "pm10_222b", 960), "2010-08-16": ("pm10_228a", "pm10_228b", 6600),
         "2014-04-29": ("sw14_119a", "sw14_119b", 1870.17), "2015-03-02": ("sw15_061b", "sw15_061c", 3833.84),
         "2015-03-19": ("sw15_078a", "sw15_078b", 1224.22), "2015-03-31": ("sw15_090a", "sw15_090b", 1449.72),
         "2015-04-01": ("sw15_091a", "sw15_091b", 2011.47), "2018-05-20": ("sw18_140a", "sw18_140b", 2093.46),
         "2021-08-03": ("sw21_215a", "sw21_215b", 13570.05)}


def tracks(path):
    want = {t for a, b, _ in PAIRS.values() for t in (a, b)}
    got = defaultdict(dict)
    for line in open(path):
        f = line.split()
        tag = f[2].strip('"') if len(f) == 4 else ""
        if tag in want and "NA" not in (f[1], f[3]):
            got[tag].setdefault(round(float(f[1]), 6), float(f[3]))
    return {k: (np.array(sorted(v)), np.array([v[t] for t in sorted(v)])) for k, v in got.items()}


def openings(t, z):
    """[start, beat, movement, hunting depth or None] of every descent that passes the screen at 180 s."""
    first = np.r_[0, np.flatnonzero(np.diff(t) >= 300) + 1, len(t)]
    out = []
    for i, j in zip(first, first[1:]):
        e, d = t[i:j] - t[i], z[i:j]
        k = e <= 180
        gap, at = np.diff(e[k]), e[k][1:]
        ok = (gap >= .2 - 1e-9) & (gap <= 3 + 1e-9)
        late, tail = k & (e > 120), gap[ok & (at > 120)]
        if ok.sum() < 30 or late.sum() < 10 or len(tail) < 10:
            continue
        speed = np.polyfit(e[late], d[late], 1)[0]
        if speed < .5:
            continue
        m = [d[(e >= 60 * b) & (e < 60 * b + 60)] for b in range(10, 20)]
        m = [x.mean() for x in m if len(x) >= 10]
        out.append((t[i], np.median(tail), d[late][-1] + 60 * speed, np.median(m) if len(m) >= 8 else None))
    return out


def copied(start, t, other, shift, end):
    """Five marks of this opening repeated on the other tag by the decision (other clock = this clock + shift)."""
    m = t[(t >= start) & (t <= start + 180)]
    g, h = np.diff(m), np.diff(other)
    for i in range(len(m) - 4):
        lo, hi = np.searchsorted(other, [m[i] + shift - 2.5, m[i] + shift + 2.5])
        for j in range(lo, min(hi, len(other) - 4)):
            if other[j + 4] <= end and np.abs(h[j:j + 4] - g[i:i + 4]).max() <= .002 + 1e-7:
                return True
    return False


def cases(tr):
    out, why = [], Counter()
    ops = {k: openings(*v) for k, v in tr.items()}
    for day, (one, two, delta) in PAIRS.items():
        for a, b, off in ((one, two, -delta), (two, one, delta)):  # A clock + off = B clock
            A, B, ta, tb = ops[a], ops[b], tr[a][0], tr[b][0]
            for j, y in enumerate(B):
                now = y[0] + 180
                near = [i for i, x in enumerate(A) if 120 <= y[0] - x[0] - off <= 3600]
                if j == 0 or not near or near[-1] == 0:
                    why["first B" if j == 0 else "no A" if not near else "first A"] += 1
                    continue
                i = near[-1]
                if any(copied(o[0], ta, tb, off, now) for o in A[i - 1:i + 1]) or any(copied(o[0], tb, ta, -off, now - off) for o in B[j - 1:j + 1]):
                    why["copy"] += 1
                    continue
                last = B[j - 1][3]
                if last is None or B[j - 1][0] + 1200 > now or y[3] is None:
                    why["no depth"] += 1
                    continue
                known = [x[3] for x in A[:i + 1] if x[3] is not None and x[0] + off + 1200 <= now - 120]
                f = last + .25 * ((known[-1] if known else last) - last) + .25 * (y[2] - B[j - 1][2]) + .125 * (A[i][2] - A[i - 1][2]) + 100 * (y[1] - B[j - 1][1])
                out.append((day, f, A[i][1] - A[i - 1][1], y[3]))
    return out, why, sum(map(len, ops.values()))


tr = tracks(sys.argv[1])
rows, why, n = cases(tr)
day, F, cue, Y = np.array([r[0] for r in rows]), *np.array([r[1:] for r in rows]).T
days = sorted(set(day))
group = [np.flatnonzero(day == d) for d in days]
signs = np.array(list(product([-1, 1], repeat=len(days))))
miss = Y - F


def gains(miss):
    g = np.abs(miss) - np.abs(miss - 50 * cue)
    return np.array([g[i].mean() for i in group])


def kept(g):
    return g.mean() >= 1 and np.mean((signs * g).mean(1) >= g.mean() - 1e-9) <= .05 and min(g.sum() - g) > 0


w = np.concatenate([np.full(len(i), 1 / len(i)) for i in group])[np.argsort(np.concatenate(group))]
x = cue - np.array([cue[day == d].mean() for d in day])


def slope(miss):
    return (w * x * miss).sum() / (w * x * x).sum()


print(f"{sum(len(v[0]) for v in tr.values())} marks, {n} openings, {len(rows)} cases on {len(days)} dates, left out {dict(why)}")
err = lambda p: np.mean([np.abs(Y - p)[i].mean() for i in group])
g = gains(miss)
print(f"error {err(F):.2f} -> {err(F + 50 * cue):.2f} m, gain {g.mean():+.3f}, helped {(np.abs(miss) > np.abs(miss - 50 * cue)).sum()}")
print(f"size of the correction 50 * cue: median {np.median(abs(50 * cue)):.2f} m, middle 80% {np.quantile(abs(50 * cue), .1):.2f} to {np.quantile(abs(50 * cue), .9):.2f}, largest {abs(50 * cue).max():.1f}")
rng = np.random.default_rng(2126)


def world(s, base=miss):
    m = base - 0
    for i in group:
        m[i] = base[rng.permutation(i)]
    return m + s * cue


null = np.array([slope(world(0)) for _ in range(10000)])
cut, real = np.quantile(null, .95), slope(miss)
print(f"slope of the miss on the cue: {real:+.0f} m per s, one-sided p {(1 + (null >= real).sum()) / 10001:.3f}; shuffles reach {cut:+.0f} in 5%")
for s in (0, 50, 100, 150, 200, 400):
    m = [world(s) for _ in range(1000)]
    gs = [gains(v) for v in m]
    print(f"true {s:4d} m per s: planned gain {np.mean([v.mean() for v in gs]):+.2f} m, positive {np.mean([v.mean() > 0 for v in gs]):.0%}, kept by the plan {np.mean([kept(v) for v in gs]):.1%}, "
          f"slope found {np.mean([slope(v) > cut for v in m]):.0%}, slope as low as the real one {np.mean([slope(v) <= real for v in m]):.1%}, "
          f"planned gain as low as the real one {np.mean([v.mean() <= g.mean() for v in gs]):.1%}")
print("without 2010-08-16:", end=" ")
o = day != "2010-08-16"
print(f"slope {(w * x * miss)[o].sum() / (w * x * x)[o].sum():+.0f}; by date", {str(d): round(float((x * miss)[i].sum() / (x * x)[i].sum())) for d, i in zip(days, group) if len(i) > 2})
