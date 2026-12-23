"""Recount of #2042 (are there short angular jumps at annotated calls?). Own code from the plan's text. Exploratory, recordings reused.

  python3 T-2042-jumps.py DIR      DIR/retagged.csv and DIR/S06/*.mat

Question added, written before running: is the jump at the call, or do whales that are calling simply move more for a while? The controls lie
12 to 120 s earlier and at least 4 s from any call, so they can miss the whole bout. Move only the event window by -10 to +10 s, leave
the controls. Reading: "at the call" if the share of windows with an angular jump at 0 s is above the mean of the shares at -3, -2, +2 and
+3 s on at least two thirds of the dates that have any jump. Otherwise the excess belongs to the bout and not to the call.
Also counted: how many separate jumps stand behind the calls with a joint outlier, since calls a second apart can share one, and how
the date rule treats a date on which neither calls nor controls had any.
Needs NumPy and SciPy.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(sys.argv[1])
SKIP = {"sw061a", "sw061c", "sw090c", "sw115a", "sw133a", "sw133b", "sw134a"}  # not in the plan's list, another rate or a clock fault
OFF = list(range(-10, 11))


def load(path):
    m = loadmat(path, squeeze_me=True, variable_names=["p", "head", "pitch", "roll", "fs"])
    p, h, e, r = (np.asarray(m[k], float).ravel() for k in ("p", "head", "pitch", "roll"))
    ok = np.isfinite(p + h + e + r)
    ch, sh, ce, se, cr, sr = np.cos(h), np.sin(h), np.cos(-e), np.sin(-e), np.cos(r), np.sin(r)
    M = np.array([[ch * ce, ch * se * sr - sh * cr, ch * se * cr + sh * sr], [sh * ce, sh * se * sr + ch * cr, sh * se * cr - ch * sr],
                  [-se, ce * sr, ce * cr]])
    # rotation between neighbours from the chord of the two matrices, exact for small angles too
    chord = np.sqrt(((M[:, :, 1:] - M[:, :, :-1]) ** 2).sum((0, 1)))
    ang = np.degrees(2 * np.arcsin(np.clip(chord / math.sqrt(8), 0, 1)))
    dp = np.abs(np.diff(p))
    bad = ~(ok[1:] & ok[:-1])
    ang[bad] = dp[bad] = np.nan
    def out(x):
        z = x[600:len(p) - 601]
        z = z[np.isfinite(z)]
        mid = np.median(z)
        return np.nan_to_num(x) > mid + 6 * 1.4826 * np.median(abs(z - mid))
    A, P = out(ang), out(dp)
    near = P.copy()
    near[1:] |= P[:-1]
    near[:-1] |= P[1:]
    path = np.append(0, np.cumsum(np.nan_to_num(ang)))
    return dict(p=p, e=e, ok=np.append(0, np.cumsum(~ok)), A=A, P=P, J=A & near, path=path, n=len(p))


def whole(x, i):
    return 20 <= i and i + 10 < x["n"] and x["ok"][i + 11] == x["ok"][i - 20]


def has(x, k, i):
    return bool(x[k][i:i + 10].any())


calls = defaultdict(dict)
for r in csv.DictReader(open(ROOT / "retagged.csv", encoding="utf-8-sig")):
    try:
        t, n = float(r["TsTo"]), float(r["nClicks"])
    except ValueError:
        continue
    if math.isfinite(t) and n >= 2:
        calls[r["Tag"].strip()][r["REC"], r["TsTo"]] = int(math.floor(t * 10)), r["Focal"]

rows = []  # date, tag, sample, wearer?, profile, controls
for path in sorted((ROOT / "S06").glob("*prh10.mat")):
    tag = "sw" + path.name[5:9]
    if tag in SKIP or tag not in calls:
        continue
    x = load(path)
    marks = np.array(sorted(i for i, _ in calls[tag].values()))
    feat = lambda i: (x["p"][i] / 10, x["e"][i] / math.radians(15), (x["path"][i] - x["path"][i - 20]) / 5, (x["p"][i] - x["p"][i - 20]) / 2)
    for i, who in calls[tag].values():
        if i < 600 or i + 10 >= x["n"] - 600 or not whole(x, i):
            continue
        c = []
        for lag in range(12, 121, 6):
            j = i - 10 * lag
            if j >= 600 and j + 10 < x["n"] - 600 and abs(marks - j).min() > 40 and whole(x, j):
                c.append((round(sum(abs(a - b) for a, b in zip(feat(i), feat(j))), 8), lag, j))
        if len(c) >= 4:
            rows.append((path.name[2:4] + "_" + tag[2:5], tag, i, who, x, [k[2] for k in sorted(c)[:4]]))

dates = sorted({r[0] for r in rows})
tags = defaultdict(set)
for r in rows:
    tags[r[0]].add(r[1])


def by_date(value, use=rows):
    v = defaultdict(list)
    for r in use:
        v[r[0], r[1]].append(value(r))
    return np.array([np.mean([np.mean(v[d, t]) for t in sorted(tags[d]) if (d, t) in v]) if any((d, t) in v for t in tags[d]) else np.nan for d in dates])


print(f"{len(rows)} calls, {len({r[1] for r in rows})} tags, {len(dates)} dates")
for k, name in (("J", "joint"), ("A", "angular"), ("P", "pressure")):
    ev, co = by_date(lambda r: has(r[4], k, r[2])), by_date(lambda r: np.mean([has(r[4], k, j) for j in r[5]]))
    d = ev - co
    print(f"{name}: calls {sum(has(r[4], k, r[2]) for r in rows)} of {len(rows)}, controls {sum(has(r[4], k, j) for r in rows for j in r[5])} of {4 * len(rows)}, "
          f"by date {d.mean():+.5f}; dates up {np.sum(d > 0)}, down {np.sum(d < 0)}, nothing on either side {np.sum((ev == 0) & (co == 0))}")
steps = {(r[1], k) for r in rows for k in np.flatnonzero(r[4]["J"][r[2]:r[2] + 10]) + r[2]}
runs = sum((t, k - 1) not in steps and (t, k - 2) not in steps for t, k in steps)
print(f"separate joint outliers behind the calls: {runs}")
for k, name in (("A", "angular"), ("J", "joint")):
    share = {o: by_date(lambda r: has(r[4], k, r[2] + 10 * o) if whole(r[4], r[2] + 10 * o) else np.nan) for o in OFF}
    print(name, "share of windows by offset, s:", "  ".join(f"{o:+d} {100 * np.nanmean(share[o]):.2f}%" for o in OFF))
    side = np.mean([share[o] for o in (-3, -2, 2, 3)], axis=0)
    some = (share[0] + side) > 0
    print(f"    at 0 s above the neighbours (-3, -2, +2, +3) on {np.sum(share[0] > side)} of {some.sum()} dates, mean {100 * share[0].mean():.2f}% and {100 * side.mean():.2f}%")
for who, name in (("1.0", "wearer"), ("0.0", "other whale")):
    u = [r for r in rows if r[3] == who]
    s = [np.nanmean(by_date(lambda r: has(r[4], "A", r[2] + 10 * o), u)) for o in (-5, -3, 0, 3, 5)]
    print(f"calls of the {name} ({len(u)}): angular at -5, -3, 0, +3, +5 s:", " ".join(f"{100 * v:.1f}%" for v in s))
