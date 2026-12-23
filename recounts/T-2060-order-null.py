"""Recount of #2060 (does the slope of scatter on gap length inside uneven codas beat shuffled gap order?), own code from the plan's text.

  python3 T-2060-order-null.py pacific_coda_data.csv

Question added before running anything: can this shuffle ever call a slope real? Artificial calls with the real groups, mean rhythms, call
durations and size of scatter, but with scatter that grows as gap to the power B, B known: 0 (same ms), 0.5, 1 (same per cent).
Reading, fixed now: if calls made with B = 1 pass (p <= .05) in fewer than 80% of worlds, "does not exceed the shuffle" says nothing about
the slope. The slope that B = 0 gives is then the fitting reference for "scatter does not grow", and the real slope is set against it.
Needs NumPy.
"""
import csv
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def load(path):
    seen, raw = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        d, c, t = r["date"].strip(), r["clan_name"].strip(), r["coda_type"].strip()
        n = float(r["nclicks"] or "nan")
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", d) or c in ("", "#N/A") or t in ("", "#N/A") or n not in range(5, 11):
            continue
        n = int(n)
        try:
            g = np.array([float(r[f"ICI{k}"]) for k in range(1, n)])
        except ValueError:
            continue
        if not np.isfinite(g).all() or g.min() < .015 or any(abs(g - o).max() <= .002 for o in seen[d, c, n]):
            continue
        seen[d, c, n].append(g)
        raw[d, c, t, n].append(g)
    return [(k[0], np.array(v)) for k, v in sorted(raw.items()) if len(v) >= 8]


def residual(x):
    n, m = x.shape
    loo = (x.sum(0) - x) / (n - 1)
    return x - loo * (x.sum(1) / loo.sum(1))[:, None]


def slope(groups):
    """The slope and the number of uneven groups, calls and dates."""
    num = den = calls = 0.
    dates = []
    for d, x in groups:
        n, m = x.shape
        mean = x.mean(0)
        if mean.max() / mean.min() < 1.3:
            continue
        a, b = np.log(mean), .5 * np.log((residual(x) ** 2).mean(0) * m / (m - 1))
        a = a - a.mean()
        num += n * (a * (b - b.mean())).sum()
        den += n * (a * a).sum()
        dates.append(d)
        calls += n
    return num / den, len(dates), int(calls), len(set(dates))


def shuffled(groups, rng):
    return [(d, rng.permuted(x, axis=1)) for d, x in groups]


def world(groups, power, rng):
    out = []
    for d, x in groups:
        mean = x.mean(0)
        rms = np.sqrt((residual(x) ** 2).mean())
        sd = mean ** power
        sd *= rms / np.sqrt((sd ** 2).mean())
        base = np.outer(x.sum(1) / mean.sum(), mean)
        out.append((d, np.maximum(base + rng.normal(size=x.shape) * sd, .005)))
    return out


def one(job):
    path, power, seed, draws = job
    rng, groups = np.random.default_rng([seed, int(power * 10)]), load(path)
    w = world(groups, power, rng)
    real = slope(w)[0]
    null = np.array([slope(shuffled(w, rng))[0] for _ in range(draws)]) if draws else np.array([np.nan])
    return power, real, np.median(null), (1 + (null >= real).sum()) / (1 + len(null))


if __name__ == "__main__":
    path = sys.argv[1]
    groups, rng = load(path), np.random.default_rng(2060)
    real = slope(groups)
    null = np.array([slope(shuffled(groups, rng))[0] for _ in range(499)])
    print(f"real calls: slope {real[0]:+.6f}, {real[1]} groups, {real[2]} calls, {real[3]} dates; shuffled median {np.median(null):+.3f}, "
          f"95% {np.quantile(null, .95):+.3f}, lowest {null.min():+.3f}, at least as large in {np.mean(null >= real[0]):.1%}", flush=True)
    with ProcessPoolExecutor(5) as pool:
        got = list(pool.map(one, [(path, b, s, 99) for b in (0, .5, 1) for s in range(20)]))
        for b in (0, .5, 1):
            r = np.array([g[1:] for g in got if g[0] == b])
            print(f"made with scatter ~ gap^{b}: slope {r[:, 0].mean():+.3f} ({r[:, 0].min():+.3f} to {r[:, 0].max():+.3f}), its shuffles {r[:, 1].mean():+.3f}, passes in {np.mean(r[:, 2] <= .05):.0%} of 20 worlds, p {r[:, 2].min():.2f} to {r[:, 2].max():.2f}", flush=True)
        r = np.array([g[1] for g in pool.map(one, [(path, 0, 1000 + s, 0) for s in range(200)])])
    print(f"200 more worlds with the same scatter in ms: slope {r.mean():+.3f}, highest {r.max():+.3f}; real {real[0]:+.3f}")
