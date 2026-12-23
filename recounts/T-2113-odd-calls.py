"""Recount of #2113 (do unfamiliar calls come back the same day?) and one other rival. Own code, from the plan's text.

  python3 T-2113-odd-calls.py PACIFIC_TABLE [WORLDS]

The planned slips change every gap by itself. A whale can also make the whole call faster or slower.
Written before any run, exploratory because #2113's result was known:
  tempo share = part of the variation between alike familiar calls of one day that is common to all gaps (log scale).
  Rival = the planned slips, but with that share of the random factor common to all gaps of a call.
  Reading: if the excess of real calls over this rival is under half of the planned one, the choice of slips carries
  much of the result. If it stays above 8 points, the result does not hang on it. Otherwise partly.
Also counted: how many kept calls equal a familiar call of their clan, place and day played at another speed.
Added after the first run: the same score with those calls taken out of the real calls and of the slips alike, as the
plan does with one-click cases, and over 20 other deals of the dates.
Needs NumPy.
"""
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LIM = .15


def read(path, deal=None):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        n = int(r["nclicks"])
        if len(r["date"]) == 10 and 3 <= n <= 11:
            g = [float(r[f"ICI{k}"]) for k in range(1, n)]
            if min(g) > 0:
                rows.append((n, (r["clan_name"], r["loc"], r["date"]), g))
    day = {d: k % 2 for k, d in enumerate(sorted({c[2] for _, c, _ in rows}))}
    if deal is not None:                                # neighbours still part, a coin says which half each gets
        coin = np.random.default_rng(deal).integers(0, 2, len(day))
        day = {d: h ^ int(coin[k // 2]) for k, (d, h) in enumerate(day.items())}
    cells = {c: k for k, c in enumerate(sorted({c for _, c, _ in rows}))}
    T = {}
    for n in range(3, 12):
        s = [r for r in rows if r[0] == n]
        T[n] = [np.array([r[2] for r in s]), np.array([cells[r[1]] for r in s]), np.array([day[r[1][2]] for r in s])]
        T[n].append(odd(T[n][0], T[n][2], T[n]))
    return T, list(cells)


def dist(a, b):
    m = (a.mean(1)[:, None] + b.mean(1)[None]) / 2
    d = np.zeros((len(a), len(b)))
    for k in range(a.shape[1]):
        np.maximum(d, np.abs(a[:, k][:, None] - b[:, k][None]), out=d)
    return d / m


def odd(g, half, t):
    out = np.ones(len(g), bool)
    for h in (0, 1):
        i, o = np.flatnonzero(half == h), t[0][t[2] != h]
        for s in range(0, len(i), 500):
            out[i[s:s + 500]] = dist(g[i[s:s + 500]], o).min(1) > LIM
    return out


def drops(x):
    """Every way to lose one click: an end click, or an inner one whose two gaps join."""
    out = [x[:, 1:], x[:, :-1]]
    for k in range(x.shape[1] - 1):
        out.append(np.concatenate([x[:, :k], x[:, k:k + 2].sum(1, keepdims=True), x[:, k + 2:]], 1))
    return out


def one_click(T, n, g, cell):
    out = np.zeros(len(g), bool)
    for m in (n - 1, n + 1):
        G, C, _, O = T[m]
        for c in np.unique(cell):
            i, z = np.flatnonzero(cell == c), G[(C == c) & ~O]
            if len(z):
                A, B = (drops(g[i]), [z]) if m < n else ([g[i]], drops(z))
                for a in A:
                    for b in B:
                        out[i] |= (dist(a, b) <= LIM).any(1)
    return out


def twin(g, cell):
    out = np.zeros(len(g), bool)
    for c in np.unique(cell):
        i = np.flatnonzero(cell == c)
        ok = (dist(g[i], g[i]) <= LIM) & (np.abs(g[i][:, None] - g[i][None]).max(2) > .002 + 1e-9)
        np.fill_diagonal(ok, False)
        out[i] = ok.any(1)
    return out


def other_speed(T, n, g, cell):
    G, C, _, O = T[n]
    out = np.zeros(len(g), bool)
    for q in np.unique(cell):
        i, z = np.flatnonzero(cell == q), G[(C == q) & ~O]
        if len(z):
            out[i] = (dist(g[i] / g[i].mean(1, keepdims=True), z / z.mean(1, keepdims=True)) <= LIM).any(1)
    return out


def score(T, calls, speed=False):
    h, c, who = [], [], []
    for n, (g, cell) in calls.items():
        k = ~one_click(T, n, g, cell)
        if speed:
            k &= ~other_speed(T, n, g, cell)
        h.append(twin(g[k], cell[k]))
        c.append(cell[k])
        who.append((n, k))
    return np.concatenate(h), np.concatenate(c), who


def tempo_share(T):
    a = b = 0.
    k = 0
    for n in range(4, 11):
        G, C, _, O = T[n]
        for c in np.unique(C):
            x = G[(C == c) & ~O]
            if len(x) < 2:
                continue
            i, j = np.nonzero(np.triu(dist(x, x) <= LIM, 1))
            if len(i):
                d = np.log(x[i]) - np.log(x[j])
                res = d.var(1, ddof=1)
                w = 1 / len(i)                      # each day and click number once
                a += w * (d.mean(1) ** 2 - res / (n - 1)).sum()
                b += w * res.sum()
                k += 1
    return a / (a + b), k


def world(job):
    path, seed, share, deal = job
    T, cells = read(path, deal)
    rng, calls = np.random.default_rng(seed), {}
    clan = np.array([c[0] for c in cells])
    for n in range(4, 11):
        G, C, H, O = T[n]
        at, fam = np.flatnonzero(O), np.flatnonzero(~O)
        par = []
        for i in at:
            p = fam[C[fam] == C[i]]
            if not len(p):
                p = fam[clan[C[fam]] == clan[C[i]]]
            par.append(rng.choice(p if len(p) else fam))
        par, g, todo, sd = np.array(par), np.zeros((len(at), n - 1)), np.arange(len(at)), .10
        while len(todo):
            z = np.sqrt(share) * rng.normal(size=(len(todo), 1)) + np.sqrt(1 - share) * rng.normal(size=(len(todo), n - 1))
            x = G[par[todo]] * np.exp(sd * z)
            ok = odd(x, H[at[todo]], T[n])
            g[todo[ok]] = x[ok]
            todo, sd = todo[~ok], sd + .05
        calls[n] = g, C[at]
    real = {n: (T[n][0][T[n][3]], T[n][1][T[n][3]]) for n in range(4, 11)}
    names = np.array([c[0] for c in cells])
    out = []
    for x in (calls, real):
        for speed in (False, True):
            h, c, _ = score(T, x, speed)
            out.append((h.mean(), len(h), {k: h[names[c] == k].mean() for k in np.unique(names[c])}))
    return share, deal, out


def main():
    path, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
    T, cells = read(path)
    real = {n: (T[n][0][T[n][3]], T[n][1][T[n][3]]) for n in range(4, 11)}
    h, c, kept = score(T, real)
    print(f"unfamiliar {sum(len(g) for g, _ in real.values())}, kept {len(h)}, with a twin {h.mean():.4f}")
    f = np.concatenate([other_speed(T, n, real[n][0][k], real[n][1][k]) for n, k in kept])
    print(f"equal to a familiar call of the day at another speed: {f.sum()} ({f.mean():.3f}); with a twin {h[f].mean():.3f}, the others {h[~f].mean():.3f}")
    s, k = tempo_share(T)
    print(f"tempo share between alike familiar calls of a day: {s:.3f} ({k} days and click numbers)")
    jobs = [(path, 100 + w, x, None) for x in (0., s, 1.) for w in range(count)]
    jobs += [(path, 1000 + 10 * d + w, x, d) for x in (0., s) for d in range(20) for w in range(5)]
    got = defaultdict(list)
    with ProcessPoolExecutor(6) as pool:
        for x, d, v in pool.map(world, jobs):
            got[x, d].append(v)
    for x in (0., s, 1.):
        for speed in (0, 1):
            v, r = [w[speed][0] for w in got[x, None]], got[x, None][0][2 + speed]
            clans = {k: (r[2][k], np.mean([w[speed][2].get(k, 0) for w in got[x, None]])) for k in r[2] if k != "#N/A"}
            line = (f"slips with tempo share {x:.3f}{', other-speed calls out' if speed else ''}: real {r[0]:.4f} of {r[1]}, "
                    f"slips {np.mean(v):.4f} ({min(v):.4f} to {max(v):.4f}), excess {r[0] - np.mean(v):+.4f}, clans above {sum(a > b for a, b in clans.values())} of {len(clans)}")
            if x < 1:
                e = [got[x, d][0][2 + speed][0] - np.mean([w[speed][0] for w in got[x, d]]) for d in range(20)]
                line += f"; 20 deals {np.mean(e):+.3f} ({min(e):+.3f} to {max(e):+.3f}), 10 points or more in {sum(v >= .1 for v in e)}"
            print(line, flush=True)

if __name__ == "__main__":
    main()
