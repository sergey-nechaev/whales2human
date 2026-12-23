"""Recount of #2066 (does a buzz of one tagged whale bring one of the other 3 to 30 s later?), own code from the plan's text.

  python3 T-2066-buzz.py FOLDER      FOLDER/S429C/by-tag/TAG.txt (time, depth), FOLDER/S160W/Supplementary_data.Rdata

Seen before writing the variants: sw19_255c lists 942 buzzes, 0.9 s long and at 1 m depth in the median. No score of a variant.
Variants, exploratory, #2066's result known:
  deep    a buzz counts, for caller and listener, only if it starts at 100 m or deeper
  clear   deep, with at least 20 short gaps and a median gap under 0.1 s
Reading: the verdict "did not repeat" stands in a variant if p > .05. Dates need 20 events, as in the plan.
Power: at 60 wrong clocks taken as true, one in ten Y = 0 turned to 1; share with p <= .05.
Needs NumPy and rdata.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
at = np.searchsorted
PAIRS = [("sw03_253a", "sw03_253b", 582.55), ("sw03_253a", "sw03_253c", 2363.91), ("sw03_253b", "sw03_253c", 1781.36),
         ("sw19_255b", "sw19_255c", 3092.0), ("sw19_259a", "sw19_259b", 3804.0)]
ZERO = {"sw19_255b": 1568272302.4, "sw19_255c": 1568275394.4, "sw19_259a": 1568625922.4, "sw19_259b": 1568629726.4}
WRONG = np.r_[-1200:-119, 120:1201].astype(float)


def runs(t):
    s = np.diff(t) < .2
    d = np.diff(np.r_[0, s.astype(int), 0])
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    a, b = a[b - a >= 3], b[b - a >= 3]
    new = np.r_[True, t[a[1:]] - t[b[:-1]] >= .5]
    a, b = a[new], b[np.r_[new[1:], True]]
    k = np.array([s[x:y].sum() >= 10 for x, y in zip(a, b)], bool)
    return a[k], b[k]


def usual(t):
    g = np.diff(t)
    return t[(np.r_[9, g] > .2) & (np.r_[g, 9] > .2)]


def same(x, y):
    """Clicks of x inside four gaps in a row that y repeats, each to 2 ms, within 2.5 s. The rule is that of
    shared() in experiments/next_click.py; #2066's plan only says "usual clicks that both lists hold"."""
    hit, gx, gy = np.zeros(len(x), bool), np.diff(x), np.diff(y)
    lo, hi = at(y, x - 2.5, "right"), at(y, x + 2.5)
    for i in range(len(gx) - 3):
        for j in range(lo[i], min(hi[i], len(gy) - 3)):
            if (abs(gx[i:i + 4] - gy[j:j + 4]) < .002).all():
                hit[i:i + 5] = True
    return hit


def main():
    root = Path(sys.argv[1])
    T, Z = {}, {}
    for k in {x for p in PAIRS for x in p[:2]}:
        x = np.loadtxt(root / "S429C" / "by-tag" / f"{k}.txt")
        T[k], i = np.unique(x[:, 0], return_index=True)
        Z[k] = x[i, 1]
    import rdata
    r = rdata.read_rda(root / "S160W" / "Supplementary_data.Rdata")
    good, tab = np.asarray(r["fitBool_baseline"], bool), r["mtab"]
    loud = {k: np.array([]) for k in T}
    for k, zero in ZERO.items():
        i = (tab["ind"].astype(str) == k).to_numpy()
        quiet = np.sort(tab["datetime"].to_numpy(float)[i][good[i]] - zero)      # starts of baseline minutes
        g = np.arange(T[k][0], T[k][-1], 10.)
        j = at(quiet, g, "right") - 1
        loud[k] = g[~((j >= 0) & (g - quiet[np.maximum(j, 0)] < 60))]
    both = {k: [loud[k]] for k in T}
    for a, b, o in PAIRS:
        x, y = usual(T[a]), usual(T[b]) + o
        for u, v, k, m, back in (x, y, a, b, o), (y, x, b, a, -o):
            hit = same(u, v)
            z = u if k == a else u - o                      # on its own clock
            both[k].append(z[hit])
            both[m].append(z[hit] - back)
    bad = {k: np.unique(np.concatenate(v)) for k, v in both.items()}

    def score(kind):
        B = {}
        for k, t in T.items():
            a, b = runs(t)
            ok = np.ones(len(a), bool)
            if kind != "plan":
                ok = Z[k][a] >= 100
            if kind == "clear":
                g = np.diff(t)
                ok &= np.array([(g[x:y] < .2).sum() >= 20 and np.median(g[x:y]) < .1 for x, y in zip(a, b)], bool)
            B[k] = t[a[ok]], t[b[ok]]
        bout = {k: t[np.r_[True, np.diff(t) >= 300]] for k, t in T.items()}

        def state(k, t):
            """listener in state, group by time since its last buzz, buzz near, buzz later"""
            r, u, (s, e) = T[k], usual(T[k]), B[k]
            e, s = np.r_[-np.inf, e], np.r_[-np.inf, s]
            last = e[at(s, t, "right") - 1]
            ok = (at(u, t) - at(u, t - 10) >= 5) & (at(r, t) > at(r, t - 2)) & (last < t - 10)
            done = e[at(e, t, "right") - 1]
            here = bout[k][np.maximum(at(bout[k], r[np.maximum(at(r, t) - 1, 0)], "right") - 1, 0)]
            g = np.digitize(np.where(done >= here, t - done, np.inf), [30, 90, 300])
            hit = lambda a, b: at(s, t + b, "right") > at(s, t + a, "right")
            clean = at(bad[k], t + 120, "right") == at(bad[k], t - 40)
            return ok & clean, g, hit(3, 30), hit(63, 90)

        share = {}
        for k, t in T.items():
            m = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
            m = m[(m - 10 >= t[0]) & (m + 90 <= t[-1])]
            ok, g, y, f = state(k, m)
            share[k] = [np.array([v[ok & (g == q)].mean() if (ok & (g == q)).sum() >= 20 else v[ok].mean() for q in range(4)]) for v in (y, f)]
        W = np.r_[0., WRONG]
        dates = sorted({a[:8] for a, _, _ in PAIRS})
        N, E, F = (np.zeros((3, len(W))) for _ in range(3))
        cells, lines = [], []
        for L, P, o in PAIRS + [(b, a, -o) for a, b, o in PAIRS]:
            s, e = B[P]
            p = s[np.r_[True, s[1:] - e[:-1] > 10]]
            p = p[at(bad[P], p + 120, "right") == at(bad[P], p - 40)]
            span = np.diff(np.r_[bout[L], np.inf])
            hours = sum(T[L][at(T[L], x + w) - 1] - x for x, w in zip(bout[L], span)) / 3600
            if len(B[L][0]) / hours < 10 or ((s + o >= T[L][0]) & (s + o <= T[L][-1])).sum() < 20:
                lines.append(f"    {L} <- {P}: too few buzzes")
                continue
            t = p[:, None] + o + W
            lo, hi = np.maximum(T[L][0], T[P][0] + o + W), np.minimum(T[L][-1], T[P][-1] + o + W)
            ok, g, y, f = state(L, t)
            ok &= (t - 10 >= lo) & (t + 90 <= hi)
            d = dates.index(L[:8])
            N[d] += ok.sum(0)
            E[d] += np.where(ok, y - share[L][0][g], 0).sum(0)
            F[d] += np.where(ok, f - share[L][1][g], 0).sum(0)
            cells.append((d, ok, y))
            lines.append(f"    {L} <- {P}: {ok[:, 0].sum()} events")
        q = N[:, 0] >= 20
        D, C = (E / N)[q], ((E - F) / N)[q]
        fill = lambda x: np.where(np.isnan(x), np.nanmean(x, 1, keepdims=True), x).mean(0)
        D0, C0 = fill(D), fill(C)
        up = lambda x: (1 + (x[1:] >= x[0] - 1e-12).sum()) / len(x)
        print(f"{kind}: {int(N[q, 0].sum())} events, dates {dict(zip(np.array(dates)[q], zip(N[q, 0].astype(int).tolist(), np.round(D[:, 0], 4).tolist())))}")
        print(f"  score {D0[0]:+.4f}, wrong clocks {D0[1:].mean():+.4f} (sd {D0[1:].std():.4f}), p {up(D0):.4f}; less later window {C0[0]:+.4f}, p {up(C0):.4f}")
        rng, found = np.random.default_rng(1), 0
        for j in rng.choice(np.arange(1, len(W)), 60, replace=False):
            add = np.zeros(3)
            for d, ok, y in cells:
                add[d] += (rng.random((ok[:, j] & ~y[:, j]).sum()) < .1).sum()
            found += (D0[1:] >= np.nanmean((E[:, j] + add)[q] / N[q, j])).mean() <= .05
        print(f"  power for one in ten: {found / 60:.0%}")
        print("\n".join(lines), flush=True)

    for k in sorted(T):
        a, b = runs(T[k])
        z = Z[k][a]
        print(f"{k}: {len(a)} buzzes, start depth median {np.median(z):.0f} m, {np.mean(z < 10):.0%} above 10 m, {np.mean(z < 100):.0%} above 100 m, length median {np.median(T[k][b] - T[k][a]):.1f} s")
    for kind in ("plan", "deep", "clear"):
        score(kind)


if __name__ == "__main__":
    main()
