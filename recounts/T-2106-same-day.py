"""Recount of #2106 (do two known whales of a unit lean to the same calls on the same day?), own code from the plan's text.

  python3 T-2106-same-day.py DominicaCodas.csv

Variants, exploratory, #2106's result known, no score of a variant seen:
  bouts    calls of one whale in a row in the table with the same type count once, because the page says bouts inflate the change of days
  shares   plain shares of the types instead of square roots
Reading: "not shown" stands in a variant if p > .05 in either shuffle.
Planted: on each day of a unit one type, drawn from the unit's calls, replaces each call of every whale there with chance Q. It asks
the power in plain words: what part of a day's calls would have to be a common type to be seen (p <= .05 in both shuffles)?
Days are first dealt within each whale, so the planted worlds hold no shared part of their own. Needs NumPy.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

rng = np.random.default_rng(2106)
calls, last = defaultdict(list), {}
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    if r["IDN"].strip() in ("", "0", "9999") or not r["IDN"].strip().isdigit() or "NOISE" in r["CodaType"]:
        continue
    d, m, y = (int(v) for v in r["Date"].replace("-", "/").split("/"))
    calls[r["Unit"], r["IDN"].strip(), (y, m, d)].append(r["CodaType"])


class Table:
    def __init__(self, calls, root=True):
        keep = {k: v for k, v in calls.items() if len(v) >= 3}
        n = defaultdict(int)
        for k in keep:
            n[k[:2]] += 1
        self.keys = sorted(k for k in keep if n[k[:2]] >= 2)
        self.calls = [keep[k] for k in self.keys]
        self.types = sorted({t for v in self.calls for t in v})
        w = sorted({k[:2] for k in self.keys})
        self.who = np.array([w.index(k[:2]) for k in self.keys])
        self.year = np.array([k[2][0] for k in self.keys])
        self.root = root
        self.pairs = np.array([(i, j) for i, a in enumerate(self.keys) for j, b in enumerate(self.keys)
                               if i < j and a[0] == b[0] and a[2] == b[2] and a[1] != b[1]]).T

    def lean(self, lists):
        x = np.array([[v.count(t) for t in self.types] for v in lists], float)
        x /= x.sum(1, keepdims=True)
        if self.root:
            x = np.sqrt(x)
        for w in np.unique(self.who):
            x[self.who == w] -= x[self.who == w].mean(0)
        return x

    def deal(self, n, key):
        out = np.tile(np.arange(len(key)), (n, 1))
        for k in np.unique(key):
            at = np.flatnonzero(key == k)
            out[:, at] = at[np.argsort(rng.random((n, len(at))), 1)]
        return out

    def score(self, lists, n=10000):
        g = self.lean(lists)
        g = g @ g.T
        i, j = self.pairs
        size = np.sqrt(np.diag(g))
        p = []
        for key in (self.who, self.who * 10000 + self.year):
            o = self.deal(n, key)
            p.append((1 + (g[o[:, i], o[:, j]].sum(1) >= g[i, j].sum() - 1e-12).sum()) / (n + 1))
        return g[i, j].sum() / (size[i] * size[j]).sum(), *p


def show(name, t):
    s, p, q = t.score(t.calls)
    print(f"{name:8s} {sum(map(len, t.calls)):5d} calls, {len(set(t.who))} whales, {len(t.keys)} whale-days, {t.pairs.shape[1]} pairs on "
          f"{len({t.keys[i][::2] for i in t.pairs[0]})} days: shared part {s:+.3f}, p {p:.3f}, within years {q:.3f}", flush=True)


plan = Table(calls)
show("plan", plan)
bouts = {k: [t for n, t in enumerate(v) if n == 0 or v[n - 1] != t] for k, v in calls.items()}
show("bouts", Table(bouts))
show("shares", Table(calls, root=False))
pool = defaultdict(list)
for k, v in zip(plan.keys, plan.calls):
    pool[k[0]] += v
for q in (0, .1, .2, .3, .4, .5):
    got, both, worlds = [], 0, 200
    for _ in range(worlds):
        order, common = plan.deal(1, plan.who)[0], {}
        lists = []
        for n, k in enumerate(plan.keys):
            t = common.setdefault(k[::2], pool[k[0]][rng.integers(len(pool[k[0]]))])
            lists.append([t if rng.random() < q else c for c in plan.calls[order[n]]])
        s, a, b = plan.score(lists, 499)
        got.append(s)
        both += max(a, b) <= .05
    print(f"common type in {q:.0%} of the calls: shared part {np.median(got):+.3f}, found in {both / worlds:.0%}, above the real one in {np.mean(np.array(got) > plan.score(plan.calls, 9)[0]):.0%}", flush=True)
