"""Recount of #2049 (does the length of a coda explain why a joiner calls next less often?). Exploratory, recordings reused.

  python3 T-2049-duration.py REPO DIR      REPO = checkout of main, DIR = folder with retagged.csv (S19A)

Reading of the table, the pairs and the original start clock: the merged program of #1806 (experiments/after-overlap/score.py).
The clock that starts at the end of a coda is my own, from the text of #2049's plan.

Question added, written before running: could coda length have made the deficit at all? The start clock learns the time from one start to
the next, so the coda's own length is already inside it. Draw the outcomes of the same pairs from the end clock (a world where length is
everything and joining costs nothing) and score them with the start clock. Reading: if the start clock's coefficient in these worlds is on
average nearer zero than -0.1, length was never able to make the -0.55, and the comparison "did it move toward zero" had nothing to find.
Second check: log loss of both clocks on anchors that nobody joined. If the end clock is the worse forecast there, a coefficient that
grows under it may come from the clock and not from the whales.
Needs NumPy.
"""
import importlib.util
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("score", Path(sys.argv[1]) / "experiments/after-overlap/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
BIN, N = .25, 120


def once(codas):
    """One row per coda: the same voice, start, click count and gaps within 2 ms."""
    keep = defaultdict(list)
    for c in sorted(codas, key=lambda c: c.line):
        g = [float(b - a) for a, b in zip(c.clicks, c.clicks[1:])]
        near = keep[c.tag, c.rec, c.voice]
        if not any(abs(q.t - c.t) <= score.MS2 and len(h) == len(g) and all(abs(a - b) <= .002 for a, b in zip(g, h)) for q, h in near):
            near.append((c, g))
    return sorted((c for v in keep.values() for c, _ in v), key=lambda c: c.line)


def steps(study):
    """For each coda: quiet time before it, quiet time after its last click (at most 30 s) and whether a call ended it."""
    out = {}
    for rec in study.recs:
        for own in rec.voices.values():
            for i, c in enumerate(own):
                end = float(c.clicks[-1])
                before = float(c.t) - float(own[i - 1].clicks[-1]) if i else None
                gap = float(own[i + 1].t) - end if i + 1 < len(own) else None
                if gap is None:
                    out[c] = before, min(30., max(0., float(rec.t[-1]) - end)), False
                else:
                    out[c] = before, min(30., max(0., gap)), 0 < gap < 30
    return out


class EndClock:
    def __init__(self, study, info, away):
        self.mid, self.rate = {}, {}
        for cls in (0, 1):
            mine = [c for c in study.codas if c.date not in away and c.focal == 1 - cls and c.clean and not c.disputed]
            self.mid[cls] = np.median([info[c][0] for c in mine if info[c][0] is not None and info[c][0] <= 15])
            e, r = self.table([info[c] for c in mine])
            base = np.divide(e, r, out=np.zeros(N), where=r > 0)
            for g in range(3):
                e, r = self.table([info[c] for c in mine if score.pace(info[c][0], self.mid[cls]) == g])
                self.rate[cls, g] = np.append(-np.log(1 - np.minimum((e + 10 * base) / (r + 10), .99)) / BIN, 0)
        plain = [k for k in study.all if k.cue == 0 and k.date not in away]
        self.new = sum(k.newcomer for k in plain) / sum(k.wait for k in plain)

    @staticmethod
    def table(rows):
        e, lost = np.zeros(N), np.zeros(N + 1)
        gone = np.zeros(N + 1)
        for _, span, hit in rows:
            b = min(int(span / BIN), N)
            gone[b] += 1
            if hit:
                e[b] += 1
            else:
                lost[b] += 1
        return e, len(rows) - np.append(0, np.cumsum(gone)[:-1])[:N] - lost[:N] / 2

    def other_first(self, k):
        """Chance that a companion starts first within 15 s, on a grid of 0.01 s."""
        now, step = float(k.t) + 1, .01
        x = np.arange(step / 2, 15, step)
        r = [np.zeros(len(x)), np.full(len(x), self.new)]
        for own in k.home.voices.values():
            past = [i for i, c in enumerate(own) if c.t <= k.t + 1]
            if not past or own[past[-1]].focal is None:
                continue
            i, c = past[-1], own[past[-1]]
            age = now - float(c.clicks[-1])
            if age > 30:
                continue
            before = float(c.t) - float(own[i - 1].clicks[-1]) if i else None
            curve = self.rate[1 - c.focal, score.pace(before, self.mid[1 - c.focal])]
            a = age + x
            r[1 - c.focal] = r[1 - c.focal] + np.where(a >= 0, curve[np.clip((a / BIN).astype(int), 0, N)], 0)
        total = r[0] + r[1]
        lost = np.exp(-np.append(0, np.cumsum(total * step))[:-1]) * -np.expm1(-total * step)
        won = [(lost * np.divide(q, total, out=np.zeros(len(x)), where=total > 0)).sum() for q in r]
        return won[1] / sum(won)


def slope(cases, y, offset):
    return score.fit([(1, a, k.cue, o) for k, a, o in zip(cases, y, offset)])[1]


def jack(cases, y, offsets, dates):
    """Interval from leaving out one date; offsets[d] = clocks learnt without d too."""
    v = [slope([k for k in cases if k.date != d], [a for k, a in zip(cases, y) if k.date != d],
               [o for k, o in zip(cases, offsets[d]) if k.date != d]) for d in dates]
    half = score.T975[len(v) - 1] * math.sqrt((len(v) - 1) / len(v) * sum((a - np.mean(v)) ** 2 for a in v))
    full = slope(cases, y, offsets[None])
    return full, full - half, full + half


def loss(y, p):
    p = np.clip(p, .01, .99)
    return -np.mean(np.where(np.array(y) == 1, np.log(p), np.log(1 - p)))


codas, _ = score.read_s19a(Path(sys.argv[2]))
score.mark_disputed(codas)
study = score.Study(once([c for c in codas if c.tag in score.FIRST]))
info, cache = steps(study), {}


def clock(*away):
    key = frozenset(away)
    if key not in cache:
        cache[key] = EndClock(study, info, key)
    return cache[key]


def usable(k):
    if k.next is None or k.next.focal is None:
        return False
    own = [c for c in k.home.voices[k.next.voice] if c.t <= k.t + 1]
    return not own or own[-1].clicks[-1] <= k.next.t


pairs = [k for k in study.pairs_all if usable(k)]
dates, y = sorted({k.date for k in pairs}), [k.y for k in pairs]
start = {d: [study.offset(k, d if d != k.date else None) for k in pairs] for d in [None] + dates}
end = {d: [score.logit(clock(*{k.date, d} - {None}).other_first(k)) for k in pairs] for d in [None] + dates}
print(f"{len(study.pairs_all)} pairs, {len(pairs)} used, {len(dates)} dates")
for name, o in (("start clock", start), ("end clock", end)):
    print(f"{name}: order {'%+.3f (%+.3f to %+.3f)' % jack(pairs, y, o, dates)}, log loss {loss(y, [score.expit(a) for a in o[None]]):.4f}")
    for cue, who in ((.5, "companion joined"), (-.5, "wearer joined")):
        m = [i for i, k in enumerate(pairs) if k.cue == cue]
        print(f"    {who}: companion next {sum(y[i] for i in m)} of {len(m)}, expected {sum(score.expit(o[None][i]) for i in m):.1f}")

plain = [k for k in study.all if k.cue == 0 and usable(k)]
a, b = [score.expit(score.logit(k.p)) for k in plain], [clock(k.date).other_first(k) for k in plain]
by = defaultdict(list)
for k, p, q in zip(plain, a, b):
    by[k.date].append(loss([k.y], [q]) - loss([k.y], [p]))
print(f"nobody joined, {len(plain)} anchors: companion next {sum(k.y for k in plain)}, start clock expects {sum(a):.1f}, end clock {sum(b):.1f}; "
      f"log loss {loss([k.y for k in plain], a):.4f} and {loss([k.y for k in plain], b):.4f}, end clock worse on {sum(np.mean(v) > 0 for v in by.values())} of {len(by)} dates")
length = {k: [float(c.clicks[-1] - c.t) for c in k.pair] for k in pairs}
print(f"median length: opener {np.median([v[0] for v in length.values()]):.2f} s, joiner {np.median([v[1] for v in length.values()]):.2f} s")

rng = np.random.default_rng(2049)
for name, truth, extra in (("length is everything", end, 0.), ("start clock is everything", start, 0.), ("end clock and a real cost of -0.55", end, -.55)):
    p = np.array([score.expit(o + extra * k.cue) for o, k in zip(truth[None], pairs)])
    got = []
    for _ in range(300):
        w = (rng.random(len(p)) < p).astype(int).tolist()
        s, e = slope(pairs, w, start[None]), jack(pairs, w, end, dates)
        got.append((s, e[0], e[1] <= 0 <= e[2] and abs(e[0]) < abs(s), e[2] < 0, s <= -.548))
    g = np.array(got, float)
    print(f"world where {name}: start clock {g[:, 0].mean():+.3f}, end clock {g[:, 1].mean():+.3f}; verdict 'length explains it' {g[:, 2].mean():.0%}, "
          f"'length is not enough' {g[:, 3].mean():.0%}; start clock at -0.548 or below {g[:, 4].mean():.1%}")
