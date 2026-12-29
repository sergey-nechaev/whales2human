#!/usr/bin/env python3
"""recovery.py TABLES STUDY: how much of the change after the call is an ordinary recovery from the pace and the trend before it?

Exploratory, written in review of #4666 after its results were known (@sergey-nechaev with Claude Code).
TABLES and STUDY are the folders of rebuild.py. About a minute and 0.3 GB of memory.

Every placement of a bout start, actual or moved, gives three values, each the mean over its directions with all three windows:
X, the change from A to B, Y, the change from B to C, and the log gap in B. Each is taken relative to the mean of the moved
placements of its encounter. What Y usually is after such a B and X is read from moved placements alone, in two ways:
a plane in B and X fitted to all of them, and the mean Y of the 100 nearest ones of the same encounter (B and X in units of
their spread). Y less that usual value then goes through the test of estimate.py. All 53 starts stay in.
The last lines split the 53 by grid.csv: the starts that have three controls for every direction, and the others.
"""
import csv
import datetime
import importlib.util
import sys
from pathlib import Path

if "--help" in sys.argv or len(sys.argv) != 3:
    sys.exit(__doc__)
import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rebuild, estimate = load("rebuild"), load("estimate")


def placements(tables, study):
    """one row for each start and placement with a paired direction: encounter, line of the start, placement, X, Y, log gap in B"""
    groups, keys, signals, _ = rebuild.read(tables, study)
    rng, before, out, names = np.random.default_rng(rebuild.FIRST), None, [], []
    for station, name in keys:
        day = datetime.datetime.strptime(name[:8], "%Y%m%d").toordinal()
        if before is None or day - before > 2:
            names.append(name[:8])
        before = day
        rows, (t, v) = groups[station, name], signals[station, name]
        length, firsts = float(rows[0][1]["seconds"]), [float(r["first"]) for _, r in rows]
        offsets = np.r_[0.0, rng.uniform(0, length, rebuild.MOVES)]
        for line, row in rows:
            first, long = float(row["first"]), float(row["last"]) - float(row["first"])
            if row["out"] or abs(float(row["height"])) >= 70 or any(first - 30 <= o < first for o in firsts):
                continue
            at = (first + offsets) % length
            for k in np.flatnonzero((at >= 15) & (at + long + 16 <= length)):
                a, some = at[k], []
                i, j = t.searchsorted([a - 15, a])
                for axis, m, _, _ in rebuild.directions(t[i:j], v[i:j], a, float(row["bearing"]), float(row["height"])):
                    old, x = rebuild.change(t, v, axis, a - 31, m, 1)
                    new, y = rebuild.change(t, v, axis, a + long + 1, m, -1)
                    if old == new == "ok":
                        some.append((x, y, np.log(m)))
                if some:
                    out.append((len(names) - 1, line, k, *np.mean(some, 0)))
    return np.array(out), names


def judge(words, y, enc, move, names):
    cells = np.zeros((rebuild.MOVES + 1, len(names), 2))
    np.add.at(cells, (move, enc), np.stack([y, np.ones(len(y))], 1))
    r = estimate.assess(cells, names)
    print(f"{words}: {r['x']:+.6f} [{r['lo']:+.6f}, {r['hi']:+.6f}], shift rank {round(r['p'] * len(cells))}/{len(cells)}, "
          f"without one encounter {min(r['left'].values()):+.4f} to {max(r['left'].values()):+.4f}, {r['n']} starts, {r['e']} encounters")


def main():
    data, names = placements(Path(sys.argv[1]), Path(sys.argv[2]))
    enc, move, moved = data[:, 0].astype(int), data[:, 2].astype(int), data[:, 2] > 0
    usual = np.stack([np.bincount(enc[moved], data[moved, c], len(names)) for c in (3, 4, 5)], 1)
    usual /= np.maximum(np.bincount(enc[moved], minlength=len(names)), 1)[:, None]
    X, Y, B = (data[:, 3:] - usual[enc]).T
    judge("A to C", data[:, 3] + data[:, 4], enc, move, names)
    judge("B to C", data[:, 4], enc, move, names)

    history = np.stack([B, X], 1)
    slope = np.linalg.lstsq(history[moved], Y[moved], rcond=None)[0]
    rest = Y - history @ slope
    share = 1 - rest[moved].var() / Y[moved].var()
    print(f"\nplane: {slope[0]:+.3f} for the gap in B, {slope[1]:+.3f} for X, {share:.1%} of the spread of Y at {moved.sum():,} moved placements")
    print(f"the 53 histories are worth {np.mean(history[~moved] @ slope):+.4f}")
    judge("B to C less the plane", rest, enc, move, names)

    scaled, near = history / history[moved].std(0), np.zeros(len(Y))
    for e in np.unique(enc[~moved]):
        pool = np.flatnonzero(moved & (enc == e))
        for i in np.flatnonzero(enc == e):
            d = ((scaled[pool] - scaled[i]) ** 2).sum(1)
            d[pool == i] = np.inf                                # never compared with itself
            near[i] = Y[pool[np.argpartition(d, min(100, len(pool) - 2))[:100]]].mean()
    some = np.isin(enc, enc[~moved])
    print(f"\n100 nearest histories of the same encounter: the 53 are worth {near[~moved].mean():+.4f}")
    judge("B to C less the nearest", (Y - near)[some], enc[some], move[some], names)

    controls = {}
    with open(HERE / "grid.csv", newline="") as f:
        for r in csv.DictReader(f):
            controls[int(r["line"])] = min(int(r["closest"]), controls.get(int(r["line"]), 3))
    full = np.array([controls[int(line)] == 3 for line in data[~moved, 1]])
    print("\nB to C, and how much of it the two readings of the history explain")
    for words, on in (("three controls for every direction", full), ("the other starts", ~full)):
        y, by_plane, by_near = (v[~moved][on].mean() for v in (Y, history @ slope, near))
        print(f"{on.sum()} starts, {words}: {y:+.4f}, the plane {by_plane:+.4f}, the 100 nearest {by_near:+.4f}")


if __name__ == "__main__":
    main()
