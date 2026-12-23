"""#1576, amendment 4: is a false surfacing noticed when the samples beside it are missing?

  python3 T-1576-gap-around-fault.py REPOSITORY DIALOGUES RETAG S06_FOLDER

Uses the merged experiments/w02_later.py for the rule and my own reading of the amendment 4 depth-jump test.
Set: the later dates with sw103a. In the slower-opening trips that were scored "away", 6 s at 0 m is planted
halfway through the 1,205 s window, once bare and once with BLANK seconds of missing samples on each side.
Needs NumPy and SciPy. Exploratory, written after the outcomes were known.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "experiments"))
import w02_later as w

dialogues, retag, s06 = sys.argv[2:5]
dates = w.tag_dates(retag)
TAGS = w.LATER_TAGS + ["sw103a"]
calls = w.load_calls(dialogues, set(w.LATER_TAGS))
out = w.duplicates(calls, w.LATER_TAGS, dates) | w.conflicts(calls)
c103 = w.load_s19a_calls(retag, "sw103a")
out103 = w.conflicts(c103)
deps = {t: w.load_depth(s06, t, False) for t in TAGS}


def trips(deps):
    a, _ = w.events(calls, deps, w.LATER_TAGS, dates, out)
    b, _ = w.events(c103, deps, ["sw103a"], dates, out103)
    return a + b


def start(e):
    c = next(c for c in (c103 if e["tag"] == "sw103a" else calls)[e["tag"]] if c["row"] == e["dialogue_row"])
    return math.floor(deps[e["tag"]]["fs"] * (c["t"] + sum(c["ici"][:4])))


def flags(e, deps):
    r = deps[e["tag"]]
    fs = r["fs"]
    seg, lag = r["depth"][start(e):start(e) + round(1205 * fs)], max(1, round(fs))
    with np.errstate(invalid="ignore"):
        return bool(np.any(abs(seg[lag:] - seg[:-lag]) > 10 * lag / fs)), not np.isfinite(seg).all()


def show(name, deps):
    ev = trips(deps)
    f = [flags(e, deps) for e in ev]
    nogap = [e for e, (_, g) in zip(ev, f) if not g]
    nojump = [e for e, (j, _) in zip(ev, f) if not j]
    s = lambda v: "fast {}/{} slower {}/{}".format(*w.summary(v)[:4]) + f" p {w.summary(v)[5]:.4f} {w.verdict(v)}"
    print(f"{name}: {len(ev)} trips, {s(ev)}; jump {sum(j for j, _ in f)}, gap {sum(g for _, g in f)}\n"
          f"    without jump trips: {s(nojump)}\n    without gap trips:  {s(nogap)}")


base = trips(deps)
show("as published", deps)
for blank in (0, 0.5, 1, 2):
    d = copy.deepcopy(deps)
    for e in base:
        if e["away"] and not e["fast"]:
            fs, x = d[e["tag"]]["fs"], d[e["tag"]]["depth"]
            i, n, k = start(e) + round(600 * fs), round(6 * fs), math.ceil(blank * fs)
            x[i - k:i + n + k] = np.nan
            x[i:i + n] = 0
    show(f"planted, {blank} s missing on each side", d)
