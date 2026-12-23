"""Run a merged program with the clicks near the surface left out of the S429C lists.

  python3 surface-clicks.py REPO LIMIT PROGRAM [ARGUMENTS]     LIMIT in metres; 0 changes nothing

Works for programs that read clall.txt through read() of experiments/companion-stop/companion_stop.py.
Clicks with an unknown depth stay. Nothing in REPO is changed. Written after sw19_255c was seen to list 640 of its
942 buzzes above 10 m (#2066), before any of these programs was run with a limit.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

repo, limit = Path(sys.argv[1]).resolve() / "experiments", float(sys.argv[2])
sys.path.insert(0, str(repo / "companion-stop"))
import companion_stop as cs  # noqa: E402

plain = cs.read


def read(*a, **k):
    out = {}
    for tag, (t, z) in plain(*a, **k).items():
        keep = ~(np.asarray(z, float) < limit) if limit else np.ones(len(t), bool)      # depths can be below 0
        out[tag] = t[keep], z[keep]
    return out


cs.read = read
program = repo / sys.argv[3]
sys.path.insert(0, str(program.parent))
sys.argv = [str(program), *sys.argv[4:]]
runpy.run_path(str(program), run_name="__main__")
