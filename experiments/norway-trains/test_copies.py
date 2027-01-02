"""Synthetic CLI check for the joint Norway control. No source table needed."""
import contextlib
import csv
import io
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copies


def main():
    head = "ind sfromtot label ExposureType ClickN duration Focal".split()
    at = {name: i for i, name in enumerate(head)}
    rows = [[tag, str(t), "RC", exposure, str(n), "4", focal]
            for tag, focal in (("a", "FALSE"), ("b", "TRUE"), ("c", "TRUE"))
            for t, exposure, n in ((0, "BP", 10), (1, "CAS", 10),
                                   (2, "BP", 4), (2, "BP", 4), (3, "BP", 10))]

    def run(folder, args):
        report = io.StringIO()
        with patch.object(copies, "table", return_value=(head, rows, at)), \
             patch.object(sys, "argv", ["copies.py", "fixture", folder, *args]), \
             contextlib.redirect_stdout(report):
            copies.main()
        if args:
            with (Path(folder)/"whales"/"Supplement_data.csv").open(newline="") as stream:
                separate = list(csv.DictReader(stream))
            assert len(separate) == 15
            lot = {r["ind"] for r in separate if r["Focal"] == "FALSE"}
            assert len(lot) == 1
            assert report.getvalue().splitlines()[0] == f"Focal is FALSE in {next(iter(lot))}, 5 of 15 rows"
        with (Path(folder)/"all"/"Supplement_data.csv").open(newline="") as stream:
            result = list(csv.DictReader(stream))
        if args:
            assert {r["ind"] for r in result if r["Focal"] == "FALSE"} == lot
        if "--apart" in args:
            assert all(r["sfromtot"] != "2" for r in result if r["label"] == "weak")
        assert len(result) == 12
        assert len({(r["ind"], r["sfromtot"]) for r in result}) == 12
        for field, mark, n in (("label", "weak", 1), ("ExposureType", "after", 2)):
            assert Counter(r["ind"] for r in result if r[field] == mark) == dict.fromkeys("abc", n)

    with tempfile.TemporaryDirectory() as folder:
        run(folder, [])
        for seed in range(1, 21):
            run(folder, ["--control", str(seed)])
            run(folder, ["--control", str(seed), "--apart"])


if __name__ == "__main__":
    main()
