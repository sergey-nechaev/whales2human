"""Writes copies of the Norwegian train table S299R in which a mark is read as its authors read it. Everything else stays the same, byte for byte.

  python3 -I experiments/norway-trains/copies.py Supplement_data.csv OUT [KIND ...] [--control SEED [--apart]]

OUT/KIND/Supplement_data.csv for each KIND, all of them if none is named:
  whales  Focal is TRUE in every row. The mark names the whale that the ship approached, not the whale that clicks. It is FALSE in every row
          of sw17_182a and sw17_186a and nowhere else, so a study that asks for TRUE loses two whales
  trains  a regular train with 5 clicks or fewer, or with more than 5 a second, has the label "weak" in place of "RC". The authors leave these out
  gone    the same trains are left out altogether, so the next row of a program is the next train that counts
  before  a row called BP after the first sonar of its tag has the type "after" in place of "BP"
  single  a row with the tag, the start and the label of an earlier row is left out
  all     whales, trains, before and single together
--control SEED: as much by lot instead. whales: two of the other 13 tags have FALSE, sw17_182a and sw17_186a TRUE. trains: as many regular trains
of each tag are weak, or gone. before: as many BP rows of each tag are "after". For single there is none, and all leaves out the same rows for it.
For all, count and draw only among rows retained by single.
The lot draws from all regular trains and all BP rows of a tag, so some rows of the copy are in each control too. With --apart it draws the trains
only from those that the authors count, and no row of the copy's trains is in a control.
Prints how many rows each copy changes, and its SHA-256. With --control also the two tags that have FALSE, how many rows they hold, and how many
of the changed rows are the copy's own."""
import argparse, collections, hashlib, random, sys
from pathlib import Path

SHA = "6727f0d724cfdc52c54b620380b85d944ce3f41bfdc4be2b305550523005587d"
KINDS = ("whales", "trains", "gone", "before", "single", "all")
SONAR = ("CAS", "HPS", "MPS")


def fields(line):
    """The fields of one line as they are written, with their quotation marks."""
    out, start, quoted = [], 0, False
    for i, c in enumerate(line):
        if c == '"':
            quoted = not quoted
        elif c == "," and not quoted:
            out.append(line[start:i]); start = i + 1
    return out + [line[start:]]


def table(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        sys.exit(f"{path} is not the pinned table, SHA-256 {SHA}")
    lines = raw.decode("utf-8").split("\r\n")                    # the file has the line ends of Windows
    assert lines[-1] == "" and not any("\n" in l for l in lines)
    head, *rows = [fields(l) for l in lines[:-1]]
    at = {name.strip('"'): i for i, name in enumerate(head)}
    assert all(",".join(r) == l and len(r) == len(head) for r, l in zip(rows, lines[1:]))
    return head, rows, at


def chosen(rows, at, seed=None, apart=False, *, combined=False):
    """For each kind the numbers of the rows that it concerns. With a seed as many by lot, apart: no weak train among them."""
    get = lambda r, c: r[at[c]].strip('"')
    tag, start = [get(r, "ind") for r in rows], [float(get(r, "sfromtot")) for r in rows]
    label, kind = [get(r, "label") for r in rows], [get(r, "ExposureType") for r in rows]
    first = {}
    for t, s, k in zip(tag, start, kind):
        if k in SONAR:
            first[t] = min(s, first.get(t, s))
    clicks, length = [float(get(r, "ClickN")) for r in rows], [float(get(r, "duration")) for r in rows]
    weak = [i for i in range(len(rows)) if label[i] == "RC" and (clicks[i] <= 5 or clicks[i] > 5 * length[i])]
    after = [i for i in range(len(rows)) if kind[i] == "BP" and start[i] > first.get(tag[i], float("inf"))]
    seen, twice = set(), []
    for i, key in enumerate(zip(tag, start, label)):
        twice += [i] if key in seen else []
        seen.add(key)
    other = {t for t, r in zip(tag, rows) if get(r, "Focal") == "FALSE"}
    false = []
    if seed is not None:
        draw = random.Random(seed)
        false = draw.sample(sorted(set(tag) - other), len(other))
        keep = sorted(set(range(len(rows))) - set(twice)) if combined else range(len(rows))

        def matched(indices, values, wanted, disjoint=False):
            selected = set(indices)
            counts = collections.Counter(tag[i] for i in keep if i in selected)
            return [i for t in sorted(set(tag)) for i in draw.sample(
                [j for j in keep if tag[j] == t and values[j] == wanted
                 and not (disjoint and j in selected)], counts[t])]

        weak = matched(weak, label, "RC", apart)
        after = matched(after, kind, "BP")
    focal = [i for i in range(len(rows)) if (get(rows[i], "Focal") == "TRUE") != (tag[i] not in false)]
    return {"whales": set(focal), "trains": set(weak), "gone": set(weak), "before": set(after), "single": set(twice)}


def copy(head, rows, at, which, kind):
    out, do = [head], (lambda k: kind in (k, "all"))
    for i, r in enumerate(rows):
        if do("single") and i in which["single"] or kind == "gone" and i in which["gone"]:
            continue
        r = list(r)
        if do("whales") and i in which["whales"]:
            r[at["Focal"]] = {"TRUE": "FALSE", "FALSE": "TRUE"}[r[at["Focal"]]]
        if do("trains") and i in which["trains"]:
            r[at["label"]] = '"weak"'
        if do("before") and i in which["before"]:
            r[at["ExposureType"]] = '"after"'
        out.append(r)
    return "".join(",".join(r) + "\r\n" for r in out).encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table"); p.add_argument("out", type=Path); p.add_argument("kinds", nargs="*"); p.add_argument("--control", type=int, metavar="SEED"); p.add_argument("--apart", action="store_true")
    a = p.parse_args()
    kinds = a.kinds or [k for k in KINDS if a.control is None or k != "single"]
    if set(kinds) - set(KINDS) or (a.control is not None and "single" in kinds):
        p.error(f"KIND is one of {', '.join(KINDS)}, and single has no control")
    if a.apart and a.control is None:
        p.error("--apart belongs to --control")
    head, rows, at = table(a.table)
    which, own = chosen(rows, at, a.control, a.apart), chosen(rows, at)
    if a.control is not None:
        tags = [r[at["ind"]].strip('"') for r in rows]
        lot = {tags[i] for i in which["whales"] if rows[i][at["Focal"]].strip('"') == "TRUE"}
        print(f"Focal is FALSE in {' and '.join(sorted(lot))}, {sum(t in lot for t in tags)} of {len(rows)} rows")
    separate = which
    for kind in kinds:
        which = (chosen(rows, at, a.control, a.apart, combined=True)
                 if kind == "all" and a.control is not None else separate)
        data = copy(head, rows, at, which, kind)
        to = a.out / kind / "Supplement_data.csv"
        to.parent.mkdir(parents=True, exist_ok=True)
        to.unlink(missing_ok=True)                              # never write through a link
        to.write_bytes(data)
        n = len(set().union(*which.values())) if kind == "all" else len(which[kind])
        same = "" if a.control is None or kind == "all" else f"  {len(which[kind] & own[kind])} of them in the copy too"
        print(f"{kind:7} {n:5} rows  {hashlib.sha256(data).hexdigest()}{same}")


if __name__ == "__main__":
    main()
