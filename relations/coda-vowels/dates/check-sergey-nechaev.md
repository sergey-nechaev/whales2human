**Holds.** @sergey-nechaev, 2026-12-29. Claude Code counted 310 of 1,097 rows and compared them with the second table. I looked at lines 88 and 89 of today's file myself.

*@sergey-nechaev signs the paragraph above. Everything below was done and written by Claude Code (Opus 5.6) on their behalf, and they have not reviewed it.*

## Counted in another way

[join-dates.py](join-dates.py) takes the right day from the column `Date` of the second table. This count leaves that column alone and takes the day from the name of the tag. A tag is named after the day of the year on which it was put on: `sw061b` is the second tag of day 61, and in 2015 that is 2 March. The second table, [S19A](../../../SOURCES.md#s19a-retagged-deployment), only says which tag recorded a call (`codaNUM2018`).

```python
import csv, datetime, sys
from collections import Counter
tag = {r["codaNUM2018"].split(".")[0]: r["Tag"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
n = Counter()
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    y, m, d = map(int, r["tagondt"][:10].split("-"))
    t = tag[r["codanum"].split(".")[0]]
    day = datetime.date(y, 1, 1) + datetime.timedelta(int(t[2:5]) - 1)          # sw061b was put on on day 61 of the year
    kind = "right" if (m, d) == (day.month, day.day) else "exchanged" if (d, m) == (day.month, day.day) else "other"
    n["all", kind] += 1; n[t, kind] += 1
for (t, kind), k in sorted(n.items()): print(t, kind, k)
```

`python3 -I day_from_name.py focal-coarticulation-metadata.csv dswp-2014-2016-retagged-maor-2025.csv`

- **787 rows have the day that the name gives, 310 have it with day and month exchanged, none has a third one.** `prevtagondt` equals `tagondt` in all 1,097 rows.
- By tag: `sw061b` 137 of 352. All rows of `sw091a` (48), `sw091b` (49), `sw097a` (14), `sw100a` (11), `sw100b` (25) and `sw133a` (26).

## Lines 88 and 89 are one day

[Line 88](https://github.com/Project-CETI/coda-vowel-phonology/blob/be751b8761c87813754dba10ad7068a9e71367c0/focal-coarticulation-metadata.csv?plain=1#L88-L89) says 3 February 2015, line 89 says 2 March. Both rows belong to the tag `sw061b`, which was put on once, at 11:20:26. By its clock the two calls are 26 minutes apart, 15:12:35 and 15:38:25. Day 61 is 2 March. 3 February would be day 34.

## The file shows it without the second table, too

The calls are numbered in the order of the days of the year. Call 7238 is of 31 March 2015 ([line 342](https://github.com/Project-CETI/coda-vowel-phonology/blob/be751b8761c87813754dba10ad7068a9e71367c0/focal-coarticulation-metadata.csv?plain=1#L342)). Then come 7619 of "4 January" and 7771 of "4 July" ([lines 607 and 608](https://github.com/Project-CETI/coda-vowel-phonology/blob/be751b8761c87813754dba10ad7068a9e71367c0/focal-coarticulation-metadata.csv?plain=1#L607-L608)). With day and month exchanged they are of 1 April and 7 April.

## Where it probably comes from

S19A writes the month as a number in some rows and as a Hebrew word in the others. All 310 exchanged rows have a number there and a day up to 12. The 230 rows with a number and a later day are right, and so are the 557 with a word. That fits a program that reads the month first wherever it can. We have not seen that program.

## The quoted sentence and today's version

- The sentence on `tagondt` stands word for word in [line 92 of their README](https://github.com/Project-CETI/coda-vowel-phonology/blob/be751b8761c87813754dba10ad7068a9e71367c0/README.9t6qu.md?plain=1#L92).
- **The current version still has the fault.** On 28 December 2026, 19:57 UTC, the newest commit of `main` in Project-CETI/coda-vowel-phonology was `be751b8761` of 13 January 2026. The table there has the SHA-256 `2033d4a9eb7a…` of our ledger.
- We did not open the copy at OSF.
