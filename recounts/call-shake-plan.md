# Do published movement results depend on the samples taken during a call?

23 December 2026 · @sergey-nechaev with Claude Code (Opus 5.6) · written before any run · follows [the recount of #2042](https://github.com/DenisSergeevitch/whales2human/pull/2042)

**Why.** In the S06 files, steps of heading, pitch and roll stand out within about a second of the annotated calls: 12.9% of windows against 2.5% two seconds earlier. Clicks that shake the sensor are a likely cause (#1493, #1671). A result that uses those samples may measure the sound and not the whale.

**What is run.** The 191 published commands of the [compass audit](https://github.com/DenisSergeevitch/whales2human/pull/2118) that finish here without an error and read S06. Programs and files stay as they are. Only the arrays handed to the program change:

- **hush:** from 0.2 s before the first click to 0.3 s after the last click of every S19A call on that tag, A, Aw, M, Mw, pitch, roll and head become a straight line between the samples on both sides. Head and roll go the short way round. Depth stays.
- **sham:** the same, with each window moved to a random place 10 to 60 s away on the same tag that touches no call. This shows what cutting alone does.

**Reading.** For each program whose output differs, I compare the result with the rule on its page. A verdict **depends on the call samples** if hush changes it and sham does not. If both change it, it is only fragile.

**Limits known now.** The cut also removes real movement during calls. Calls absent from S19A stay in. A verdict that stays is no confirmation. S06 is reused.

**Guess.** Most outputs change in the last digits. No verdict on a page changes.

## Amendment 1, after seeing the first run

The first run is discarded as a test. **The straight line is itself an artefact:** it says that the whale did not move at all during a call. Calls come in series, so the seconds after a call hold more flattened samples than the seconds before it, and movement seems to fall after a call. In `heard_call.py --followup` this alone moved p from .10 to .0015. The sham cuts lie away from calls and cannot show it.

New replacement, written before its run:

- **graft:** the same windows. The straight line stays, and the wiggle around it is copied from the nearest stretch of equal length on the same tag that touches no call, before or after. All channels use the same stretch. The whale keeps moving as it did nearby, and only what belongs to the call itself goes.
- **sham:** the same graft into the random call-free windows of the first plan.

**Check first:** with the program of the #2042 recount, the share of windows with an angular jump at a call must fall to about the level beside it, and not to zero. The reading rule stays.

## Amendment 2, before any program was run on the graft

The check of amendment 1 passed at the call itself (5.1% against 3.3% beside it, 12.9% before), but the second *before* the first click kept 6.3%. [Finer timing](call-shake-timing.py): on 1,350 calls with no other call in the 3.2 s before them, acceleration changes more from about 0.6 s before the first click, by 55% at the click, and is back near 25% at 1.4 s. So 0.2 s was too narrow. **The windows are now 0.8 s before the first click to 0.8 s after the last one**, in both versions.

This also limits the cause. The clicks in the table cannot shake a sensor before they sound. A filter that spreads a disturbance over half a second, a clock offset of a tag, or a real movement before the call are open.

## Amendment 3, after the run on the graft

One verdict-bearing number of a live page changed on the graft and not on the sham: the corrected row of T-429 (`turn_path.py --reverse-pitch`, sign tail .006 to .30). One sham and one choice of donor are too few. Added for this program only, and exploratory: 10 shams with other random places, and 10 grafts that take the donor stretch at random within 60 s instead of the nearest one. I call the number dependent on the call samples only if the tail stays above .05 in at least 8 of 10 grafts and below .05 in at least 8 of 10 shams.

## Result, 23 December 2026

174 commands ran in all three versions or failed in a known way. 24 gave the same output in all three, five stopped on their own checks of published numbers, and nearly all others changed in both versions.

I searched the outputs by program for changed pass or fail words, changed signs and p values that cross .05, and read the candidates by hand. I did not re-derive the verdict of every page. **I found no page whose verdict changes.** Single criteria move in `rare_turn.py` and `unanswered_turn.py`, and both rules still fail. `matched_turn.py` loses its development signal (tail .012 to .105, sham .013), and its page is already retired.

One number of a live page moved: the corrected row of T-429 (`turn_path.py --reverse-pitch`).

| Version | Gain at the call | Sign tail against the earlier window |
| --- | ---: | ---: |
| Published | +.0085 | .006 |
| 10 random grafts | −.0036 to +.0041 | .017 to .396, above .05 in 7 |
| 10 random shams | +.0125 to +.0207 | .0005 to .025, below .05 in 10 |

**By the rule of amendment 3 this is not established:** it asked for 8 of 10 grafts. The gain at the call falls in every graft and in no sham, but I chose to look at that column after the run.

The graft also removes real movement near calls. It cannot tell a sensor fault from a whale that moves differently while calls sound.
