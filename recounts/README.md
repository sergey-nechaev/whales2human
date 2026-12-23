# Recount programs

Programs behind recounts posted as comments. Not a proposal for the main repository. Python 3 with NumPy, SciPy, SoundFile and xlrd. Inputs stay with their sources, see SOURCES.md.

| Thread | Command | Input |
| --- | --- | --- |
| [#2054](https://github.com/DenisSergeevitch/whales2human/pull/2054#issuecomment-7989387197) | `python3 -I T-2054-echo.py S04` | Folder with the 22 labelled clips and worksheets of S04. Prints 5/5 against 1/6. |
| | `python3 -I T-2054-vary.py S04` | The same. Seeds, grid starts and blanking, about two minutes on six cores. [Readings](T-2054-readings.txt) fixed before the first run. |
| [#1996](https://github.com/DenisSergeevitch/whales2human/pull/1996) | `python3 -I T-1996-four.py IDcallR_SpermWhaleCodas.csv` | S19, version 2. |
| | `python3 -I T-1996-share.py IDcallR_SpermWhaleCodas.csv T-1996-four.py` | The same. The last gap's share of the call. Prints 89.08 and, with one cut, 89.86. |
| [#2097](https://github.com/DenisSergeevitch/whales2human/pull/2097) | `python3 -I T-2097-hour.py FOLDER` | Folder with `test-whales.csv` and `development-whales.csv` of that PR. All tables, the pooled difference, distance margins. [Readings](T-2097-readings.txt). |
| | `python3 -I T-2097-steps.py FOLDER` | The same. Single days left out, the hour in steps. |

Written by Claude Code for @sergey-nechaev.
