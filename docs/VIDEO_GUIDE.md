# Recording the demonstration video (max 30 min, all members present)

## Setup
- Record your **laptop screen with your voice**: OBS Studio (all platforms), Windows Game Bar (Win+Alt+R), macOS QuickTime
  (File > New Screen Recording), or Zoom/Teams "record" while sharing screen. Add webcam/voice-over so each member is visible or audible.
- Increase terminal and editor font size (about 18 pt). Close notifications. Use a fresh clone and fresh virtual environment so the install is shown for real.
- Upload to YouTube (Unlisted) or OneDrive/Drive set to "anyone with the link can view"; test the link in a private window. Put it in Appendix B.

## Suggested running order (about 20-25 min)
| Min | Who | Show on screen | Say |
|---|---|---|---|
| 0-2 | Member 1 | Repo on GitHub, README, commit history | Problem, Part 1 design, what Part 2 adds |
| 2-5 | Member 1 | Fresh clone: `python -m venv .venv`, `pip install -r requirements.txt`, `python -m unittest discover -s tests -t .` | Installation, configuration (`equipp/config.py`, seed) |
| 5-9 | Member 2 | Code walk: `synth.py`, `ingest.py`, `model.py`, `recalibrate.py` while running `python demo.py` steps 2-4 | Data, leakage control, intercept-first update, FR-01 to FR-05 |
| 9-13 | Member 3 | `gates.py`, `allocator.py`; demo steps 3 and 5 | Subgroup gate, CI rule (M1), blocked release and fallback, SR-01 |
| 13-17 | Member 4 | `monitor.py`, `pipeline.py`, `api.py`; demo steps 6 and 7 | Monitoring thresholds, drift alerts, audit log, API |
| 17-22 | All (one each) | `./run_all.sh --quick`, then open `results/results.json` and `results/figures/` | How each table/figure in the report is produced; requirement status; the unmet NFR-04 and the gate blind spot |
| 22-25 | All | Report Section 5 | Limitations and prioritised improvements |

Each member should explain the files they wrote, matching the contribution statements and their own GitHub commits.

## Commands
```bash
python demo.py            # guided run, press Enter between steps (use --auto for no pauses)
./run_all.sh --quick      # about 90 s; full run (~5 min) is ./run_all.sh
```
