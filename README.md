# EquiPP: equity-aware postpartum risk stratification service (CMPL044 Part 2 artefact)

**Status:** research prototype for coursework. Decision support only. **All data are synthetic**; results verify
software behaviour and say nothing about clinical validity.

- **Repository:** `<INSERT GITHUB URL>`  **Final commit / tag:** `<INSERT COMMIT ID OR TAG>` (the submitted ZIP matches this commit)
- **Group:** MEMMBER1 (RASHAD)` MEMBER2 (JEGAN SIVAJI)

## What it does
EquiPP implements the Part 1 design: ingest discharge records (FR-01) -> versioned logistic risk model (FR-02) ->
intercept-first local recalibration with cross-validated acceptance (FR-03) -> subgroup calibration/discrimination gate before
release (MR-02) -> safety-net rules (SR-01) + capacity-based flagging (FR-04) -> per-patient drivers and risk interval (FR-05)
-> navigator API/dashboard (NFR-03) -> audit log of decisions (FR-06) -> monthly monitoring with thresholds (NFR-04),
rules-only fallback (NFR-02) and versioned, seeded runs (NFR-05). Part 1 requirement IDs are used throughout.

```
equipp/        package: config, synth (data generator), ingest, model, recalibrate, gates, allocator,
               audit, monitor, pipeline (service), api (Flask), metrics
experiments/   run_experiments.py (all experiments), analyse_monitoring.py, make_figures.py, make_sample_data.py
tests/         24 unit/integration/system tests (unittest; also run under pytest)
data/          sample_cohort.csv (2,000 synthetic deliveries); full cohorts are generated deterministically
results/       results.json, CSV tables, figures/ (committed so markers can compare)
```

## Install (Python 3.12; any 3.10+ should work)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python -m unittest discover -s tests -t . -v           # 24 tests, ~3 s
./run_all.sh                                           # tests + all experiments + figures (~5 min, 1 vCPU)
./run_all.sh --quick                                   # reduced replicates, ~1.5 min
```
Minimal use of the service:
```python
import numpy as np
from equipp import synth
from equipp.pipeline import EquiPPService
df = synth.generate(80_000, seed=1)
svc = EquiPPService("results/demo")
out = svc.release(df.iloc[:20_000], df.iloc[20_000:40_000], seed=1)   # recalibrate + subgroup gate
print(out["decision"], out["serving"])
res, quarantine, stats = svc.run_batch(df.iloc[40_000:])              # flags, drivers, intervals, audit log
```
Guided demo for the screen-recorded video: `python demo.py` (see `docs/VIDEO_GUIDE.md`).

Navigator API: `from equipp.api import create_app; create_app(svc).run()` -> `GET /health`, `POST /score`, `GET /dashboard`.

## Configuration, seeds and reproducibility
All thresholds, coefficients and data-generating assumptions are in `equipp/config.py` (master seed `SEED=20261219`).
Experiments derive child seeds from it, so re-running gives identical numbers on the same library versions
(NFR-05, verified by a test and by `E8` in `results.json`). Data partitions (25% recalibration / 25% gate / 50% test) are by patient and
asserted disjoint. Re-running `run_all.sh` regenerates `results/`; see `docs/REPRODUCING.md` for the mapping from report tables to files.

## Known limits
Synthetic stand-in for the access-controlled data in Part 1; coefficients of the "published" reference model are illustrative;
the intervention effect (20% relative risk reduction) is an assumption; timings were measured on a 1-vCPU sandbox, not the 4-core
production target. See the report, Sections 4-5.

## Git hygiene for the group
Commit with your university e-mail from your own GitHub account; do not commit credentials or virtual environments. After the final
commit, record its ID above, build the ZIP from that commit (`git archive -o Group_N.zip HEAD`) and submit it via Moodle.
...
# What it does
EquiPP implements the Part 1 design: ingest discharge records (FR-01) -> versioned logistic risk model (FR-02) ->
intercept-first local recalibration with cross-validated acceptance (FR-03) -> subgroup calibration/discrimination gate before
release (MR-02) -> safety-net rules (SR-01) + capacity-based flagging (FR-04) -> per-patient drivers and risk interval (FR-05)
-> navigator API/dashboard (NFR-03) -> audit log of decisions (FR-06) -> monthly monitoring with thresholds (NFR-04),
rules-only fallback (NFR-02) and versioned, seeded runs (NFR-05). Part 1 requirement IDs are used throughout.
