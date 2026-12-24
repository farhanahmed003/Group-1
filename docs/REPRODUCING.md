# Mapping report results to artefact outputs

| Report item | Produced by | File |
|---|---|---|
| Table 1 requirement status | `run_experiments.py` end | `results/results.json` -> `requirement_status` |
| Component tests (FR-01/02/04/05/06, SR-01) | E1 | `results.json` -> `E1_component` |
| Calibration B2 vs EquiPP, replicates | E2 | `results.json`, `replicates_calibration.csv`, `calibration_deciles.csv` |
| Subgroup performance, gate power | E3 | `subgroup_test.csv`, `gate_power.csv` |
| Capacity flagging, simulated equity effect | E4 | `results.json` -> `E4_flagging`, `capacity_sweep.csv` |
| Robustness (missingness, coding drift, invalid records) | E5 | `robustness_missing.csv`, `results.json` |
| Monitoring detection/false alarms | E6, `analyse_monitoring.py` | `monitoring_runs.csv`, `monitoring_persistence_rule.json` |
| Scalability | E7 | `scalability.csv` |
| Fault injection, NFR checks | E8 | `results.json` -> `E8_faults_and_nfr` |
| Fairness by group | E9 | `fairness_by_group.csv` |
| Figures 1-6 | `make_figures.py` | `results/figures/` |

Environment used: Python 3.12.3, packages as in `requirements.txt`, Linux, 1 vCPU. Full run ~270 s.
