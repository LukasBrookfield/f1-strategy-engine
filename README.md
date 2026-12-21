# F1 tyre degradation modelling with strategy recommendation
This project is an end-to-end ML project that uses the FastF1 SDK in Python to extract historical F1 data, and then it processes it and models tyre degradation and uses a deterministic race predictor in order to optimise F1 team pit strategy.
# Results
Trained on the 2024 season only. 2025 is the held-out season, evaluated once.

| Result | Value | Measured on |
|---|---|---|
| Lap-time RMSE, held-out races | 1.032 s vs 1.071 s for a constant-pace baseline (3.7% better; 95% CI −12.8% to +20.6%) | 2024 rounds 19–24 (5 dry races, 3,723 laps) |
| Lap-time RMSE, held-out season | 1.242 s vs 1.340 s for a constant-pace baseline (7.3% better; 95% CI +2.3% to +12.5%) | All of 2025 (24 races, 18,288 laps) |
| Leakage (training–serving skew) | Without the point-in-time gate, RMSE looks 1.4% better than it really is | 2024 rounds 19–24 |

Every number comes from `notebooks/05_final_report.ipynb`. Intervals come from a bootstrap over
races (laps within a race aren't independent). On five test races, the 2024 improvement can't be
told apart from noise. On the 24 races of 2025, B1 beats the baseline in 99% of resamples.

**Scoring fix (Dec 2026).** The first version scored every lap, including the first three clean
laps of each stint. Those laps are the stint's baseline, so the prediction partly contained the
answer. Only laps after the baseline window are scored now. The model is unchanged, and 2025 was
re-scored with the corrected metric, not re-tuned. The old numbers were 0.998 s vs 1.025 s (2024)
and 1.193 s vs 1.277 s (2025): the leak flattered the error by 3–5%, more than the 1.4% the
point-in-time gate prevents.

# How to run
The `make recommend` command takes arguments --season, --round, --driver and --lap. The default is 2025, round 14, Lando Norris, lap 44.
```bash
make ingest     # ingest raw data with FastF1 API
make recommend  # recommend pit strategy based on season, round, lap and driver
```
# What's next
- Monte-carlo race predictor
- Feature store
- State-space degradation model
- Experiment tracking with MLflow
# Architecture
```  
  FastF1 archive ────► ┌──────────────────────────────────────┐
                       │  ingest/                             │
                       │  two timestamps, no cleaning at all  │
                       └───────────────┬──────────────────────┘
                                       │  
                       ┌───────────────▼──────────────────────┐
                       │  features/  fuel correction, tyre    │
                       │  age, stint state, rolling pace, etc │
                       └───────────────┬──────────────────────┘
                                       │  
                       ┌───────────────▼──────────────────────┐
                       │  models/  linear degradation         │
                       │  "s lost per lap of tyre age"        │
                       └───────────────┬──────────────────────┘
                                       │  
                       ┌───────────────▼──────────────────────┐
                       │  simulation/  deterministic          │
                       │  pit lap A vs lap B vs stay out      │
                       └───────────────┬──────────────────────┘
                                       │
                       ┌───────────────▼──────────────────────┐
                       │  serving/   "box lap 31, +1.3 s"     │
                       └──────────────────────────────────────┘
```
