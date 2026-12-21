# F1 tyre degradation modelling with strategy recommendation
This project forecasts how F1 lap times change as tyres age, and uses that to compare pit strategies at any point in a dry race, using only what was known at that moment.

```console
$ make recommend
Race: 2025 R14 Budapest · Driver NOR · Lap 44 of 70 · On HARD, stint lap 13
Degradation: HARD 0.004 s/lap · pit loss 20.1 s

  Stay out to the end      projected remaining time   2067.1 s
  Box lap 53 -> SOFT       projected remaining time   2078.5 s
  Box lap 54 -> SOFT       projected remaining time   2078.5 s
  Box lap 52 -> SOFT       projected remaining time   2078.5 s
  Box lap 55 -> SOFT       projected remaining time   2078.6 s

Too close to call: Stay out to the end vs Box lap 53 -> SOFT by 11.4 s.
  Over 200 resamples of the 18 training races: ahead in 78%, margin 90% interval -5.9 to +22.8 s, best of all options in 72%.
  Both strategies fit the resampled stint limits in 100% of resamples; an illegal best counts as a loss, and the interval uses only resamples where both are legal.
NOTE: deterministic, single-car projection in fuel-corrected time. No safety cars, traffic, rivals or tyre cliff.
```

This is the 2025 Hungarian Grand Prix after lap 44. Norris stayed out and won, but one race can't show that the advice was right (see [Limitations](#limitations)).

# Results
Trained on 2024 only. 2025 is the held-out season.

| Result | Value | Measured on |
|---|---|---|
| Lap-time RMSE, held-out season | 1.242 s vs 1.340 s for a constant-pace baseline (7.3% better, 95% interval +2.3% to +12.5%) | All of 2025 (24 races, 18,288 laps) |
| Lap-time RMSE, held-out races | 1.032 s vs 1.071 s (3.7% better, 95% interval −12.8% to +20.6%) | 2024 rounds 19–24 (5 dry races, 3,723 laps) |
| Leakage (training–serving skew) | Without the point-in-time gate, the pipeline makes 41% more forecasts than it could live, and RMSE looks 1.4% better than it is | 2024 rounds 19–24 |
| Fitted slope per compound | SOFT 0.058, MEDIUM −0.008, HARD 0.004 s per lap. **Not a wear rate**, see below | 2024 rounds 1–18 |

- The intervals come from resampling whole races, as laps in the same race aren't independent. The 2024 test races alone can't separate the model from the baseline. The 2025 season can.
- **2025 was scored twice.** The first version also scored the laps that make up each stint's baseline, so the prediction partly contained the answer. I fixed the scoring and left the model unchanged. The old numbers were 0.998 s vs 1.025 s (2024) and 1.193 s vs 1.277 s (2025).

**Read more:** [leakage post-mortem](docs/leakage-postmortem.md) · [writeup, including what didn't work](docs/writeup.md) · [decision records](docs/decisions/index.md)

# Limitations
**I can't show that the recommendations are good.** If the engine says lap 30 and the team stopped on lap 34, nothing in the data says what lap 30 would have led to. Agreeing with the team isn't proof, and neither is winning in my own simulator. I therefore test the parts separately: the lap-time forecasts on races the model hasn't seen, and the strategy arithmetic with hand-computed tests.

- **The slope isn't a wear rate.** A negative MEDIUM slope would mean tyres get faster with age. One line through all stints mixes short stints with long, well-managed ones. Fitted per circuit, about half of the MEDIUM and HARD slopes are a plausible 0.05–0.11 s per lap ([ADR 007](docs/decisions/0007-degradation-models.md)).
- **The projection is simple.** It has no traffic, rivals, safety cars or sudden tyre drop-off, and at most one more stop. The reported confidence doesn't cover any of these.
- **Some leakage remains.** The archive already knows which laps were later deleted. That makes the error look at most 2.1% better.
- **There isn't always an answer.** The engine needs 3 clean laps in the current stint, and only covers slick tyres.
- **Pit loss is measured per circuit, but only for circuits in 2024 rounds 1–18.** Other circuits use the median, 22.4 s.

# How to run
You need [uv](https://docs.astral.sh/uv/). The tests are offline and use one race that is included in the repo:
```bash
git clone https://github.com/LukasBrookfield/f1-strategy-engine.git
cd f1-strategy-engine
make setup
make test
```
To reproduce the numbers, download the data first. FastF1 is slow, so a season can take over an hour:
```bash
make ingest                        # 2024
make ingest SEASON=2025 ROUND=14   # the demo race (leave out ROUND for all of 2025)

make train            # 2024 results and slopes
make leakage-report   # every leakage number except the scoring fix
make recommend        # the demo above
```
The 2025 results and the intervals are in [`notebooks/05_final_report.ipynb`](notebooks/05_final_report.ipynb), which needs both seasons.

For another race: `make recommend REC_SEASON=2024 REC_ROUND=20 DRIVER=VER LAP=30`

# What's next
- A slope fitted within each stint, then a state-space degradation model
- Monte Carlo race simulation with safety cars and traffic
- A feature store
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
