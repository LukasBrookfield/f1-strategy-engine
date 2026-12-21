## ADR 007: Degradation models
### Context
- I need a simple model that every later model has to beat, and a way to add models without changing the evaluation.
### Decision
- **B0:** the stint baseline, so no degradation. It shows whether modelling degradation helps at all.
- **B1:** the stint baseline plus a straight line per compound, fitted with ordinary least squares on `stint_lap_index`.
- The target is the difference from the stint baseline instead of the lap time, so the model doesn't have to learn how fast each car and track is.
- **Slicks only.** On a drying track, intermediates get faster with age. That is the track, not the tyre.
- Models follow a `Protocol` with `fit` and `predict`. Any class with those two methods works without inheriting anything. Learned values end in `_`, as in scikit-learn.
- `predict_delta` is the only place that evaluates a single lap of the fitted line, and the recommender calls it. `predict` never needs the lap time it is predicting. A test checks that the two agree.
### B1's slope is not a degradation rate
- Fitted on 2024 rounds 1–18, the slopes are SOFT 0.058, MEDIUM −0.008 and HARD 0.004 s/lap. A negative slope would mean that tyres get faster with age, which isn't plausible.
- Fitted per circuit, about half of the MEDIUM and HARD slopes are between 0.05 and 0.11 s/lap, which is plausible.
- **Why pooling breaks it:** only some stints reach a high tyre age, and those tend to be the ones where the tyres held up. The line then compares different stints with each other instead of following tyres as they age. The track gaining grip and a wrong fuel constant would push in the same direction, but I haven't measured either.
- I tried three fixes, tested on 2024 rounds 19–24:

| Variant | SOFT | MEDIUM | HARD | RMSE (s) |
|---|---|---|---|---|
| **B1** | 0.058 | −0.008 | 0.004 | **1.032** |
| Every stint weighted equally | 0.030 | 0.021 | 0.020 | 1.052 |
| Only stint laps up to 35 | 0.058 | 0.034 | 0.035 | 1.075 |
| Without races that had rain | 0.034 | −0.020 | 0.002 | 1.028 |

- I kept B1. Two fixes give more plausible slopes but worse predictions. The third is 0.004 s better, far less than the variation between races, and choosing it because of the test races would be tuning on them.
### Consequences
- For MEDIUM and HARD, B1 mostly predicts through its intercept: laps after the baseline window are about 0.45 s slower. It works as a pace forecast, but shouldn't be quoted as a wear rate.
- The next step is a slope fitted within each stint, or per-circuit slopes pulled towards a shared mean.
