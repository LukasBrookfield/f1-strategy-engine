# Leakage post-mortem

**Without a point-in-time gate, my pipeline believed it could forecast 41% more laps than it could have live, and its reported error was 1.4% too low. I also found two leaks that the gate can't catch: one worth up to 2.1%, and one in my own scoring worth 3–4%.**

| Leak | How much it lowered the RMSE | Status |
|---|---|---|
| Using laps that hadn't happened yet | 1.4% | Blocked by the gate |
| Knowing in advance which laps get deleted | At most 2.1% | Measured, still there |
| Scoring laps that were part of their own prediction | 3.3% on 2024, 3.9% on 2025 | Fixed |

All numbers are for B1, the per-compound model. Unless stated otherwise, they are measured on 2024 rounds 19–24.

## The problem
Historical data shows the whole race at once, while a live system only sees what has happened so far. If training or evaluation uses anything that wasn't available live, the reported error is better than the real one. This is called training–serving skew.

## Method
- Every raw row stores when it happened and when it could be known. One function, `as_of`, hides the rows that weren't known yet.
- A decision is made each time the leader completes a lap. At each decision, the model forecasts the rest of every driver's current stint.
- The experiment runs twice, with the gate on and off. The model, the races and the decision times are the same. Only the stint baseline (the median of the first 3 clean laps) can differ.
- `f1se leakage-report` reproduces the tables in sections 1 and 2.

## 1. Laps that hadn't happened yet

| | Forecasts | RMSE (s) |
|---|---|---|
| Gate off | 64,191 | 1.095 |
| Gate on | 45,557 | 1.111 |

On the 45,557 forecasts that both arms make, the predictions are identical, because both use the same first 3 clean laps as the baseline. **The whole gap comes from 18,634 extra forecasts**, made before the stint had a baseline. With the gate off, that baseline was built from future laps, sometimes including the one being forecast.

The 1.4% compares two different sets of laps, so I also compared forecasts the same number of laps ahead:

| Laps ahead | Gate on, RMSE (s) | Extra forecasts, RMSE (s) | Extra forecasts better by |
|---|---|---|---|
| 1–3 | 1.045 | 0.816 | 22% |
| 4–6 | 1.067 | 0.900 | 16% |
| 7–10 | 1.099 | 0.957 | 13% |
| 11–20 | 1.164 | 1.063 | 9% |
| 21+ | 1.216 | 1.288 | −6% |

The advantage is largest for the next few laps, which matter most for a pit decision, and it is gone beyond 20 laps. The overall average hides both. The comparison still isn't perfect, as the extra forecasts are all made early in a stint.

**Why is 1.4% so small?** The model only takes one number from the race so far, the baseline, and most forecasts are made after that baseline is known. A model with more live inputs would have more to leak.

## 2. Deleted laps
Race control can delete a lap time after the lap has ended. The archive only stores the final result, so even with the gate on, the baseline skips laps that hadn't been deleted yet. The gate hides rows, and this is a value inside a row.

I ran a third arm that ignores deletions when it builds baselines. It changes 5% of the forecasts, and the RMSE goes from 1.111 to 1.134 s. The 2.1% is an upper limit, as some of those laps had already been deleted by the time of the decision.

It is still in the pipeline. Fixing it needs the time of each deletion from the race control messages.

## 3. Laps scored against themselves
My first evaluation scored every clean lap, including the 3 that make up the stint's baseline. For those laps, the prediction was partly built from the answer.

| | Before (s) | After (s) |
|---|---|---|
| 2024 rounds 19–24 | 0.998 | 1.032 |
| All of 2025 | 1.193 | 1.242 |

The gate couldn't have caught this, because every row involved was legal. The mistake was in which laps I chose to score. Now only laps after the baseline window count.

## What this doesn't measure
- **Knowledge time is derived, not observed.** I use the end of the lap + 2 s. In the timing messages for 2024, one of 25,907 matched laps was published later than that. The archive doesn't show how long a message takes to reach a user.
- **Fitted steps.** My fuel correction uses fixed physical constants, so there is nothing to leak. A fuel effect estimated from the whole race would use the future even if every row were legal. I expect that to be a larger leak, and it is the next experiment.
- **FastF1's own processing.** `is_accurate` is computed after the session. I haven't checked whether a live system would get the same values.
- **Decisions.** I measured the error in lap times, not how often the recommended pit lap changes.

The gate's 1.4% is therefore a lower bound on the total skew, not an estimate of it.

## What I would do differently
1. Decide when each forecast is made before writing any scoring code. That would have prevented the third leak.
2. Test the gate by corrupting future data and checking that nothing changes. That test now runs in CI, and it fails if the gate is removed.
3. Ask of every column when its value was final, not only when its row appeared.
