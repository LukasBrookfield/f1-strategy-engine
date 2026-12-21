# Writeup

The project forecasts lap times as F1 tyres age, and uses those forecasts to compare pit strategies. This page covers why I built it this way, what the results mean and what didn't work.

## Why two timestamps
A strategy decision can only use what is known at that moment. Every raw row therefore stores when it happened and when it could be known, and one function decides what is visible at a given time. This is hard to add later, as every feature depends on it. It also made it possible to measure leakage by switching the gate off.

## Why fuel correction comes first
A car gets faster as it burns fuel, and slower as its tyres wear. Both change a little every lap, so without a correction they partly cancel and the tyres look better than they are. I used a fixed physical correction of 0.051 s per lap, because estimating it from the same laps would mix the two effects again.

## What the results mean
- **The model helps, a little.** B1 beats a constant-pace baseline by 7.3% on the 24 races of 2025 (95% interval +2.3% to +12.5%). On the five dry test races of 2024 the gain is 3.7%, but the interval runs from −12.8% to +20.6%, so those races alone show nothing.
- **2025 is harder than 2024.** B1's error goes from 1.032 to 1.242 s. The baseline model gets worse too, from 1.071 to 1.340 s.
- **The leak the gate blocks is small, at 1.4%.** My own scoring mistake was worth more, at 3–4%. The [post-mortem](leakage-postmortem.md) covers both, and a third leak that is still there.

## What didn't work
**My evaluation leaked.** In a project about leakage, I scored laps that were part of their own prediction. Fixing it raised the error by 3–4%. I left the old numbers in the README next to the new ones.

**The degradation slope isn't a degradation rate.** The model says medium tyres get 0.008 s *faster* per lap. Fitting one line through all stints compares short stints with long ones, instead of following tyres as they age. I tried weighting stints equally, capping their length and removing races with rain. The first two gave more plausible slopes but worse predictions, and the third made no real difference. I kept the model and stopped calling its slope a wear rate.

**My confidence threshold was wrong.** The recommender called anything closer than 2 s a toss-up. In the demo it reported an 11.4 s lead as a clear recommendation. When I refitted everything on resampled races, that option only won 78% of the time. It now says "too close to call".

**I lost my first test suite.** I hadn't committed it, and CI stayed green because it was only running one smoke test. While rebuilding it, I found that the writer accepted timestamps without a timezone. CI now has to pass before anything can be merged, which I checked by trying to merge a failing test.

## What I would do next
1. Fit the slope within each stint, or share information between circuits, so that it means something physical.
2. Add safety cars and traffic with a Monte Carlo simulation, which turns a time difference into a probability of winning.
3. Use the time of each lap deletion, and measure how often leakage changes the recommended pit lap.

The reasoning behind each choice is in the [decision records](decisions/index.md).
