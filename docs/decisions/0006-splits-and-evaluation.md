## ADR 006: Splits and evaluation
### Context
- Laps in the same race share the track, the weather and the cars. A random split over laps would put almost identical laps in train and test.
### Decision
- **Split by whole race, in time order.** Train on 2024 rounds 1–18 and test on rounds 19–24. `race_split` refuses a table with more than one season.
- **Hold out all of 2025.** `build_modelling_table` raises an error if 2025 is requested without `include_holdout=True`. 2026 isn't used, as the regulations changed.
- **Metrics:** RMSE first, as large errors matter most for strategy, with MAE and the number of laps next to it.
- **What is scored:** representative laps on slick tyres, raced after the stint's baseline window. Using a lap's own flags to choose what to score doesn't leak, as it doesn't change any prediction.
- **Uncertainty:** a bootstrap that resamples whole races, because laps within a race aren't independent.
### The scoring mistake
- At first every representative lap was scored, including the 3 laps that make up the stint's baseline. About 15% of the scored laps were part of their own prediction.
- Fixing it raised B1's RMSE from 0.998 to 1.032 s on 2024 rounds 19–24, and from 1.193 to 1.242 s on 2025.
- 2025 was therefore scored twice, with the same model and a corrected metric. No model was changed because of a 2025 result.
### Consequences
- B1's improvement over B0 is 3.7% on 2024 (95% interval −12.8% to +20.6%) and 7.3% on 2025 (+2.3% to +12.5%). Round 21 was wet and has no scored laps, so the 2024 test set is only 5 races and can't separate the two models.
- **Negative:** each circuit appears once per season, so rounds 19–24 are all circuits that weren't trained on. Per-circuit values such as pit loss can only be tested on 2025.
- **Negative:** the first 2025 evaluation was committed together with a data fix needed to load 2025. The git history can't prove that the model was frozen before that run. Next time I would commit the frozen model first.
