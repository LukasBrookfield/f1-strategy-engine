## ADR 008: Race simulation and recommendation
### Context
- A strategy is a choice between options, so the engine has to compare them and say how sure it is.
### Decision
- **Deterministic projection.** For each option, add up the predicted laps on the current tyres, the pit loss and the laps on the new tyres. Everything is in fuel-corrected time, as fuel adds the same amount to every option.
- **Options:** stay out, or one stop on any later lap for any slick compound. Staying out is only allowed once two dry compounds have been used.
- **Values measured from the training races, not assumed:**
  - Pit loss: in-lap + out-lap − 2 × the driver's median representative lap. Safety-car stops and wet-tyre stops are left out. A circuit that wasn't trained on gets the overall median, 22.4 s.
  - Compound offset: the median change in baseline between consecutive stints of the same driver.
  - Longest stint: the 95th percentile per compound. The engine never projects beyond it.
- **Confidence from a bootstrap.** Resample the training races 200 times, refit everything and rank the options again. It gives a recommendation only if the best option beats the runner-up in at least 80% of the resamples. Otherwise it says "too close to call".
### Why not a fixed margin
- The first version called anything under 2 s too close. That was the wrong scale: errors in the fitted values add up over the remaining laps, while lap-to-lap noise mostly cancels between two options.
- In the demo, staying out is projected to be 11.4 s faster, which looked certain. It only wins 78% of the resamples.
- 80% is a judgement call, not a derived number.
### Consequences
- The three crudest assumptions, and what would fix them:
  1. **The car is alone on track.** Needs a model of traffic and rivals.
  2. **No safety cars.** Needs Monte Carlo simulation with measured safety-car rates.
  3. **Tyres wear in a straight line, with a slope that isn't a real wear rate** (ADR 007). Needs a better model, including the point where a tyre suddenly drops off.
- **Negative:** the bootstrap covers uncertainty in the fitted values, not in these assumptions. The real uncertainty is larger.
- **Negative:** a recommendation takes about 15 s longer. `--resamples 0` skips the bootstrap.
- **Negative:** for a 2024 round up to 18, the race being recommended on is part of the training data. The demo uses 2025 for that reason.
