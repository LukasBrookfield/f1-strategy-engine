## ADR 003: MVP scope
### Context
- The full idea is large: a state-space degradation model, a Monte Carlo race simulator, a feature store and live recommendations.
- I wanted a complete path from raw data to a recommendation first, and to add depth to it afterwards.
### Decision
- **Kept, because they are hard to add later:**
  - two timestamps on every raw row, and one function (`as_of`) that decides what was known at a given time
  - splitting by whole race, with a whole season held out
  - one interface for every model
  - tests that run offline in CI
- **Left out, because they can be added without rewriting anything:**

| Left out | What I use instead | When it becomes worth it |
|---|---|---|
| State-space or hierarchical model | One straight line per compound | Next: B1's slope isn't a real degradation rate (ADR 007) |
| Per-circuit model (B2) | A pooled model, with per-circuit slopes as a diagnostic | With more seasons, as each circuit appears once per season |
| Monte Carlo simulation | A deterministic projection, with a bootstrap for confidence | When modelling safety cars and rivals |
| Feature store | Plain functions over gated rows | When several models share features, or they are served online |
| MLflow | `results/runs.csv` with the commit and settings of each run | When there are many runs to compare |
| Orchestration and containers | A Makefile | When something has to run on a schedule |
| pydantic and typer | A frozen dataclass and argparse | When the config or CLI grows |
| My own RMSE and MAE | scikit-learn's, checked by hand-computed tests | Never |

### Consequences
- Every stage exists and is tested, so each upgrade replaces one part and can be compared with what was there before.
- **Negative:** the modelling is the weakest part of this version, and the README says so.
