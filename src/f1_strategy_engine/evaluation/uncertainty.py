"""How sure is "B1 beats B0"? A bootstrap over races.

Laps within a race are strongly correlated (same track, weather, cars), so the
independent unit is the race, not the lap. Resampling whole races with
replacement and recomputing the improvement each time shows how much the
headline number would move with a different handful of races.
"""

import numpy as np
import pandas as pd

from f1_strategy_engine.evaluation.report import TARGET

RACE_KEY = ["season", "round"]


def _per_race_squared_error(residuals: pd.DataFrame, model: str) -> pd.DataFrame:
    """Sum of squared residuals and lap count per race, for one model."""
    rows = residuals[residuals["model"] == model]
    squared = (rows[TARGET] - rows["predicted"]) ** 2
    return squared.groupby([rows[k] for k in RACE_KEY]).agg(["sum", "count"])


def race_bootstrap(
    residuals: pd.DataFrame,
    baseline: str = "B0",
    model: str = "B1",
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> pd.Series:
    """% RMSE improvement of `model` over `baseline`, with a bootstrap interval.

    `residuals` is `TrainResult.residuals` (one row per model and scored lap).
    Each resample draws races with replacement and pools their laps, so the RMSE
    is computed exactly as the headline one is, just on a different race set.
    """
    base = _per_race_squared_error(residuals, baseline)
    other = _per_race_squared_error(residuals, model).reindex(base.index)

    def improvement(weights: np.ndarray) -> np.ndarray:
        """weights: (resamples, races) count of how often each race was drawn."""
        rmse_base = np.sqrt(
            weights @ base["sum"].to_numpy() / (weights @ base["count"].to_numpy())
        )
        rmse_other = np.sqrt(
            weights @ other["sum"].to_numpy() / (weights @ other["count"].to_numpy())
        )
        return 100 * (rmse_base - rmse_other) / rmse_base

    n_races = len(base)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_races, size=(n_boot, n_races))
    weights = np.zeros((n_boot, n_races))
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)

    estimate = improvement(np.ones((1, n_races)))[0]
    samples = improvement(weights)
    tail = (1 - level) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return pd.Series(
        {
            "races": n_races,
            "improvement %": estimate,
            f"low {level:.0%}": low,
            f"high {level:.0%}": high,
            "share of resamples B1 better": (samples > 0).mean(),
        }
    )
