"""The leakage tables, on hand-made forecasts with known errors."""

import numpy as np
import pandas as pd
import pytest

from f1_strategy_engine.evaluation.leakage import (
    OWN_LAPS,
    SHARED_LAPS,
    compare_arms,
    compare_deletions,
    compare_horizons,
)
from f1_strategy_engine.evaluation.report import TARGET


def _arm(errors: list[float | None]) -> pd.DataFrame:
    """Forecasts for laps 2, 3, 4, ... made after lap 1. None = no forecast."""
    error = np.array(errors, dtype=float)
    return pd.DataFrame(
        {
            "decision_lap": 1,
            "lap_number": np.arange(2, len(errors) + 2),
            TARGET: 80.0,
            "predicted": 80.0 - error,
            "scored": np.isfinite(error),
        }
    )


def test_the_gap_comes_only_from_laps_the_honest_arm_cannot_forecast():
    table = compare_arms(_arm([0.5, 1.0, 1.0]), _arm([None, 1.0, 1.0]))
    assert table.loc[SHARED_LAPS, "inflation %"] == 0
    assert table.loc[OWN_LAPS, "n NONE"] == 3
    assert table.loc[OWN_LAPS, "n ROWS_ONLY"] == 2
    # leaky RMSE = sqrt((0.25 + 1 + 1) / 3), honest RMSE = 1
    expected = 100 * (1 - (2.25 / 3) ** 0.5)
    assert table.loc[OWN_LAPS, "inflation %"] == pytest.approx(expected)


def test_horizons_split_leaky_only_from_honest():
    # Laps 1-3 ahead: one leaky-only (error 0.5), two honest (error 1); 4 ahead: honest
    leaky, honest = _arm([0.5, 1.0, 1.0, 2.0]), _arm([None, 1.0, 1.0, 2.0])
    table = compare_horizons(leaky, honest)
    assert table.loc["1-3", "RMSE leaky-only"] == pytest.approx(0.5)
    assert table.loc["1-3", "leaky-only better by %"] == pytest.approx(50.0)
    assert table.loc["4-6", "n honest"] == 1
    assert np.isnan(table.loc["4-6", "RMSE leaky-only"])


def test_deletion_effect_by_hand():
    table = compare_deletions(_arm([1.0, 1.0]), _arm([1.0, 2.0]))
    row = table.iloc[0]
    assert row["RMSE deletions ignored"] == pytest.approx(2.5**0.5)
    assert row["forecasts changed %"] == 50.0
    assert row["inflation % (at most)"] > 0
