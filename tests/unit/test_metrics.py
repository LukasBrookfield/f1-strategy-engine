"""The headline metrics, checked by hand. The roadmap's Phase 3 item 4."""

import pandas as pd
import pytest

from f1_strategy_engine.evaluation.report import TARGET, results_table


def _residuals(actual, predicted, model="B1", compound="SOFT"):
    return pd.DataFrame(
        {
            "model": model,
            "compound": compound,
            TARGET: actual,
            "predicted": predicted,
        }
    )


def test_hand_computed_rmse_and_mae():
    # errors: 1, -1, 2, 0 -> MAE = 4/4 = 1, RMSE = sqrt(6/4)
    residuals = _residuals([81.0, 79.0, 82.0, 80.0], [80.0] * 4)
    row = results_table(residuals).loc[("B1", "ALL")]
    assert row["n_scored"] == 4
    assert row["mae"] == pytest.approx(1.0)
    assert row["rmse"] == pytest.approx(1.5**0.5)


def test_rmse_is_never_below_mae():
    residuals = _residuals([80.0, 80.0, 80.0, 90.0], [80.5, 79.5, 80.2, 81.0])
    row = results_table(residuals).loc[("B1", "ALL")]
    assert row["rmse"] >= row["mae"]


def test_rmse_equals_mae_when_every_error_is_the_same_size():
    residuals = _residuals([81.0, 79.0], [80.0, 80.0])
    row = results_table(residuals).loc[("B1", "ALL")]
    assert row["rmse"] == pytest.approx(row["mae"])


def test_per_compound_rows_and_overall_row():
    residuals = pd.concat(
        [
            _residuals([81.0], [80.0], compound="SOFT"),
            _residuals([80.0, 80.0], [80.0, 80.0], compound="HARD"),
        ]
    )
    table = results_table(residuals)
    assert table.loc[("B1", "SOFT"), "rmse"] == pytest.approx(1.0)
    assert table.loc[("B1", "HARD"), "rmse"] == pytest.approx(0.0)
    assert table.loc[("B1", "ALL"), "n_scored"] == 3
