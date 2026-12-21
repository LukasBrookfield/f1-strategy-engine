"""Race bootstrap and the runs log."""

import pandas as pd
import pytest

from f1_strategy_engine.evaluation.report import TARGET, results_table
from f1_strategy_engine.evaluation.tracking import log_run
from f1_strategy_engine.evaluation.uncertainty import race_bootstrap


def _residuals(errors_by_race: dict[str, dict[int, list[float]]]) -> pd.DataFrame:
    """{model: {round: [lap errors]}} -> a residual frame with actual = 80 + error."""
    rows = [
        {
            "model": model,
            "season": 2024,
            "round": round_number,
            "compound": "HARD",
            TARGET: 80.0 + error,
            "predicted": 80.0,
        }
        for model, races in errors_by_race.items()
        for round_number, errors in races.items()
        for error in errors
    ]
    return pd.DataFrame(rows)


def test_estimate_matches_the_headline_table():
    residuals = _residuals(
        {
            "B0": {19: [1.0, -1.0], 20: [2.0, 0.5, -0.5]},
            "B1": {19: [0.5, -1.0], 20: [1.0, 0.5, -0.5]},
        }
    )
    table = results_table(residuals)
    b0, b1 = table.loc[("B0", "ALL"), "rmse"], table.loc[("B1", "ALL"), "rmse"]
    result = race_bootstrap(residuals)
    assert result["improvement %"] == pytest.approx(100 * (b0 - b1) / b0)


def test_identical_races_give_a_zero_width_interval():
    same = {r: [1.0, -1.0] for r in (19, 20, 21)}
    better = {r: [0.5, -0.5] for r in (19, 20, 21)}
    result = race_bootstrap(_residuals({"B0": same, "B1": better}))
    assert result["low 95%"] == pytest.approx(50.0)
    assert result["high 95%"] == pytest.approx(50.0)
    assert result["share of resamples B1 better"] == 1.0


def test_interval_straddles_zero_when_races_disagree():
    residuals = _residuals(
        {
            "B0": {19: [1.0], 20: [1.0]},
            "B1": {19: [0.2], 20: [3.0]},  # much better in one race, worse in the other
        }
    )
    result = race_bootstrap(residuals)
    assert result["low 95%"] < 0 < result["high 95%"]


def test_runs_log_appends_with_one_header(tmp_path):
    results = results_table(_residuals({"B0": {19: [1.0]}, "B1": {19: [0.5]}}))
    path = tmp_path / "results" / "runs.csv"
    log_run(results, path, pit_mode="ROWS_ONLY")
    log_run(results, path, pit_mode="NONE")

    runs = pd.read_csv(path)
    assert len(runs) == 2 * len(results)
    assert set(runs["pit_mode"]) == {"ROWS_ONLY", "NONE"}
    assert {"run_at_utc", "commit", "model", "rmse"} <= set(runs.columns)
