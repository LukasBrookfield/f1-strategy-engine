"""End to end on the fixture race: raw -> features -> models -> leakage arms -> CLI."""

import numpy as np
import pandas as pd
import pytest

from f1_strategy_engine.cli import main
from f1_strategy_engine.constants import SLICK_COMPOUNDS, PointInTimeMode
from f1_strategy_engine.evaluation.leakage import race_forecasts
from f1_strategy_engine.evaluation.report import score_models
from f1_strategy_engine.features.build import build_features

NOW = pd.Timestamp("2030-01-01", tz="UTC")


@pytest.fixture(scope="module")
def table(fixture_laps, fixture_weather):
    return build_features(fixture_laps, fixture_weather, NOW, PointInTimeMode.ROWS_ONLY)


def test_one_output_row_per_raw_lap(table, fixture_laps):
    assert len(table) == len(fixture_laps)


def test_models_fit_and_score(table):
    """Train and test on the same race: only checks the plumbing, not accuracy."""
    run = score_models(table, table)
    slopes = run.models["B1"].slopes_
    assert set(slopes.index) <= {str(c) for c in SLICK_COMPOUNDS}
    assert np.isfinite(slopes).all()
    assert (run.results["rmse"] >= run.results["mae"]).all()


@pytest.fixture(scope="module")
def forecasts(fixture_laps, fixture_weather):
    return {
        mode: race_forecasts(fixture_laps, fixture_weather, mode, NOW)
        for mode in (PointInTimeMode.NONE, PointInTimeMode.ROWS_ONLY)
    }


def test_both_arms_forecast_the_same_rows(forecasts):
    leaky = forecasts[PointInTimeMode.NONE]
    honest = forecasts[PointInTimeMode.ROWS_ONLY]
    keys = ["driver", "lap_number", "decision_lap"]
    pd.testing.assert_frame_equal(leaky[keys], honest[keys])


def test_honest_arm_never_has_more_baselines(forecasts):
    leaky = forecasts[PointInTimeMode.NONE]["stint_baseline"].notna()
    honest = forecasts[PointInTimeMode.ROWS_ONLY]["stint_baseline"].notna()
    assert not (honest & ~leaky).any()
    assert (leaky & ~honest).any(), "the gate should remove some early baselines"


def test_forecasts_are_only_for_later_laps(forecasts):
    rows = forecasts[PointInTimeMode.ROWS_ONLY]
    assert (rows["lap_number"] > rows["decision_lap"]).all()


def test_ignoring_deletions_changes_baselines_but_not_the_flags(
    fixture_laps, fixture_weather, forecasts
):
    """Baselines as if nothing was deleted; the real flags still decide scoring."""
    mode = PointInTimeMode.ROWS_ONLY
    race = (fixture_laps, fixture_weather, mode, NOW)
    ignoring = race_forecasts(*race, ignore_deletions=True)

    nothing_deleted = fixture_laps.assign(deleted=False)
    expected = race_forecasts(nothing_deleted, fixture_weather, mode, NOW)
    pd.testing.assert_series_equal(
        ignoring["stint_baseline"], expected["stint_baseline"]
    )
    assert ignoring["deleted"].any()
    pd.testing.assert_series_equal(ignoring["deleted"], forecasts[mode]["deleted"])


def test_cli_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "recommend" in capsys.readouterr().out
