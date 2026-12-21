"""B0 and B1, including the slope hyperparameters used by the diagnostics."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_laps, ts

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.features.build import build_features
from f1_strategy_engine.models.baselines import (
    NoDegradationModel,
    PerCompoundSlopeModel,
)

NO_WEATHER = pd.DataFrame(
    {
        "season": [2024],
        "round": [15],
        "session": ["R"],
        "sample_index": [0],
        "knowledge_time_utc": [ts(0)],
        "track_temp": [30.0],
        "air_temp": [20.0],
    }
)


def _stint(driver: str, n_laps: int, s_per_lap: float) -> pd.DataFrame:
    """One clean stint whose fuel-corrected pace rises s_per_lap every lap."""
    fuel_per_lap = 1.7 * 0.03  # undo the fuel correction exactly
    laps_remaining = 72 - np.arange(2, n_laps + 2)
    times = 80.0 + s_per_lap * np.arange(n_laps) + laps_remaining * fuel_per_lap
    return make_laps(list(times), driver=driver)


def _table(*stints: pd.DataFrame) -> pd.DataFrame:
    laps = pd.concat(stints, ignore_index=True)
    return build_features(laps, NO_WEATHER, ts(10**6), PointInTimeMode.NONE)


def test_b1_recovers_a_known_slope():
    model = PerCompoundSlopeModel().fit(_table(_stint("VER", 20, 0.05)))
    assert model.slopes_["MEDIUM"] == pytest.approx(0.05)


def test_b0_predicts_the_baseline():
    table = _table(_stint("VER", 10, 0.1))
    predicted = NoDegradationModel().fit(table).predict(table)
    baseline = table["fuel_corrected_lap_time"].iloc[:3].median()
    assert np.nanmax(np.abs(predicted - baseline)) == pytest.approx(0.0)


def test_stint_weighting_only_matters_when_stint_lengths_differ():
    equal = _table(_stint("VER", 20, 0.0), _stint("NOR", 20, 0.1))
    pooled = PerCompoundSlopeModel().fit(equal).slopes_
    weighted = PerCompoundSlopeModel(weight_by_stint=True).fit(equal).slopes_
    pd.testing.assert_series_equal(pooled, weighted)

    unequal = _table(_stint("VER", 50, 0.0), _stint("NOR", 8, 0.2))
    pooled = PerCompoundSlopeModel().fit(unequal).slopes_["MEDIUM"]
    weighted = PerCompoundSlopeModel(weight_by_stint=True).fit(unequal).slopes_
    assert weighted["MEDIUM"] != pytest.approx(pooled)


def test_pooling_stints_confounds_the_slope():
    """Why audit C3's slope isn't a degradation rate, in two stints.

    A short steep stint only has laps at low stint-lap indexes, and its laps
    are slower on average, so pooled OLS reads 'tyres get faster with age'
    even though no stint does. Reweighting stints doesn't remove this; only a
    within-stint fit would.
    """
    table = _table(_stint("VER", 50, 0.0), _stint("NOR", 8, 0.2))
    assert PerCompoundSlopeModel().fit(table).slopes_["MEDIUM"] < 0


def test_max_stint_lap_drops_later_laps():
    # Flat for 10 laps, then 1 s/lap: capped at 10, the slope is flat
    times = _stint("VER", 20, 0.0)
    times.loc[10:, "lap_time_s"] += np.arange(1, 11) * 1.0
    table = _table(times)
    capped = PerCompoundSlopeModel(max_stint_lap=10).fit(table)
    assert capped.slopes_["MEDIUM"] == pytest.approx(0.0, abs=1e-9)
    assert PerCompoundSlopeModel().fit(table).slopes_["MEDIUM"] > 0.1


def test_predict_does_not_mutate_or_refit():
    table = _table(_stint("VER", 20, 0.05))
    model = PerCompoundSlopeModel().fit(table)
    before, copy = model.slopes_.copy(), table.copy()
    model.predict(table)
    pd.testing.assert_series_equal(model.slopes_, before)
    pd.testing.assert_frame_equal(table, copy)


def test_predict_needs_no_target():
    """Serving has no lap time for a lap that hasn't happened: predict must not care."""
    table = _table(_stint("VER", 20, 0.05))
    model = PerCompoundSlopeModel().fit(table)
    future = table.drop(columns=["fuel_corrected_lap_time", "delta_to_stint_baseline"])
    np.testing.assert_allclose(model.predict(future), model.predict(table))
    NoDegradationModel().fit(table).predict(future)


def test_predict_and_predict_delta_agree():
    """One formula: the simulator's path and the evaluation path give one answer."""
    table = _table(_stint("VER", 20, 0.05))
    model = PerCompoundSlopeModel().fit(table)
    row = table.iloc[10]
    expected = row["stint_baseline"] + model.predict_delta(
        "MEDIUM", int(row["stint_lap_index"])
    )
    assert model.predict(table)[10] == pytest.approx(expected)
