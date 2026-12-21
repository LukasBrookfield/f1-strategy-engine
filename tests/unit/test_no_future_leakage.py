"""The test that carries the project: features at t depend only on data known at t.

Strategy: build the features at a decision time t, then corrupt every row that
became known after t and build them again. Under ROWS_ONLY nothing may change.
Under NONE something must change, which proves the test can fail.
"""

import numpy as np
import pandas as pd
import pytest

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.features.build import build_features

# Fractions of the way through the race at which a decision is made
DECISION_POINTS = [0.1, 0.4, 0.75]


def _decision_time(laps: pd.DataFrame, fraction: float) -> pd.Timestamp:
    return laps["knowledge_time_utc"].quantile(fraction)


def _corrupt_future(laps, weather, t, flags=True):
    """Every value that became known after t replaced with something absurd.

    flags=False corrupts only the numbers, so future laps stay representative
    and can still reach a baseline when the gate is off.
    """
    laps, weather = laps.copy(), weather.copy()
    future = laps["knowledge_time_utc"] > t
    rng = np.random.default_rng(0)
    laps.loc[future, "lap_time_s"] = rng.uniform(60, 200, future.sum())
    if flags:
        laps.loc[future, "deleted"] = ~laps.loc[future, "deleted"].fillna(False)
        laps.loc[future, "track_status"] = "4"

    future_weather = weather["knowledge_time_utc"] > t
    weather.loc[future_weather, ["track_temp", "air_temp"]] = -99.0
    return laps, weather


@pytest.mark.parametrize("fraction", DECISION_POINTS)
def test_every_row_was_known_at_t(fixture_laps, fixture_weather, fraction):
    t = _decision_time(fixture_laps, fraction)
    table = build_features(fixture_laps, fixture_weather, t, PointInTimeMode.ROWS_ONLY)
    assert not table.empty
    assert (table["knowledge_time_utc"] <= t).all()


@pytest.mark.parametrize("fraction", DECISION_POINTS)
def test_future_rows_cannot_change_features(fixture_laps, fixture_weather, fraction):
    t = _decision_time(fixture_laps, fraction)
    honest = build_features(fixture_laps, fixture_weather, t, PointInTimeMode.ROWS_ONLY)

    laps, weather = _corrupt_future(fixture_laps, fixture_weather, t)
    corrupted = build_features(laps, weather, t, PointInTimeMode.ROWS_ONLY)

    pd.testing.assert_frame_equal(honest, corrupted)


# Lap ~4 (stint baselines not complete yet) and lap ~22 (just after the stops)
@pytest.mark.parametrize("fraction", [0.05, 0.3])
def test_the_test_can_fail_without_the_gate(fixture_laps, fixture_weather, fraction):
    """Same corruption under NONE: past laps' baselines move.

    Only at decision times when some stint is still building its baseline; at
    other times there is nothing for the gate to hide.
    """
    t = _decision_time(fixture_laps, fraction)
    leaky = build_features(fixture_laps, fixture_weather, t, PointInTimeMode.NONE)

    laps, weather = _corrupt_future(fixture_laps, fixture_weather, t, flags=False)
    corrupted = build_features(laps, weather, t, PointInTimeMode.NONE)

    past = leaky["knowledge_time_utc"] <= t
    columns = ["delta_to_stint_baseline", "rolling_median_last_3"]
    assert not leaky.loc[past, columns].equals(corrupted.loc[past, columns])
