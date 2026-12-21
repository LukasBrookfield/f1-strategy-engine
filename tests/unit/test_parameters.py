"""Race parameters measured from training races: pit loss and stint limits."""

import pandas as pd
import pytest
from helpers import make_laps, ts

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.features.build import build_features
from f1_strategy_engine.simulation.parameters import max_stint_laps, pit_stops

PACE = "fuel_corrected_lap_time"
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


def _one_stop(track_status="1"):
    """10 laps, in-lap on lap 6 (+8 s), out-lap on lap 7 (+14 s), MEDIUM -> HARD."""
    times = [80.0] * 10
    times[4], times[5] = 88.0, 94.0
    laps = make_laps(
        times,
        stint=[1] * 5 + [2] * 5,
        compound=["MEDIUM"] * 5 + ["HARD"] * 5,
        pit_in_time_utc=[pd.NaT] * 4 + [ts(1)] + [pd.NaT] * 5,
        pit_out_time_utc=[pd.NaT] * 5 + [ts(2)] + [pd.NaT] * 4,
        track_status=["1"] * 4 + [track_status] + ["1"] * 5,
    )
    return build_features(laps, NO_WEATHER, ts(10**6), PointInTimeMode.NONE)


def test_pit_loss_is_in_plus_out_minus_two_reference_laps():
    table = _one_stop()
    stops = pit_stops(table)
    assert len(stops) == 1

    clean = table[~table["is_inlap"] & ~table["is_outlap"]]
    expected = (
        table.loc[table["is_inlap"], PACE].iloc[0]
        + table.loc[table["is_outlap"], PACE].iloc[0]
        - 2 * clean[PACE].median()
    )
    assert stops["loss"].iloc[0] == pytest.approx(expected)
    assert stops["loss"].iloc[0] == pytest.approx(22.0, abs=0.5)


def test_stops_under_safety_car_are_dropped():
    assert pit_stops(_one_stop(track_status="4")).empty


def test_max_stint_is_the_95th_percentile_per_compound():
    rows = []
    for stint, length in enumerate(range(1, 21), start=1):
        for lap in range(1, length + 1):
            rows.append(
                {
                    "season": 2024,
                    "round": 1,
                    "session": "R",
                    "driver": f"D{stint}",
                    "stint": 1,
                    "compound": "HARD",
                    "stint_lap_index": lap,
                }
            )
    limits = max_stint_laps(pd.DataFrame(rows))
    # Stint lengths 1..20: the 95th percentile is 19.05, rounded to 19
    assert limits["HARD"] == 19
