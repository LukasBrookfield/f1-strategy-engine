"""Silver flags and feature definitions, on hand-made laps with known answers."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_laps, ts

from f1_strategy_engine.features import definitions as fd
from f1_strategy_engine.features.silver import add_flags, is_representative


def _pace(laps):
    return fd.fuel_corrected_lap_time(laps)


# --- silver flags -------------------------------------------------------


def test_flags_mark_lap1_pits_and_neutralisations():
    laps = make_laps(
        [80.0] * 5,
        lap_number=[1, 2, 3, 4, 5],
        pit_in_time_utc=[pd.NaT, ts(1), pd.NaT, pd.NaT, pd.NaT],
        pit_out_time_utc=[pd.NaT, pd.NaT, ts(2), pd.NaT, pd.NaT],
        track_status=["1", "1", "1", "41", "126"],
    )
    flags = add_flags(laps)
    assert flags["is_lap1"].tolist() == [True, False, False, False, False]
    assert flags["is_inlap"].tolist() == [False, True, False, False, False]
    assert flags["is_outlap"].tolist() == [False, False, True, False, False]
    assert flags["is_safety_car_lap"].tolist() == [False, False, False, True, False]
    assert flags["is_vsc_lap"].tolist() == [False, False, False, False, True]


def test_add_flags_does_not_mutate_input():
    laps = make_laps([80.0])
    add_flags(laps)
    assert "is_lap1" not in laps.columns


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("is_accurate", False),
        ("is_accurate", None),  # missing flag excludes
        ("deleted", True),
        ("deleted", None),
        ("fastf1_generated", True),
        ("lap_time_s", None),
    ],
)
def test_unrepresentative_laps(column, value):
    laps = add_flags(make_laps([80.0], **{column: pd.Series([value], dtype=object)}))
    laps = laps.astype({"is_accurate": "boolean", "deleted": "boolean"})
    assert not is_representative(laps, _pace(laps)).iloc[0]


def test_clean_lap_is_representative():
    laps = add_flags(make_laps([80.0]))
    assert is_representative(laps, _pace(laps)).iloc[0]


# --- features -----------------------------------------------------------


def test_stint_lap_index_starts_at_one_and_counts_lap_numbers():
    # Lap 4 is missing from the rows: lap 5 must still be stint lap 4
    laps = make_laps([80.0] * 3, lap_number=[2, 3, 5])
    assert fd.stint_lap_index(laps).tolist() == [1, 2, 4]


def test_baseline_is_nan_until_three_representative_laps():
    laps = add_flags(make_laps([80.0, 81.0]))
    assert fd.delta_to_stint_baseline(laps).isna().all()


def test_baseline_is_the_median_of_the_first_three_clean_laps():
    # Same laps_remaining offset cancels: work in fuel-corrected time directly
    laps = add_flags(make_laps([80.0, 82.0, 81.0, 85.0], scheduled_laps=72))
    pace = _pace(laps)
    baseline = pace.iloc[:3].median()
    expected = pace - baseline
    pd.testing.assert_series_equal(
        fd.delta_to_stint_baseline(laps), expected, check_names=False
    )


def test_baseline_skips_unrepresentative_laps():
    laps = add_flags(
        make_laps([80.0, 99.0, 81.0, 82.0], deleted=[False, True, False, False])
    )
    delta = fd.delta_to_stint_baseline(laps)
    pace = _pace(laps)
    assert delta.iloc[0] == pytest.approx(pace.iloc[0] - pace.iloc[[0, 2, 3]].median())


def test_rolling_median_ignores_bad_laps_and_carries_forward():
    laps = add_flags(
        make_laps([80.0, 90.0, 82.0], deleted=[False, True, False], scheduled_laps=4)
    )
    pace = _pace(laps)
    rolling = fd.rolling_median_last_3(laps)
    assert rolling.iloc[0] == pytest.approx(pace.iloc[0])
    assert rolling.iloc[1] == pytest.approx(pace.iloc[0])  # deleted: carried
    assert rolling.iloc[2] == pytest.approx(np.median(pace.iloc[[0, 2]]))


def test_compound_text_none_becomes_missing():
    laps = make_laps([80.0, 80.0], compound=["None", "SOFT"])
    out = fd.compound(laps)
    assert out.isna().tolist() == [True, False]
    assert isinstance(out.dtype, pd.CategoricalDtype)


def test_unknown_compound_raises():
    with pytest.raises(ValueError, match="Unknown"):
        fd.compound(make_laps([80.0], compound="HYPERSOFT"))


def test_circuit_alias_maps_to_one_category():
    out = fd.circuit(make_laps([80.0], circuit="Miami Gardens"))
    assert out.iloc[0] == "Miami"


def test_weather_join_uses_latest_sample_known_and_not_stale():
    laps = make_laps([80.0, 80.0, 80.0])  # known at 90, 180, 270 s
    weather = pd.DataFrame(
        {
            "season": 2024,
            "round": 15,
            "session": "R",
            "track_temp": [30.0, 31.0, 45.0],
            "knowledge_time_utc": [ts(0), ts(170), ts(400)],
        }
    )
    # lap 1: sample at 0 s (90 s old, fresh); lap 2: sample at 170 s;
    # lap 3: sample at 170 s is 100 s old, still within 2 min; the 400 s one is future
    assert fd.track_temp(laps, weather).tolist() == [30.0, 31.0, 31.0]

    stale = weather.assign(knowledge_time_utc=[ts(0), ts(1), ts(400)])
    assert fd.track_temp(laps, stale).isna().tolist() == [False, True, True]


def test_stint_baseline_is_constant_per_stint_and_matches_the_delta():
    laps = add_flags(make_laps([80.0, 82.0, 81.0, 85.0]))
    baseline = fd.stint_baseline(laps)
    assert baseline.nunique() == 1
    pd.testing.assert_series_equal(
        fd.delta_to_stint_baseline(laps),
        (_pace(laps) - baseline).rename("delta_to_stint_baseline"),
    )
