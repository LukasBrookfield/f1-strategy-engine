"""The point-in-time gate. Every frame is built by hand so the answer is known."""

import pandas as pd
import pytest
from helpers import ts

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.ingest.as_of import as_of

KEYS = ["driver", "lap_number"]


@pytest.fixture
def four_laps() -> pd.DataFrame:
    """Two drivers, two laps each, known at 10, 20, 30 and 40 s."""
    return pd.DataFrame(
        {
            "driver": ["VER", "NOR", "VER", "NOR"],
            "lap_number": [1, 1, 2, 2],
            "lap_time_s": [80.0, 81.0, 79.0, 80.5],
            "knowledge_time_utc": [ts(10), ts(20), ts(30), ts(40)],
        }
    )


def test_rows_only_keeps_rows_known_at_t(four_laps):
    out = as_of(four_laps, ts(25), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    assert sorted(out["knowledge_time_utc"]) == [ts(10), ts(20)]


def test_rows_only_includes_a_row_known_exactly_at_t(four_laps):
    out = as_of(four_laps, ts(30), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    assert ts(30) in set(out["knowledge_time_utc"])


def test_rows_only_before_anything_is_known_is_empty(four_laps):
    out = as_of(four_laps, ts(0), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    assert out.empty


def test_none_returns_future_rows(four_laps):
    """The lever Phase 4 pulls: without the gate, rows from after t are visible."""
    out = as_of(four_laps, ts(0), PointInTimeMode.NONE, keys=KEYS)
    assert len(out) == 4


def test_latest_row_per_key_wins():
    """A corrected row (e.g. a lap deleted later) replaces the original once known."""
    revisions = pd.DataFrame(
        {
            "driver": ["VER", "VER"],
            "lap_number": [5, 5],
            "deleted": [False, True],
            "knowledge_time_utc": [ts(10), ts(100)],
        }
    )
    before = as_of(revisions, ts(50), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    after = as_of(revisions, ts(150), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    assert before["deleted"].tolist() == [False]
    assert after["deleted"].tolist() == [True]


def test_input_is_not_mutated(four_laps):
    copy = four_laps.copy()
    as_of(four_laps, ts(25), PointInTimeMode.ROWS_ONLY, keys=KEYS)
    pd.testing.assert_frame_equal(four_laps, copy)


@pytest.mark.parametrize("t", [pd.Timestamp("2024-08-25 13:00:25"), "2024-08-25"])
def test_naive_or_non_timestamp_t_raises(four_laps, t):
    with pytest.raises(TypeError):
        as_of(four_laps, t, PointInTimeMode.ROWS_ONLY, keys=KEYS)


def test_rows_and_fits_is_not_implemented(four_laps):
    with pytest.raises(NotImplementedError):
        as_of(four_laps, ts(25), PointInTimeMode.ROWS_AND_FITS, keys=KEYS)
