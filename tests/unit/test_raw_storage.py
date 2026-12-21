"""The writer and reader: schema enforced at write time, atomic, skip-if-exists."""

import pandas as pd
import pytest

from f1_strategy_engine.constants import Session
from f1_strategy_engine.ingest.reader import read_raw
from f1_strategy_engine.ingest.writer import (
    TEMP_FILE_NAME,
    session_file_path,
    write_session,
)

SEASON, ROUND = 2024, 15


def _write(df, raw_dir, force=False):
    return write_session(df, "laps", SEASON, ROUND, Session.R, force, raw_dir)


def test_path_is_hive_partitioned(tmp_path):
    path = session_file_path("laps", SEASON, ROUND, Session.R, tmp_path)
    assert path == tmp_path / "laps/season=2024/round=15/session=R/data.parquet"


def test_round_trip_preserves_rows_and_dtypes(fixture_laps, tmp_path):
    _write(fixture_laps, tmp_path)
    back = read_raw("laps", [SEASON], [ROUND], tmp_path)
    assert len(back) == len(fixture_laps)
    assert str(back["knowledge_time_utc"].dtype) == "datetime64[us, UTC]"
    # The reader must not add partition columns as categoricals
    assert back["season"].dtype == fixture_laps["season"].dtype


def test_existing_file_is_skipped_unless_forced(fixture_laps, tmp_path):
    first = _write(fixture_laps, tmp_path)
    assert _write(fixture_laps.head(1), tmp_path) is None
    assert len(pd.read_parquet(first)) == len(fixture_laps)

    assert _write(fixture_laps.head(1), tmp_path, force=True) == first
    assert len(pd.read_parquet(first)) == 1


def test_no_temp_file_is_left_behind(fixture_laps, tmp_path):
    path = _write(fixture_laps, tmp_path)
    assert not (path.parent / TEMP_FILE_NAME).exists()


def test_extra_column_raises(fixture_laps, tmp_path):
    with pytest.raises(ValueError, match="not in schema"):
        _write(fixture_laps.assign(surprise=1), tmp_path)


def test_missing_column_raises(fixture_laps, tmp_path):
    with pytest.raises(KeyError):
        _write(fixture_laps.drop(columns="compound"), tmp_path)


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: pyarrow casts naive timestamps to UTC instead of raising",
)
def test_naive_timestamp_raises(fixture_laps, tmp_path):
    naive = fixture_laps.assign(
        knowledge_time_utc=fixture_laps["knowledge_time_utc"].dt.tz_localize(None)
    )
    with pytest.raises((TypeError, ValueError)):
        _write(naive, tmp_path)


def test_null_in_non_nullable_column_raises(fixture_laps, tmp_path):
    broken = fixture_laps.copy()
    broken.loc[0, "driver"] = None
    with pytest.raises(ValueError, match="null"):
        _write(broken, tmp_path)
