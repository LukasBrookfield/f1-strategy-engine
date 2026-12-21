"""The committed fixture race obeys the raw-layer contract.

CI can't see data/raw/, so the guarantee for the full dataset is the schema
check `writer.py` runs at write time. These tests check the same contract on a
copy of one real race.
"""

import pyarrow as pa
import pytest

from f1_strategy_engine.constants import LAP_KEYS
from f1_strategy_engine.ingest.schema import LAPS_SCHEMA, WEATHER_SCHEMA


@pytest.mark.parametrize(
    ("frame", "schema"),
    [("fixture_laps", LAPS_SCHEMA), ("fixture_weather", WEATHER_SCHEMA)],
)
def test_fixture_matches_schema(request, frame, schema):
    df = request.getfixturevalue(frame)
    assert list(df.columns) == schema.names
    pa.Table.from_pandas(df, schema=schema, preserve_index=False)  # raises if not


@pytest.mark.parametrize("frame", ["fixture_laps", "fixture_weather"])
def test_every_utc_column_is_tz_aware_utc(request, frame):
    """Selected by name, not dtype: a column that came back as `object` is caught."""
    df = request.getfixturevalue(frame)
    utc_columns = [c for c in df.columns if c.endswith("_utc")]
    assert utc_columns
    for column in utc_columns:
        assert str(df[column].dtype) == "datetime64[us, UTC]", column


@pytest.mark.parametrize("frame", ["fixture_laps", "fixture_weather"])
def test_knowledge_never_precedes_the_event(request, frame):
    df = request.getfixturevalue(frame)
    assert (df["knowledge_time_utc"] >= df["event_time_utc"]).all()


def test_one_row_per_lap(fixture_laps):
    assert not fixture_laps.duplicated(list(LAP_KEYS)).any()


def test_fixture_is_one_race(fixture_laps):
    assert fixture_laps[["season", "round", "session"]].drop_duplicates().shape[0] == 1
