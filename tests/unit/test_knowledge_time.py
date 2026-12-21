import pandas as pd
from helpers import ts

from f1_strategy_engine.ingest.knowledge_time import (
    FEED_LATENCY,
    LAP_RULE,
    lap_knowledge_time,
    weather_knowledge_time,
)
from f1_strategy_engine.ingest.schema import KNOWLEDGE_TIME_DTYPE


def test_lap_known_two_seconds_after_it_ends():
    event = pd.Series([ts(0), ts(90.5)])
    expected = pd.Series([ts(2), ts(92.5)]).astype(KNOWLEDGE_TIME_DTYPE)
    pd.testing.assert_series_equal(lap_knowledge_time(event), expected)


def test_weather_uses_the_same_latency():
    event = pd.Series([ts(60)])
    assert weather_knowledge_time(event).iloc[0] == ts(60) + FEED_LATENCY


def test_output_dtype_is_utc_microseconds():
    event = pd.Series([ts(0)]).astype("datetime64[ns, UTC]")
    assert str(lap_knowledge_time(event).dtype) == KNOWLEDGE_TIME_DTYPE


def test_rule_label_matches_the_latency():
    assert LAP_RULE == f"lap_complete+{FEED_LATENCY.total_seconds():g}s"
