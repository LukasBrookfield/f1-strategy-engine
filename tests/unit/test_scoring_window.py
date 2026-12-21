"""Laps inside their stint's baseline window must never be scored (audit C2)."""

import pandas as pd
from helpers import make_laps, ts

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.evaluation.report import after_baseline_window, score_models
from f1_strategy_engine.features.build import build_features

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


def _table(**overrides):
    laps = make_laps([80.0, 80.5, 81.0, 81.2, 81.5, 81.9, 82.0], **overrides)
    return build_features(laps, NO_WEATHER, ts(10**6), PointInTimeMode.NONE)


def test_first_three_clean_laps_are_excluded():
    table = _table()  # laps 2-8, all clean: baseline set by lap 4
    assert after_baseline_window(table).tolist() == [False] * 3 + [True] * 4


def test_window_stretches_past_unrepresentative_laps():
    # Lap 3 deleted: the baseline laps are 2, 4 and 5, so scoring starts at lap 6
    table = _table(deleted=[False, True, False, False, False, False, False])
    assert after_baseline_window(table).tolist() == [False] * 4 + [True] * 3


def test_stint_that_never_gets_a_baseline_is_never_scored():
    table = _table(deleted=[False, False] + [True] * 5)
    assert not after_baseline_window(table).any()


def test_score_models_counts_only_laps_after_the_window():
    table = _table()
    run = score_models(table, table)
    assert run.results.loc[("B1", "ALL"), "n_scored"] == 4
