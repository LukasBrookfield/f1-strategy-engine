"""Bootstrap confidence for a recommendation: resampling and the summary."""

import numpy as np
import pandas as pd
import pytest

from f1_strategy_engine.serving.uncertainty import (
    CONFIDENT_SHARE,
    resample_races,
    summarise,
)


def _options(**totals: float) -> pd.DataFrame:
    rows = sorted(totals.items(), key=lambda item: item[1])
    return pd.DataFrame(rows, columns=["strategy", "total"])


def test_resample_keeps_the_race_count_and_relabels_copies():
    train = pd.DataFrame(
        {"season": 2024, "round": [1, 1, 2, 3], "lap_time_s": [80, 81, 82, 83]}
    )
    resampled = resample_races(train, np.random.default_rng(0))
    assert resampled["round"].nunique() == 3  # one label per draw, copies included
    assert set(resampled["lap_time_s"]) <= set(train["lap_time_s"])


def test_always_ahead_is_confident():
    resampled = [_options(A=100.0, B=105.0), _options(A=100.0, B=101.0)]
    confidence = summarise(resampled, "A", "B")
    assert confidence.beats_runner_up == 1.0
    assert confidence.best_overall == 1.0
    assert confidence.both_legal == 1.0
    assert not confidence.too_close


def test_split_verdict_is_too_close():
    resampled = [_options(A=100.0, B=105.0), _options(A=103.0, B=101.0)]
    confidence = summarise(resampled, "A", "B")
    assert confidence.beats_runner_up == 0.5 < CONFIDENT_SHARE
    assert confidence.too_close
    assert confidence.margin_low < 0 < confidence.margin_high


def test_illegal_best_counts_as_a_loss_and_is_left_out_of_the_interval():
    resampled = [_options(A=100.0, B=102.0), _options(B=101.0)]
    confidence = summarise(resampled, "A", "B")
    assert confidence.beats_runner_up == 0.5
    assert confidence.both_legal == 0.5
    assert confidence.margin_low == pytest.approx(2.0)
    assert confidence.margin_high == pytest.approx(2.0)


def test_illegal_runner_up_counts_as_a_win():
    confidence = summarise([_options(A=100.0)], "A", "B")
    assert confidence.beats_runner_up == 1.0
