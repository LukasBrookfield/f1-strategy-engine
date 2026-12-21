import pandas as pd
import pytest

from f1_strategy_engine.features.silver import fuel_correct


def test_hand_computed_correction():
    # 10 laps left x 1.7 kg/lap x 0.03 s/kg = 0.51 s lighter at the end
    corrected = fuel_correct(pd.Series([90.0]), pd.Series([10]), 1.7, 0.03)
    assert corrected.iloc[0] == pytest.approx(89.49)


def test_last_lap_is_unchanged():
    corrected = fuel_correct(pd.Series([88.0]), pd.Series([0]), 1.7, 0.03)
    assert corrected.iloc[0] == 88.0


def test_constant_true_pace_becomes_flat():
    """A car that only gets faster from burning fuel should look flat once corrected."""
    laps_remaining = pd.Series([50, 40, 30, 20, 10])
    raw = 85.0 + laps_remaining * 1.7 * 0.03
    corrected = fuel_correct(raw, laps_remaining, 1.7, 0.03)
    assert corrected.to_numpy() == pytest.approx([85.0] * 5)


def test_missing_lap_time_stays_missing():
    corrected = fuel_correct(pd.Series([None], dtype=float), pd.Series([5]), 1.7, 0.03)
    assert corrected.isna().all()
