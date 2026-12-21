import pandas as pd

from f1_strategy_engine.constants import PointInTimeMode
from f1_strategy_engine.evaluation.diagnostics import (
    per_circuit_slopes,
    slope_variants,
    wet_rounds,
)
from f1_strategy_engine.features.build import build_features

NOW = pd.Timestamp("2030-01-01", tz="UTC")


def test_diagnostics_run_on_the_fixture(fixture_laps, fixture_weather):
    table = build_features(
        fixture_laps, fixture_weather, NOW, PointInTimeMode.ROWS_ONLY
    )
    slopes = per_circuit_slopes(table)
    assert list(slopes.index) == ["Zandvoort"]

    variants = slope_variants(table, table, exclude_rounds=[])
    assert len(variants) == 4
    assert (variants["held-out RMSE"] > 0).all()


def test_wet_rounds():
    weather = pd.DataFrame(
        {"round": [1, 1, 2, 3], "rainfall": [False, True, False, None]}
    )
    assert wet_rounds(weather) == [1]
