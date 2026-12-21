import pandas as pd
import pytest

from f1_strategy_engine.evaluation.splits import race_split


def _table():
    return pd.DataFrame(
        {"season": 2024, "round": [1, 1, 18, 19, 19, 24], "lap_time_s": range(6)}
    )


def test_split_is_by_whole_race_and_in_time_order():
    train, test = race_split(_table())
    assert train["round"].max() == 18
    assert test["round"].min() == 19


def test_no_race_is_in_both_sets():
    train, test = race_split(_table())
    assert set(train["round"]).isdisjoint(test["round"])
    assert len(train) + len(test) == len(_table())


def test_cut_point_is_configurable():
    train, test = race_split(_table(), last_train_round=1)
    assert set(train["round"]) == {1}
    assert set(test["round"]) == {18, 19, 24}


def test_two_seasons_raise():
    table = pd.concat([_table(), _table().assign(season=2025)])
    with pytest.raises(ValueError, match="one season"):
        race_split(table)
