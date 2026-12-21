"""`f1se recommend` on the fixture race, with the data loaders monkeypatched.

The real command reads data/raw/, which CI doesn't have. Here both loaders
return the fixture race (2024 R15 Zandvoort, 72 laps), so the training table is
that one race: enough to exercise every branch, not to judge the advice.
"""

import dataclasses

import pandas as pd
import pytest

from f1_strategy_engine import cli
from f1_strategy_engine.config import get_config
from f1_strategy_engine.constants import PointInTimeMode, Session
from f1_strategy_engine.features import build
from f1_strategy_engine.features.build import build_features
from f1_strategy_engine.ingest import reader
from f1_strategy_engine.ingest.writer import write_session

NOW = pd.Timestamp("2030-01-01", tz="UTC")


@pytest.fixture
def race(monkeypatch, fixture_laps, fixture_weather):
    """Route the CLI's loaders to the fixture. Returns a dict the test can edit."""
    data = {"laps": fixture_laps.copy(), "weather": fixture_weather.copy()}

    def read_raw(table, seasons=None, rounds=None, raw_dir=None):
        return data[table]

    def build_modelling_table(t, mode, *args, **kwargs):
        return build_features(fixture_laps, fixture_weather, NOW, mode)

    # The CLI imports these inside the handler, so patch them where they live
    monkeypatch.setattr(reader, "read_raw", read_raw)
    monkeypatch.setattr(build, "build_modelling_table", build_modelling_table)
    return data


def recommend(driver: str, lap: int, resamples: int = 5) -> int:
    args = (
        f"recommend --season 2024 --round 15 --driver {driver} --lap {lap} "
        f"--resamples {resamples}"
    )
    return cli.main(args.split())


def test_normal_recommendation(race, capsys):
    assert recommend("NOR", 40) == 0
    out = capsys.readouterr().out
    assert "Recommendation" in out or "Too close to call" in out
    assert "Over 5 resamples of the 1 training races" in out
    assert cli.CAVEAT in out


def test_resamples_zero_skips_the_bootstrap(race, capsys):
    assert recommend("NOR", 40, resamples=0) == 0
    assert "no uncertainty run" in capsys.readouterr().out


def test_unknown_driver_exits_2(race, capsys):
    assert recommend("XYZ", 10) == 2
    assert "Driver XYZ not in" in capsys.readouterr().err


def test_unknown_lap_exits_2(race, capsys):
    assert recommend("NOR", 99) == 2
    assert "no lap 99" in capsys.readouterr().err


def test_race_not_ingested_exits_2(race, capsys):
    race["laps"] = race["laps"].iloc[0:0]
    assert recommend("NOR", 10) == 2
    assert "make ingest" in capsys.readouterr().err


def test_last_lap_has_nothing_to_decide(race, capsys):
    assert recommend("NOR", 72) == 1
    assert "nothing left to decide" in capsys.readouterr().out


def test_one_lap_left_reports_the_only_strategy(race, capsys):
    assert recommend("NOR", 71) == 0
    out = capsys.readouterr().out
    assert "Only one legal strategy left" in out
    assert "ahead of" not in out


def test_intermediates_get_no_recommendation(race, capsys):
    laps = race["laps"]
    laps.loc[laps["driver"] == "NOR", "compound"] = "INTERMEDIATE"
    assert recommend("NOR", 40) == 1
    assert "fitted on slicks only" in capsys.readouterr().out


def test_stint_without_a_baseline_yet(race, capsys):
    """On the out-lap of a new stint no clean laps exist yet: refuse, by design."""
    nor = race["laps"][race["laps"]["driver"] == "NOR"]
    out_lap = nor.loc[nor["stint"] == nor["stint"].max(), "lap_number"].min()
    assert recommend("NOR", int(out_lap)) == 1
    assert "No stint baseline yet" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "train",
        "leakage-report",
        "recommend --season 2025 --round 14 --driver NOR --lap 44",
    ],
)
def test_fresh_clone_without_data_says_what_to_run(
    monkeypatch, tmp_path, capsys, command
):
    empty = dataclasses.replace(get_config(), raw_dir=tmp_path)
    monkeypatch.setattr(reader, "get_config", lambda: empty)
    assert cli.main(command.split()) == 2
    assert "make ingest" in capsys.readouterr().err


def test_season_not_ingested_says_what_to_run(fixture_laps, tmp_path):
    write_session(fixture_laps, "laps", 2024, 15, Session.R, raw_dir=tmp_path)
    with pytest.raises(reader.RawDataMissingError, match="SEASON=2023"):
        build.build_modelling_table(
            NOW, PointInTimeMode.ROWS_ONLY, seasons=[2023], raw_dir=tmp_path
        )
