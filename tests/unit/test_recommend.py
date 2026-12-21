"""Candidate generation and ranking in the recommender."""

import pandas as pd
import pytest

from f1_strategy_engine.models.baselines import PerCompoundSlopeModel
from f1_strategy_engine.serving.recommend import recommend

STAY_OUT = "Stay out to the end"


@pytest.fixture
def model() -> PerCompoundSlopeModel:
    """A fitted-looking model with hand-set parameters."""
    m = PerCompoundSlopeModel()
    m.slopes_ = pd.Series({"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03})
    m.intercepts_ = pd.Series({"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0})
    return m


MAX_STINT = pd.Series({"SOFT": 20, "MEDIUM": 30, "HARD": 40})
OFFSETS = pd.Series({("MEDIUM", "HARD"): 0.3, ("MEDIUM", "SOFT"): -0.5})


def _state(compounds_used, stint_lap=10, compound="MEDIUM"):
    return {
        "compound": compound,
        "stint_lap": stint_lap,
        "baseline": 80.0,
        "circuit": "Zandvoort",
        "compounds_used": set(compounds_used),
    }


def _run(model, state, laps_left=20, lap=30):
    return recommend(state, lap, laps_left, model, 22.0, OFFSETS, MAX_STINT)


def test_cannot_stay_out_on_one_dry_compound(model):
    options = _run(model, _state({"MEDIUM"}))
    assert STAY_OUT not in options["strategy"].tolist()


def test_can_stay_out_after_two_dry_compounds(model):
    options = _run(model, _state({"MEDIUM", "HARD"}))
    assert STAY_OUT in options["strategy"].tolist()


def test_options_are_sorted_best_first(model):
    options = _run(model, _state({"MEDIUM"}))
    assert options["total"].is_monotonic_increasing


def test_box_labels_use_race_lap_numbers(model):
    options = _run(model, _state({"MEDIUM"}), lap=30)
    assert "Box lap 31 -> HARD" in options["strategy"].tolist()


def test_never_extrapolates_past_the_longest_stint(model):
    # Already on stint lap 28 of a 30-lap max MEDIUM: can pit by lap +2 at most
    options = _run(model, _state({"MEDIUM"}, stint_lap=28), laps_left=25, lap=30)
    box_laps = options["strategy"].str.extract(r"Box lap (\d+)")[0].dropna()
    assert box_laps.astype(int).max() <= 32
    # And a new SOFT can't be asked to last 24 laps when the max is 20
    assert not options["strategy"].str.endswith("SOFT").any()


def test_one_lap_left_yields_at_most_staying_out(model):
    """No room to pit with one lap left: no runner-up exists (audit H1)."""
    options = _run(model, _state({"MEDIUM", "HARD"}), laps_left=1)
    assert options["strategy"].tolist() == [STAY_OUT]
