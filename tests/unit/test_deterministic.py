"""The race projector, with a linear delta so every total can be done by hand."""

import pytest

from f1_strategy_engine.simulation.deterministic import stint_time, strategy_time


def delta(compound: str, stint_lap: int) -> float:
    """0.1 s/lap on MEDIUM, 0.2 s/lap on SOFT, no intercept."""
    return {"MEDIUM": 0.1, "SOFT": 0.2}[compound] * stint_lap


def test_stint_time_by_hand():
    # stint laps 3 and 4: (80 + 0.3) + (80 + 0.4)
    assert stint_time(80.0, delta, "MEDIUM", 3, 2) == pytest.approx(160.7)


def test_zero_laps_cost_nothing():
    assert stint_time(80.0, delta, "MEDIUM", 1, 0) == 0


def test_staying_out_continues_from_the_next_stint_lap():
    # after stint lap 10, 2 laps left: stint laps 11, 12
    total = strategy_time(delta, 80.0, "MEDIUM", 10, 2, None)
    assert total == pytest.approx(80 + 1.1 + 80 + 1.2)


def test_one_stop_by_hand():
    # After stint lap 10 with 4 laps left: 1 more MEDIUM lap (the in-lap, stint
    # lap 11), pit loss 20 s, then 3 SOFT laps from stint lap 1 on baseline 79.
    total = strategy_time(delta, 80.0, "MEDIUM", 10, 4, 1, "SOFT", 79.0, 20.0)
    before = 80 + 1.1
    after = (79 + 0.2) + (79 + 0.4) + (79 + 0.6)
    assert total == pytest.approx(before + 20.0 + after)


def test_pit_loss_shifts_the_total_one_for_one():
    cheap = strategy_time(delta, 80.0, "MEDIUM", 5, 10, 3, "SOFT", 80.0, 18.0)
    dear = strategy_time(delta, 80.0, "MEDIUM", 5, 10, 3, "SOFT", 80.0, 25.0)
    assert dear - cheap == pytest.approx(7.0)


def test_stopping_beats_staying_out_when_degradation_is_steep():
    """Sanity: with 1 s/lap degradation and a 20 s stop, 30 laps left, box."""

    def steep(compound, stint_lap):
        return 1.0 * stint_lap

    stay = strategy_time(steep, 80.0, "MEDIUM", 20, 30, None)
    box = strategy_time(steep, 80.0, "MEDIUM", 20, 30, 1, "MEDIUM", 80.0, 20.0)
    assert box < stay
