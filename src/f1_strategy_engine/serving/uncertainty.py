"""How sure is a recommendation? A bootstrap over the training races.

Every fitted input to the projection (B1's intercepts and slopes, pit loss,
compound offsets, stint limits) is estimated from a handful of races, so each
carries error that the point estimate hides. Resampling the training races
with replacement, refitting everything and re-ranking the strategies shows how
often the recommended strategy would still win.

Per-lap noise mostly cancels between two strategies for the same car, but
parameter error does not, and it grows with the laps left. That's why a fixed
seconds threshold can't decide "too close to call".
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1_strategy_engine.models.baselines import PerCompoundSlopeModel
from f1_strategy_engine.serving.recommend import recommend
from f1_strategy_engine.simulation.parameters import (
    compound_offsets,
    max_stint_laps,
    pit_loss_by_circuit,
    pit_stops,
)

RACE_KEY = ["season", "round"]

# A recommendation is made only if it beats the runner-up in this share of resamples
CONFIDENT_SHARE = 0.8
MARGIN_INTERVAL = (0.05, 0.95)


@dataclass(frozen=True)
class RaceParameters:
    """Everything the projection needs that is fitted from training races."""

    model: PerCompoundSlopeModel
    pit_loss: float
    offsets: pd.Series
    max_stint: pd.Series


def fit_parameters(train: pd.DataFrame, circuit: str) -> RaceParameters:
    """Fit the model and race parameters. Unseen circuit: the median pit loss."""
    stops = pit_stops(train)
    pit_loss = pit_loss_by_circuit(stops).get(circuit, stops["loss"].median())
    return RaceParameters(
        model=PerCompoundSlopeModel().fit(train),
        pit_loss=float(pit_loss),
        offsets=compound_offsets(train),
        max_stint=max_stint_laps(train),
    )


def rank(state: dict, lap: int, laps_left: int, params: RaceParameters) -> pd.DataFrame:
    """Every legal strategy, best first, under one set of fitted parameters."""
    return recommend(
        state,
        lap,
        laps_left,
        params.model,
        params.pit_loss,
        params.offsets,
        params.max_stint,
    )


def resample_races(train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Draw as many races as there are, with replacement.

    A race drawn twice gets a new round number for its copy, so per-race and
    per-stint groupings treat the copies as different races.
    """
    races = list(train.groupby(RACE_KEY, sort=True))
    picks = rng.integers(0, len(races), size=len(races))
    copies = [races[i][1].assign(round=k) for k, i in enumerate(picks)]
    return pd.concat(copies, ignore_index=True)


@dataclass(frozen=True)
class Confidence:
    resamples: int
    beats_runner_up: float  # share of resamples where best < runner-up
    best_overall: float  # share of resamples where best ranks first
    both_legal: float  # share where both strategies fit that resample's stint limits
    margin_low: float  # interval of runner-up minus best total, seconds
    margin_high: float

    @property
    def too_close(self) -> bool:
        return self.beats_runner_up < CONFIDENT_SHARE


def summarise(resampled: list[pd.DataFrame], best: str, runner_up: str) -> Confidence:
    """Confidence in `best` over `runner_up` from ranked options per resample.

    A strategy that is illegal in a resample (e.g. past that resample's stint
    limit) can't win it: a missing best counts as a loss, a missing runner-up
    as a win. The margin interval uses resamples where both are legal.
    """
    wins, firsts, margins = [], [], []
    for options in resampled:
        totals = options.set_index("strategy")["total"]
        best_total = totals.get(best, np.inf)
        runner_total = totals.get(runner_up, np.inf)
        wins.append(best_total < runner_total)
        firsts.append(not options.empty and options["strategy"].iloc[0] == best)
        if np.isfinite(best_total) and np.isfinite(runner_total):
            margins.append(runner_total - best_total)

    low, high = np.quantile(margins, MARGIN_INTERVAL) if margins else (np.nan, np.nan)
    return Confidence(
        resamples=len(resampled),
        beats_runner_up=float(np.mean(wins)),
        best_overall=float(np.mean(firsts)),
        both_legal=len(margins) / len(resampled),
        margin_low=float(low),
        margin_high=float(high),
    )


def bootstrap_confidence(
    train: pd.DataFrame,
    state: dict,
    lap: int,
    laps_left: int,
    best: str,
    runner_up: str,
    resamples: int,
    seed: int = 0,
) -> Confidence:
    """Refit on resampled training races and summarise how often `best` wins."""
    rng = np.random.default_rng(seed)
    resampled = []
    for _ in range(resamples):
        params = fit_parameters(resample_races(train, rng), state["circuit"])
        resampled.append(rank(state, lap, laps_left, params))
    return summarise(resampled, best, runner_up)
