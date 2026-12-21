"""
The leakage experiment: the same forecasts made under two point-in-time modes.

A decision is made each time the race leader finishes a lap. At that moment we
forecast the rest of every driver's current stint from the stint baseline that
was known then. Only the mode passed to `as_of` differs between the two arms.

A third arm keeps the gate but ignores race control's lap deletions when it
builds baselines. The archive stores each lap's final `deleted` flag, so the
gated arm knows about deletions before they were announced: a leak inside a
row, which a gate that filters rows can't see.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse

from f1_strategy_engine.constants import STINT_KEYS, PointInTimeMode
from f1_strategy_engine.evaluation.report import TARGET, scoring_mask
from f1_strategy_engine.evaluation.splits import race_split
from f1_strategy_engine.features.build import build_features, build_modelling_table
from f1_strategy_engine.ingest.reader import read_raw
from f1_strategy_engine.models.baselines import PerCompoundSlopeModel

OWN_LAPS = "each arm's own laps"
SHARED_LAPS = "shared laps (0 by construction)"

# Laps between the decision and the forecast lap
HORIZON_BINS = (0, 3, 6, 10, 20, np.inf)
HORIZON_LABELS = ("1-3", "4-6", "7-10", "11-20", "21+")


@dataclass(frozen=True)
class LeakageReport:
    overall: pd.DataFrame  # RMSE per arm and the inflation
    by_horizon: pd.DataFrame  # the forecasts only the leaky arm can make
    deletions: pd.DataFrame  # the effect of knowing deletions in advance


def stint_baselines(table: pd.DataFrame) -> pd.Series:
    """The baseline pace of each stint, NaN if it doesn't have one yet."""
    return table.groupby(list(STINT_KEYS))["stint_baseline"].first()


def race_forecasts(
    laps: pd.DataFrame,
    weather: pd.DataFrame,
    mode: PointInTimeMode,
    now: pd.Timestamp,
    ignore_deletions: bool = False,
) -> pd.DataFrame:
    """One row per (decision, later lap of the same stint) in one race.

    With `ignore_deletions`, baselines are built as if no lap were ever deleted.
    The returned `deleted` flags stay real, so every arm is scored on the same laps.
    """
    # What actually happened: the targets, and which lap each driver was on
    full = build_features(laps, weather, now, PointInTimeMode.ROWS_ONLY)
    decision_times = full.groupby("lap_number")["knowledge_time_utc"].min()

    visible = laps.assign(deleted=False) if ignore_deletions else laps

    pairs = []
    for t in decision_times:
        # The only thing that depends on the arm: what the baseline looked like at t
        known = build_features(visible, weather, t, mode)
        baselines = stint_baselines(known)

        so_far = full[full["knowledge_time_utc"] <= t]
        current = so_far.loc[so_far.groupby("driver")["lap_number"].idxmax()]
        current = current[["driver", "stint", "lap_number"]].rename(
            columns={"lap_number": "decision_lap"}
        )

        targets = full.merge(current, on=["driver", "stint"])
        targets = targets[targets["lap_number"] > targets["decision_lap"]]
        # Swap the hindsight baseline for the one known at t. The delta column
        # was computed from the hindsight baseline, so it goes too.
        targets = targets.drop(columns=["stint_baseline", "delta_to_stint_baseline"])
        targets = targets.join(baselines, on=list(STINT_KEYS))
        pairs.append(targets)

    return pd.concat(pairs, ignore_index=True)


def inflation(flattered: float, honest: float) -> float:
    """How much lower the flattered RMSE is, as a % of the honest one."""
    return 100 * (honest - flattered) / honest


def compare_arms(leaky: pd.DataFrame, honest: pd.DataFrame) -> pd.DataFrame:
    """RMSE of the ungated and gated arms, on their own laps and on shared laps.

    Shared laps differ by exactly 0: a baseline is the median of the same first
    clean laps whichever arm computes it. The whole gap is in the extra laps the
    leaky arm believes it can forecast.
    """
    shared = leaky["scored"] & honest["scored"]
    rows = {}
    for label, leaky_mask, honest_mask in [
        (OWN_LAPS, leaky["scored"], honest["scored"]),
        (SHARED_LAPS, shared, shared),
    ]:
        leaky_rmse = _rmse(leaky[leaky_mask])
        honest_rmse = _rmse(honest[honest_mask])
        rows[label] = {
            "n NONE": leaky_mask.sum(),
            "RMSE NONE": leaky_rmse,
            "n ROWS_ONLY": honest_mask.sum(),
            "RMSE ROWS_ONLY": honest_rmse,
            "inflation %": inflation(leaky_rmse, honest_rmse),
        }
    table = pd.DataFrame(rows).T.rename_axis("scored on")
    return table.astype({"n NONE": int, "n ROWS_ONLY": int})


def compare_horizons(leaky: pd.DataFrame, honest: pd.DataFrame) -> pd.DataFrame:
    """Honest forecasts against the leaky-only ones, matched by laps ahead.

    Not a perfect comparison: leaky-only forecasts are made early in a stint.
    """
    laps_ahead = pd.cut(
        leaky["lap_number"] - leaky["decision_lap"],
        bins=list(HORIZON_BINS),
        labels=list(HORIZON_LABELS),
    )
    leaky_only = leaky["scored"] & ~honest["scored"]
    rows = {}
    for label in HORIZON_LABELS:
        in_bin = laps_ahead == label
        extra, base = leaky[leaky_only & in_bin], honest[honest["scored"] & in_bin]
        rows[label] = {
            "n honest": len(base),
            "RMSE honest": _rmse(base),
            "n leaky-only": len(extra),
            "RMSE leaky-only": _rmse(extra),
            "leaky-only better by %": inflation(_rmse(extra), _rmse(base)),
        }
    table = pd.DataFrame(rows).T.rename_axis("laps ahead")
    return table.astype({"n honest": int, "n leaky-only": int})


def compare_deletions(honest: pd.DataFrame, no_deletions: pd.DataFrame) -> pd.DataFrame:
    """The gated arm with and without advance knowledge of deleted laps.

    An upper bound: some deletions were announced before the decision, so
    ignoring all of them is stricter than what was really knowable.
    """
    shared = honest["scored"] & no_deletions["scored"]
    known, ignored = _rmse(honest[shared]), _rmse(no_deletions[shared])
    changed = ~np.isclose(honest["predicted"], no_deletions["predicted"])
    row = {
        "n": shared.sum(),
        "RMSE deletions known": known,
        "RMSE deletions ignored": ignored,
        "inflation % (at most)": inflation(known, ignored),
        "forecasts changed %": 100 * changed[shared].mean(),
    }
    return pd.DataFrame([row], index=["shared laps"])


def _rmse(forecasts: pd.DataFrame) -> float:
    """RMSE of some forecasts, NaN if there are none."""
    if forecasts.empty:
        return np.nan
    return rmse(forecasts[TARGET], forecasts["predicted"])


def run_leakage(now: pd.Timestamp) -> LeakageReport:
    """B1's forecast error under each arm, on the held-out races.

    One model serves every arm: it's trained at `now`, when the gate hides
    nothing, so the arms can only differ in the baseline known at the decision.
    """
    train, test = race_split(build_modelling_table(now, PointInTimeMode.ROWS_ONLY))
    model = PerCompoundSlopeModel().fit(train)

    races = []
    for season, round_number in test[["season", "round"]].drop_duplicates().values:
        laps = read_raw("laps", [season], [round_number])
        races.append((laps, read_raw("weather", [season], [round_number])))

    def forecast(mode: PointInTimeMode, ignore_deletions: bool = False) -> pd.DataFrame:
        arm = pd.concat(
            [race_forecasts(*race, mode, now, ignore_deletions) for race in races],
            ignore_index=True,
        )
        arm["predicted"] = model.predict(arm)
        arm["scored"] = scoring_mask(arm, arm["predicted"].to_numpy())
        return arm

    # Every arm forecasts the same rows in the same order; only baselines differ
    leaky = forecast(PointInTimeMode.NONE)
    honest = forecast(PointInTimeMode.ROWS_ONLY)
    no_deletions = forecast(PointInTimeMode.ROWS_ONLY, ignore_deletions=True)
    return LeakageReport(
        overall=compare_arms(leaky, honest),
        by_horizon=compare_horizons(leaky, honest),
        deletions=compare_deletions(honest, no_deletions),
    )
