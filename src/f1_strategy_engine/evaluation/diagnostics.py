"""Is B1's slope a degradation rate? Diagnostics on the training season only.

Nothing here touches the held-out season: these tables explain the model, they
are not used to choose it.
"""

import pandas as pd
from sklearn.metrics import root_mean_squared_error

from f1_strategy_engine.evaluation.report import (
    TARGET,
    after_baseline_window,
    scoring_mask,
)
from f1_strategy_engine.models.baselines import PerCompoundSlopeModel, _training_rows

MIN_LAPS = 50  # per (circuit, compound) fit, below this the slope is noise


def per_circuit_slopes(train: pd.DataFrame) -> pd.DataFrame:
    """B1 fitted separately on each circuit: slope per (circuit, compound)."""
    rows = _training_rows(train)
    slopes = {}
    for circuit, group in rows.groupby("circuit", observed=True):
        fitted = PerCompoundSlopeModel().fit(group)
        counts = group["compound"].astype(str).value_counts()
        slopes[circuit] = fitted.slopes_[counts[counts >= MIN_LAPS].index]
    return pd.DataFrame(slopes).T.sort_index(axis=1)


def wet_rounds(weather: pd.DataFrame) -> list[int]:
    """Rounds where any weather sample recorded rain. Blunt: one wet sample counts."""
    wet = weather.loc[weather["rainfall"] == True, "round"].unique()  # noqa: E712
    return sorted(int(r) for r in wet)


def slope_variants(
    train: pd.DataFrame, test: pd.DataFrame, exclude_rounds: list[int]
) -> pd.DataFrame:
    """Slopes and held-out RMSE for B1 and the variants meant to 'fix' its slope."""
    variants = {
        "B1 (pooled, as reported)": (PerCompoundSlopeModel(), train),
        "one weight per stint": (PerCompoundSlopeModel(weight_by_stint=True), train),
        "stint laps <= 35 only": (PerCompoundSlopeModel(max_stint_lap=35), train),
        "rain races left out": (
            PerCompoundSlopeModel(),
            train[~train["round"].isin(exclude_rounds)],
        ),
    }
    scored = test[after_baseline_window(test)]
    rows = {}
    for name, (model, data) in variants.items():
        model.fit(data)
        predicted = model.predict(scored)
        mask = scoring_mask(scored, predicted).to_numpy()
        rmse = root_mean_squared_error(scored[TARGET][mask], predicted[mask])
        rows[name] = {
            **model.slopes_.add_prefix("slope ").to_dict(),
            "held-out RMSE": rmse,
        }
    return pd.DataFrame(rows).T
