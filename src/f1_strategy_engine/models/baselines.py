from typing import Self

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from f1_strategy_engine.constants import SLICK_COMPOUNDS, STINT_KEYS
from f1_strategy_engine.features.silver import is_representative


def _training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Representative slick laps with a stint baseline: the rows slopes are fit on."""
    representative = is_representative(df, df["fuel_corrected_lap_time"])
    slick = df["compound"].isin(SLICK_COMPOUNDS)
    return df[representative & slick & df["delta_to_stint_baseline"].notna()]


class NoDegradationModel:
    """Flat forecast at the stint's baseline pace, i.e. no degradation."""

    def fit(self, df: pd.DataFrame) -> Self:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df["stint_baseline"].to_numpy(np.float64)


class PerCompoundSlopeModel:
    """Stint baseline plus a per-compound degradation slope.

    Hyperparameters (the defaults are B1 as reported):
        weight_by_stint: give every stint the same total weight instead of every
            lap, so a few very long stints can't dominate the slope.
        max_stint_lap: fit only on stint laps up to this index.
    """

    def __init__(
        self, weight_by_stint: bool = False, max_stint_lap: int | None = None
    ) -> None:
        self.weight_by_stint = weight_by_stint
        self.max_stint_lap = max_stint_lap

    def fit(self, df: pd.DataFrame) -> Self:
        train = _training_rows(df)
        if self.max_stint_lap is not None:
            train = train[train["stint_lap_index"] <= self.max_stint_lap]

        slopes, intercepts = {}, {}
        for c, group in train.groupby("compound", observed=True):
            weight = None
            if self.weight_by_stint:
                laps_in_stint = group.groupby(list(STINT_KEYS))["lap_number"]
                weight = 1 / laps_in_stint.transform("size")
            lr = LinearRegression().fit(
                group[["stint_lap_index"]],
                group["delta_to_stint_baseline"],
                sample_weight=weight,
            )
            slopes[c] = lr.coef_[0]
            intercepts[c] = lr.intercept_

        self.slopes_ = pd.Series(slopes, dtype=np.float64)
        self.intercepts_ = pd.Series(intercepts, dtype=np.float64)
        return self

    def predict_delta(self, compound: str, stint_lap: int) -> float:
        """Seconds slower than the stint baseline on this stint lap of `compound`.

        The single place the fitted formula lives: predict() and the race
        simulator both go through it, so training and serving can't drift apart.
        """
        return self.intercepts_[compound] + self.slopes_[compound] * stint_lap

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Stint baseline + delta. Needs no target column, so it runs on future laps."""
        compound = df["compound"].astype(str)
        delta = (
            compound.map(self.intercepts_)
            + compound.map(self.slopes_) * df["stint_lap_index"]
        )
        return (df["stint_baseline"] + delta).to_numpy(np.float64)
