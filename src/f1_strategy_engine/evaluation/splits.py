import pandas as pd


def race_split(
    df: pd.DataFrame,
    last_train_round: int = 18,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one season by whole race, in time order.

    Raises on a table with several seasons: round numbers repeat across seasons,
    so a round cut would mix, say, 2024 R20 into train with 2025 R5.
    """
    seasons = df["season"].unique()
    if len(seasons) > 1:
        raise ValueError(f"race_split takes one season, got {sorted(seasons)}")
    is_train = df["round"] <= last_train_round
    train, test = df[is_train], df[~is_train]
    return train, test
