"""Shared fixtures.

The fixture race is 2024 round 15 (Zandvoort), copied from data/raw by
`make fixture`. It is committed so the whole suite runs offline in CI.
"""

from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixture_laps() -> pd.DataFrame:
    """Raw (bronze) laps of the fixture race, exactly as the writer stored them."""
    return pd.read_parquet(FIXTURES / "laps.parquet")


@pytest.fixture(scope="session")
def fixture_weather() -> pd.DataFrame:
    """Raw (bronze) weather samples of the fixture race."""
    return pd.read_parquet(FIXTURES / "weather.parquet")
