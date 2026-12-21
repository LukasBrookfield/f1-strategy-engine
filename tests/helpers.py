"""Small helpers for building hand-made test frames. Importable because
pyproject.toml puts tests/ on pytest's pythonpath."""

import pandas as pd

ORIGIN = pd.Timestamp("2024-08-25 13:00:00", tz="UTC")


def ts(seconds: float) -> pd.Timestamp:
    """A tz-aware UTC timestamp `seconds` after a fixed origin. Keeps tests readable."""
    return ORIGIN + pd.Timedelta(seconds=seconds)


def make_laps(lap_times: list[float | None], **overrides) -> pd.DataFrame:
    """One driver's raw laps, one stint, laps 2.. so lap 1 doesn't get excluded.

    Every lap is clean (accurate, not deleted, green flag) unless overridden;
    `overrides` are column values (scalars or lists).
    """
    n = len(lap_times)
    laps = pd.DataFrame(
        {
            "season": 2024,
            "round": 15,
            "session": "R",
            "driver": "VER",
            "lap_number": range(2, n + 2),
            "stint": 1,
            "compound": "MEDIUM",
            "tyre_life": range(2, n + 2),
            "circuit": "Zandvoort",
            "scheduled_laps": 72,
            "lap_time_s": lap_times,
            "pit_in_time_utc": pd.NaT,
            "pit_out_time_utc": pd.NaT,
            "track_status": "1",
            "is_accurate": True,
            "deleted": False,
            "fastf1_generated": False,
        }
    )
    laps["knowledge_time_utc"] = [ts(90 * i) for i in range(1, n + 1)]
    laps["event_time_utc"] = laps["knowledge_time_utc"] - pd.Timedelta(seconds=2)
    for column, value in overrides.items():
        laps[column] = value
    return laps
