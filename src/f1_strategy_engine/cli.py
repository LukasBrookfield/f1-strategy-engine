"""Command-line interface: one entry point, one subcommand per pipeline stage.

Installed as the `f1se` console script via `[project.scripts]` in pyproject.toml.

Every handler returns an exit code, and `main` returns it unchanged: the return
value of a console-script entry point *is* the process exit status, which is
what make, CI and any shell wrapper read to decide whether a backfill worked.
"""

import argparse
import logging
import sys

import pandas as pd

from f1_strategy_engine.constants import PointInTimeMode, Session

# Heavy dependencies (fastf1, scikit-learn, the pipeline) are imported inside
# the handler that needs them, so `f1se --help` and argument errors stay fast.

log = logging.getLogger(__name__)

INGEST_SESSION = Session.R
INGEST_TABLES = ("laps", "weather")


def get_event_schedule_rounds(season: int, include_testing: bool = False) -> list[int]:
    """Round numbers for a season, in calendar order."""
    import fastf1

    schedule = fastf1.get_event_schedule(year=season, include_testing=include_testing)
    return schedule["RoundNumber"].to_list()


def _ingest(args: argparse.Namespace) -> int:
    """Backfill sessions into the raw layer, one parquet file per session table."""
    from f1_strategy_engine.config import get_config
    from f1_strategy_engine.ingest.sources.fastf1_archive import (
        enable_cache,
        load_session,
    )
    from f1_strategy_engine.ingest.writer import session_file_path, write_session

    config = get_config()
    enable_cache()

    seasons = [args.season] if args.season is not None else list(config.train_seasons)

    written = skipped = failed = 0

    for season in seasons:
        rounds = (
            [args.round]
            if args.round is not None
            else get_event_schedule_rounds(season)
        )
        log.info("season %d: %d round(s) to consider", season, len(rounds))

        for round_number in rounds:
            label = f"{season} round {round_number} {INGEST_SESSION}"

            all_exist = all(
                session_file_path(table, season, round_number, INGEST_SESSION).exists()
                for table in INGEST_TABLES
            )

            if not args.force and all_exist:
                skipped += len(INGEST_TABLES)
                log.info("%s: already on disk, skipped", label)
                continue

            try:
                tables = load_session(season, round_number, INGEST_SESSION)
                for table, df in tables.items():
                    file_path = write_session(
                        df, table, season, round_number, INGEST_SESSION, args.force
                    )
                    if file_path is None:
                        skipped += 1
                        log.info("%s %s: already on disk, skipped", label, table)
                    else:
                        written += 1
                        log.info(
                            "%s %s: wrote %d rows to %s",
                            label,
                            table,
                            len(df),
                            file_path,
                        )
            except Exception:
                failed += 1
                log.exception("%s: failed, continuing", label)

    log.info(
        "ingest summary: %d written, %d skipped, %d failed", written, skipped, failed
    )
    return 1 if failed else 0


def _train(args: argparse.Namespace) -> int:
    """Fit every model on the training races, print and log its held-out scores.

    The full results, residual plot included, live in
    notebooks/04_baseline_results.ipynb.
    """
    from f1_strategy_engine.config import get_config
    from f1_strategy_engine.evaluation.report import train_and_score
    from f1_strategy_engine.evaluation.tracking import log_run
    from f1_strategy_engine.models.baselines import PerCompoundSlopeModel

    pit_mode = get_config().pit_mode if args.pit_mode is None else args.pit_mode
    run = train_and_score(pd.Timestamp.now(tz="UTC"), pit_mode)
    log.info(
        "split: %d train laps (rounds %s), %d test laps (rounds %s)",
        len(run.train),
        sorted(run.train["round"].unique().tolist()),
        len(run.test),
        sorted(run.test["round"].unique().tolist()),
    )

    for name, model in run.models.items():
        if isinstance(model, PerCompoundSlopeModel):
            log.info("%s degradation slopes (s/lap):\n%s", name, model.slopes_.round(3))

    print(run.results.round(3).to_string())

    path = log_run(
        run.results, get_config().results_dir / "runs.csv", pit_mode=pit_mode
    )
    log.info("appended this run to %s", path)
    return 0


def _leakage_report(args: argparse.Namespace) -> int:
    """Run the forecasts under both point-in-time modes and print the gap."""
    from f1_strategy_engine.evaluation.leakage import run_leakage

    report = run_leakage(pd.Timestamp.now(tz="UTC"))
    for title, table in [
        ("1. Gate off (NONE) vs on (ROWS_ONLY)", report.overall),
        ("2. Forecasts only the leaky arm can make, by laps ahead", report.by_horizon),
        ("3. Knowing deleted laps in advance (gate on)", report.deletions),
    ]:
        print(f"\n{title}\n{table.round(3).to_string()}")
    return 0


CAVEAT = (
    "NOTE: deterministic, single-car projection in fuel-corrected time. "
    "No safety cars, traffic, rivals or tyre cliff."
)


def _find_lap(laps: pd.DataFrame, args: argparse.Namespace) -> pd.Series | None:
    """The raw row for the requested driver and lap, or None after printing why."""
    race = f"{args.season} R{args.round}"
    if laps.empty:
        _error(f"No raw data for {race}. Run: make ingest SEASON={args.season}")
        return None

    drivers = laps[laps["driver"] == args.driver]
    if drivers.empty:
        known = ", ".join(sorted(laps["driver"].unique()))
        _error(f"Driver {args.driver} not in {race}. Drivers: {known}")
        return None

    this_lap = drivers[drivers["lap_number"] == args.lap]
    if this_lap.empty:
        first, last = drivers["lap_number"].min(), drivers["lap_number"].max()
        _error(f"{args.driver} has no lap {args.lap} in {race} (laps {first}-{last}).")
        return None
    return this_lap.iloc[0]


def _error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _recommend(args: argparse.Namespace) -> int:
    """Print the best one-stop strategies for a driver after a given lap.

    Exit codes: 0 recommendation printed, 1 no recommendation possible for this
    race state, 2 bad input (unknown race, driver or lap).
    """
    from f1_strategy_engine.evaluation.splits import race_split
    from f1_strategy_engine.features.build import build_features, build_modelling_table
    from f1_strategy_engine.ingest.reader import read_raw
    from f1_strategy_engine.serving.recommend import current_stint
    from f1_strategy_engine.serving.uncertainty import (
        bootstrap_confidence,
        fit_parameters,
        rank,
    )

    laps = read_raw("laps", [args.season], [args.round])
    weather = read_raw("weather", [args.season], [args.round])
    this_lap = _find_lap(laps, args)
    if this_lap is None:
        return 2

    laps_left = int(this_lap["scheduled_laps"]) - args.lap
    if laps_left <= 0:
        print(f"Lap {args.lap} is the last lap: there is nothing left to decide.")
        return 1

    now = pd.Timestamp.now(tz="UTC")
    train, _ = race_split(build_modelling_table(now, PointInTimeMode.ROWS_ONLY))

    # Only what was known when the driver finished this lap
    t = this_lap["knowledge_time_utc"]
    known = build_features(laps, weather, t, PointInTimeMode.ROWS_ONLY)
    state = current_stint(known, args.driver, args.lap)
    params = fit_parameters(train, state["circuit"])

    compound = state["compound"]
    print(
        f"Race: {args.season} R{args.round} {state['circuit']} · "
        f"Driver {args.driver} · Lap {args.lap} of {args.lap + laps_left} · "
        f"On {compound}, stint lap {state['stint_lap']}"
    )
    if compound not in params.model.slopes_.index:
        print(
            f"No recommendation on {compound} tyres: the degradation model is "
            "fitted on slicks only (SOFT, MEDIUM, HARD)."
        )
        return 1

    print(
        f"Degradation: {compound} {params.model.slopes_[compound]:.3f} s/lap · "
        f"pit loss {params.pit_loss:.1f} s\n"
    )

    if pd.isna(state["baseline"]):
        print("No stint baseline yet (too few clean laps on these tyres).")
        return 1

    options = rank(state, args.lap, laps_left, params)
    if options.empty:
        print("No one-stop strategy fits within the stint lengths seen in training.")
        return 1

    for strategy, total in options.head(5).itertuples(index=False):
        print(f"  {strategy:<24} projected remaining time {total:8.1f} s")

    best = options.iloc[0]
    if len(options) == 1:
        print(f"\nOnly one legal strategy left: {best['strategy']}.")
        print(CAVEAT)
        return 0

    runner_up = options.iloc[1]
    margin = runner_up["total"] - best["total"]
    head_to_head = f"{best['strategy']} vs {runner_up['strategy']}"
    if args.resamples == 0:
        print(f"\nBest: {head_to_head}, {margin:.1f} s apart (no uncertainty run).")
        print(CAVEAT)
        return 0

    n_races = train[["season", "round"]].drop_duplicates().shape[0]
    confidence = bootstrap_confidence(
        train,
        state,
        args.lap,
        laps_left,
        best["strategy"],
        runner_up["strategy"],
        args.resamples,
        args.seed,
    )
    verdict = (
        f"Too close to call: {head_to_head}"
        if confidence.too_close
        else f"Recommendation: {best['strategy']}, ahead of {runner_up['strategy']}"
    )
    print(f"\n{verdict} by {margin:.1f} s.")
    print(
        f"  Over {confidence.resamples} resamples of the {n_races} training races: "
        f"ahead in {confidence.beats_runner_up:.0%}, "
        f"margin 90% interval {confidence.margin_low:+.1f} to "
        f"{confidence.margin_high:+.1f} s, best of all options in "
        f"{confidence.best_overall:.0%}."
    )
    if confidence.both_legal < 1:
        print(
            f"  Both strategies fit the resampled stint limits in "
            f"{confidence.both_legal:.0%} of resamples; an illegal best counts as "
            "a loss, and the interval uses only resamples where both are legal."
        )
    print(CAVEAT)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f1se",
        description="F1 tyre-degradation models and pit-strategy engine.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Log at DEBUG instead of INFO."
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    ingest = subparsers.add_parser(
        "ingest", help="Fetch FastF1 sessions into the raw (bronze) layer."
    )
    ingest.add_argument(
        "--season",
        type=int,
        help="Season to ingest. Defaults to every season in config.train_seasons.",
    )
    ingest.add_argument(
        "--round",
        type=int,
        help="Single round. Defaults to the full schedule of each selected season.",
    )
    ingest.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch and overwrite sessions already present in the raw layer.",
    )
    ingest.set_defaults(func=_ingest)

    train = subparsers.add_parser(
        "train", help="Fit degradation models and score them on held-out races."
    )
    train.add_argument(
        "--pit-mode",
        type=PointInTimeMode,
        choices=list(PointInTimeMode),
        help="Point-in-time gate for the features. Defaults to config.pit_mode.",
    )
    train.set_defaults(func=_train)

    recommend_parser = subparsers.add_parser(
        "recommend", help="Recommend a pit lap for a driver at a given lap."
    )
    recommend_parser.add_argument("--season", type=int, required=True)
    recommend_parser.add_argument("--round", type=int, required=True)
    recommend_parser.add_argument("--driver", required=True, help="e.g. VER")
    recommend_parser.add_argument("--lap", type=int, required=True)
    recommend_parser.add_argument(
        "--resamples",
        type=int,
        default=200,
        help="Bootstrap resamples of the training races for the confidence "
        "estimate (default 200, ~15 s). 0 skips it.",
    )
    recommend_parser.add_argument(
        "--seed", type=int, default=0, help="Seed for the bootstrap (default 0)."
    )
    recommend_parser.set_defaults(func=_recommend)

    leakage_report = subparsers.add_parser(
        "leakage-report", help="Measure how much leakage inflates held-out error."
    )
    leakage_report.set_defaults(func=_leakage_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the chosen subcommand. Returns an exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
    )

    from f1_strategy_engine.ingest.reader import RawDataMissingError

    try:
        return args.func(args)
    except RawDataMissingError as error:
        _error(str(error))
        return 2
