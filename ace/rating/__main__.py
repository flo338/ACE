"""CLI entrypoint for production credibility ratings.

Unlike ``python -m ace.experiment`` (which serializes run bundles for evaluation),
this stores results directly in the ratings database: a source row, a method row
(created once if missing), and a rating row per source.

Usage
-----
    # run with the inputs listed in the config file
    python -m ace.rating ratings/conf/example.yaml

    # override inputs on the command line
    python -m ace.rating ratings/conf/example.yaml \\
        --inputs https://bild.de https://spiegel.de
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path

from ace.env import REPO_ROOT
from ace.rating.app import Config, run_estimation


def _setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(log_dir / f"run_{ts}.log", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run production credibility estimations."
    )
    parser.add_argument(
        "config", type=Path, help="Path to the estimation YAML config file."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        metavar="URL",
        help="Override the inputs listed in the config file.",
    )
    parser.add_argument(
        "--inputs-csv",
        type=Path,
        metavar="FILE",
        help="CSV file to read inputs from.",
    )
    parser.add_argument(
        "--csv-column",
        metavar="COLUMN",
        help="Name of the CSV column to use (default: source_url).",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.inputs:
        cfg.estimation.inputs = list(args.inputs)
        cfg.estimation.inputs_csv = None
    elif args.inputs_csv:
        cfg.estimation.inputs_csv = str(args.inputs_csv)
        cfg.estimation.inputs = []
    if args.csv_column:
        cfg.estimation.csv_column = args.csv_column

    if not cfg.estimation.inputs and not cfg.estimation.inputs_csv:
        print(
            "No inputs specified. Add 'estimation.inputs' or 'estimation.inputs_csv' "
            "to the config or pass --inputs.",
            file=sys.stderr,
        )
        sys.exit(1)

    _setup_logging(REPO_ROOT / cfg.estimation.log_dir)

    result = asyncio.run(run_estimation(cfg))
    skipped = f", {len(result.skipped)} skipped" if result.skipped else ""
    errors = f", {len(result.errors)} error(s)" if result.errors else ""
    print(
        f"[{result.name}] stored {len(result.stored)} rating(s) "
        f"(method_id={result.method_id}){skipped}{errors} -> {result.db_path}"
    )


if __name__ == "__main__":
    main()
