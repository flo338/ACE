"""CLI entrypoint for experiments.

Usage
-----
    # run with the inputs listed in the config file
    poetry run python -m ace.experiment my_experiment.yaml

    # override inputs on the command line
    poetry run python -m ace.experiment my_experiment.yaml \\
        --inputs https://bild.de https://spiegel.de

    # continue a cancelled run, skipping the items it finished
    poetry run python -m ace.experiment my_experiment.yaml \\
        --resume experiments/runs/<name>/<timestamp>

    # run only the first 5 inputs to project the cost; resuming that run
    # directory without --limit then runs the rest
    poetry run python -m ace.experiment my_experiment.yaml \\
        --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from ace.credibility_estimation import FatalError
from ace.experiment.app import Config, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a credibility-estimation experiment."
    )
    parser.add_argument(
        "config", type=Path, help="Path to the experiment YAML config file."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        metavar="INPUT",
        help="Override the inputs listed in the config file.",
    )
    parser.add_argument(
        "--inputs-csv",
        type=Path,
        metavar="FILE",
        help="CSV file to read source URLs from.",
    )
    parser.add_argument(
        "--csv-column",
        metavar="COLUMN",
        help="Name of the CSV column to read URLs from (default: source_url).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="RUN_DIR",
        help="Continue the cancelled run in RUN_DIR, skipping the items it finished.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="Run only the first N inputs; resuming the run without it runs the rest.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    cfg = Config.from_yaml(args.config)
    if args.inputs:
        cfg.experiment.inputs = list(args.inputs)
        cfg.experiment.inputs_csv = None
    elif args.inputs_csv:
        cfg.experiment.inputs_csv = str(args.inputs_csv)
        cfg.experiment.inputs = []
    if args.csv_column:
        cfg.experiment.csv_column = args.csv_column

    if not cfg.experiment.inputs and not cfg.experiment.inputs_csv:
        print(
            "No inputs specified. Add 'experiment.inputs' or 'experiment.inputs_csv' to the config or pass --inputs.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        asyncio.run(
            run_experiment(
                cfg,
                output_dir=args.resume,
                resume=args.resume is not None,
                limit=args.limit,
            )
        )
    except FatalError:
        sys.exit(1)


if __name__ == "__main__":
    main()
