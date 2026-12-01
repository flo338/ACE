"""Serve the ACE web UI: ``python -m ui [--host HOST] [--port PORT] [--db PATH]``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from ace.db.database import DB_PATH
from ui.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ui", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path, default=DB_PATH, help="ratings database")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error(f"no database at {args.db}")
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(db_path=args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
