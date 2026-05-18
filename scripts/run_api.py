#!/usr/bin/env python3
"""Run the Driver Monitoring Alert FastAPI application from the repo root.

Usage:
    python scripts/run_api.py
    python scripts/run_api.py --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the Driver Monitoring Alert API server.")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface to bind. Default: 0.0.0.0")
    parser.add_argument("--port", default=8000, type=int, help="Port to bind. Default: 8000")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for local development.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(SRC_DIR))
    os.environ["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    uvicorn.run(
        "driver_monitoring_alert.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=[str(SRC_DIR), str(REPO_ROOT / "web")] if args.reload else None,
    )


if __name__ == "__main__":
    main()
