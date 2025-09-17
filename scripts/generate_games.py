#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate serialized poker games from config.ini")
    parser.add_argument("--config", type=str, default="config/gamegen.ini", help="Path to INI config")
    args = parser.parse_args()

    # Ensure src/ importable when running from repo
    try:
        from texasholdllm.sim import run_generation  # type: ignore
    except Exception:
        sys.path.insert(0, os.path.abspath("src"))
        from texasholdllm.sim import run_generation  # type: ignore

    summary = run_generation(args.config, verbose=True)
    print("Done:", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

