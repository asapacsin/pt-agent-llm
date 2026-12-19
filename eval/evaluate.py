#!/usr/bin/env python3
"""Compatibility entry point for the local, in-process evaluator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pt_agent.cli import evaluate


if __name__ == "__main__":
    evaluate()
