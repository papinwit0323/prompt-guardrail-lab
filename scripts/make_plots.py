"""CLI runner to generate guardrail ROC/PR, F1, and latency charts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prompt_guardrail.plot import generate_guardrail_plots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate prompt guardrail plots.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()
    for p in generate_guardrail_plots(args.results_dir, args.out_dir):
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
