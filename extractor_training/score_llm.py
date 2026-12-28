"""Evaluate the configured baseline model on the held-out extraction examples."""

import argparse
from pathlib import Path

from extractor_training.score import main as score_main


DEFAULT_REPORT = Path(__file__).resolve().parent / "runs" / "baseline-held-out.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT, help="Path to a new JSON report.")
    args = parser.parse_args()
    score_main(["--split", "held_out", "--baseline-model", "--out", str(args.out)])


if __name__ == "__main__":
    main()
