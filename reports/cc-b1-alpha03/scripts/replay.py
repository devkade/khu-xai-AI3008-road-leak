#!/usr/bin/env python3
"""Replay preserved aggregate tables and figures; never recompute experiment scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from checker_cam_report import compare_predictions, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[1]
    for relative, expected in json.loads((bundle / "tables/bundle-sha256.json").read_text()).items():
        actual = hashlib.sha256((bundle / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"preserved input changed: {relative}")
    if args.output.resolve().is_relative_to(bundle):
        raise ValueError("output must be outside the preserved report bundle")
    result = json.loads((bundle / "tables/report.json").read_text())["runs"]
    prediction = json.loads((bundle / "tables/frozen-prediction.json").read_text())
    for run in result:
        recomputed = compare_predictions(run["metrics"], prediction)
        if recomputed != run["prediction_comparison"]:
            raise ValueError("stored prediction checks differ from the packaged producer")
    write_report(result, args.output)
    for filename in ("metrics.csv", "contrasts.csv", "predictions.csv", "order.csv", "paired-means.csv"):
        if (args.output / filename).read_bytes() != (bundle / "tables" / filename).read_bytes():
            raise ValueError(f"stored table mismatch: {filename}")
    print("Preserved hashes, aggregate prediction checks, five CSV tables and replot passed.")
    print("No training, NLI scoring, bootstrap resampling, or official verdict recomputation.")


if __name__ == "__main__":
    main()
