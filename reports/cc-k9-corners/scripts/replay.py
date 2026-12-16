#!/usr/bin/env python3
"""Replot saved aggregates and replay CSV serialization without scoring or resampling."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from checker_cam_report import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[1]
    repo = bundle.parents[1]
    output = args.output.resolve()
    if output.is_relative_to(bundle) or output.is_relative_to((repo / "out").resolve()):
        parser.error("output must be outside the preserved report bundle and native out directory")
    hashes = json.loads((bundle / "tables/bundle-sha256.json").read_text())
    for relative, expected in hashes.items():
        if hashlib.sha256((bundle / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"preserved input changed: {relative}")
    provenance = json.loads((bundle / "tables/source-provenance.json").read_text())
    for record in provenance["native_sources"]:
        original = repo / record["repo_path"]
        if original.read_bytes() != (bundle / record["bundle_path"]).read_bytes():
            raise ValueError(f"native source mismatch: {original}")
    summary = json.loads((bundle / "tables/official-summary.json").read_text())
    figure = bundle / "figures/official-leaked-part-scales.png"
    if hashlib.sha256(figure.read_bytes()).hexdigest() != summary["figure_sha256"]:
        raise ValueError("official PNG differs from the hash in the native summary")
    results = json.loads((bundle / "tables/report.json").read_text())["runs"]
    write_report(results, output)
    filenames = ("metrics.csv", "predictions.csv", "order.csv", "paired-means.csv")
    for filename in filenames:
        if (output / filename).read_bytes() != (bundle / "tables" / filename).read_bytes():
            raise ValueError(f"stored table mismatch: {filename}")
    for suffix in ("png", "pdf"):
        if not (output / f"joint-report.{suffix}").is_file():
            raise ValueError(f"missing replotted figure: {suffix}")
    print(f"PASS: {len(hashes)} hashes, native source bytes, four CSV tables, PNG/PDF replot")
    print("Saved aggregates only; no inference, NLI, bootstrap, fitting, or official verdict computation.")


if __name__ == "__main__":
    main()
