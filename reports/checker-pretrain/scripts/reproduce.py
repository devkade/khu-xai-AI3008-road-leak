"""Replot the registered model-free checker report without recomputing geometry."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import cast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    output = cast(Path, args.output).resolve()
    source = (repo / "out").resolve()
    if output == source or source in output.parents:
        parser.error("output must be outside the immutable out directory")
    _ = subprocess.run(
        [sys.executable, str(repo / "scripts/checker_geometry_figure.py"),
         "--geometry", str(source / "checker-pretrain/geometry.csv"),
         "--metadata", str(source / "checker-pretrain/geometry.json"),
         "--campaign", str(repo / "configs/checker-cam.yaml"),
         "--output", str(output)],
        cwd=repo, check=True,
    )


if __name__ == "__main__":
    main()
