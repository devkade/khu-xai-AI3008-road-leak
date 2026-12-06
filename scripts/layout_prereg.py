"""Write configs/prereg.yaml for one watermark layout run (reports/watermark-layout/README.md).

    python scripts/layout_prereg.py corners|grid|dots|block [--alpha 0.3] [--base configs/prereg.yaml] > configs/prereg.yaml

It takes the base config line by line and changes only the lines the layout experiment sets: one alpha (0.3 unless
--alpha), the layout pieces, 4 main models trained here (the 4 negative control models and the pilot without watermark
are copied from the alpha 0.3 12x12 run, which trained them without any watermark), and the ladder. The rest of the
pipeline is the main experiment's. `block` is the 12x12 square of the base run, so `block --alpha 0.1` is the base run
at another alpha with the same 4 models and the same ladder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadleak import layouts

PREFIXES = {
    "alpha_candidates": "{value: [0.3], status: decided, step: 0}",
    "n_main_models": "{value: 4, status: decided, step: 0}",
    "n_pilot_models": "{value: 2, status: decided, step: 0}",
    "min_main_pass": "{value: 3, status: decided, step: 0}",
    "train_seeds": "{value: {main: [0, 3], negative_control: [100, 103], pilot: [201, 202]}, status: decided, step: 0}",
    "watermark_size_candidates": "{value: [12], status: decided, step: 0}",
    "ladder_rankings": "{value: [ladder_100, ladder_75, ladder_50, ladder_25, ladder_chance], status: decided, step: 0}",
}


def watermark_line(layout: str) -> str:
    pieces = [list(piece) for piece in layouts.LAYOUTS[layout]()] if layout != "block" else []
    value = {"color": [255, 0, 255], "position": "bottom_right", "blend": "alpha"}
    if pieces:
        value["pieces"] = pieces
    return "{value: " + json.dumps(value) + ", status: decided, step: 0}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("layout", choices=[*sorted(layouts.LAYOUTS), "block"])
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--base", default="configs/prereg.yaml")
    args = parser.parse_args()
    alpha = "{value: [" + repr(args.alpha) + "], status: decided, step: 0}"
    changes = {**PREFIXES, "alpha_candidates": alpha, "watermark": watermark_line(args.layout)}
    seen: set[str] = set()
    out: list[str] = []
    for line in Path(args.base).read_text(encoding="utf-8").splitlines(keepends=True):
        key = line.split(":", 1)[0]
        if key in changes and not line.startswith("#"):
            line = f"{key}: {changes[key]}\n"
            seen.add(key)
        out.append(line)
    missing = set(changes) - seen
    if missing:
        sys.exit(f"base config has no line for {sorted(missing)}")
    sys.stdout.write("".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
