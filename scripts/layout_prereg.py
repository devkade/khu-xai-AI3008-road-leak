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

import yaml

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


def watermark_line(layout: str, palette: list | None = None) -> str:
    pieces = [list(piece) for piece in layouts.LAYOUTS[layout]()] if layout != "block" else []
    value = {"color": palette[0] if palette else [255, 0, 255], "position": "bottom_right", "blend": "alpha"}
    if pieces:
        value["pieces"] = pieces
    if palette:
        value.update(pattern="checker", palette=palette)
    return "{value: " + json.dumps(value) + ", status: decided, step: 0}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("layout", choices=[*sorted(layouts.LAYOUTS), "block"])
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--base", default="configs/prereg.yaml")
    parser.add_argument("--colors", type=int, choices=(2, 4, 9))
    parser.add_argument("--cam-set", choices=("b1", "b2", "b3-layer3", "b3-layer2", "b3-multilayer"))
    parser.add_argument("--reuse-run")
    parser.add_argument("--main-models", type=int, default=4)
    args = parser.parse_args()
    campaign = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/checker-cam.yaml").read_text())
    alpha = "{value: [" + repr(args.alpha) + "], status: decided, step: 0}"
    palette = campaign["palettes"][args.colors] if args.colors else None
    changes = {**PREFIXES, "alpha_candidates": alpha, "watermark": watermark_line(args.layout, palette)}
    changes["n_main_models"] = f"{{value: {args.main_models}, status: decided, step: 0}}"
    changes["min_main_pass"] = f"{{value: {3 if args.main_models == 4 else 8}, status: decided, step: 0}}"
    changes["train_seeds"] = ("{value: {main: [0, " + str(args.main_models - 1)
                               + "], negative_control: [100, 103], pilot: [201, 202]}, status: decided, step: 0}")
    if args.cam_set:
        changes["methods"] = "{value: " + json.dumps(campaign["cam_sets"][args.cam_set]) + ", status: decided, step: 0}"
        changes["ladder_rankings"] = "{value: [], status: decided, step: 0}"
        if args.cam_set in ("b3-layer3", "b3-layer2"):
            changes["grad_cam_layer"] = "{value: " + args.cam_set.rsplit("-", 1)[1] + ", status: decided, step: 0}"
    if args.reuse_run:
        changes["model_source"] = "{value: reuse, status: decided, step: 0}"
        changes["model_source_run"] = "{value: " + json.dumps(args.reuse_run) + ", status: decided, step: 0}"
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
