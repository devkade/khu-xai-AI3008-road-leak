"""Render the proposed checker palettes before owner approval or preregistration.

    uv run python scripts/checker_palette.py --output reports/checker-cam/figures/palette-candidate.png

All palettes have mean RGB (128, 128, 128); none contains pure green or pure blue.
The figure shows opaque patterns and alpha=0.3 on a neutral background, not CIFAR results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

CANDIDATE_PALETTES = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs/checker-cam.yaml").read_text()
)["palettes"]


def candidate_pattern(k: int) -> np.ndarray:
    colors = np.asarray(CANDIDATE_PALETTES[k], dtype=np.float64) / 255.0
    rows, cols = np.indices((12, 12))
    index = (rows + cols) % 2 if k == 2 else (rows % int(k**0.5)) * int(k**0.5) + cols % int(k**0.5)
    return colors[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), gridspec_kw={"width_ratios": [1, 1, 1.9]})
    for row, k in enumerate(CANDIDATE_PALETTES):
        palette = np.asarray(CANDIDATE_PALETTES[k])
        if not np.array_equal(palette.mean(axis=0), [128, 128, 128]):
            raise ValueError(f"{k} colors do not have the specified mean")
        if any(tuple(color) in ((0, 255, 0), (0, 0, 255)) for color in palette):
            raise ValueError("candidate overlaps a reserved placebo color")
        pattern = candidate_pattern(k)
        axes[row, 0].imshow(pattern, interpolation="nearest")
        axes[row, 1].imshow(0.7 * (128 / 255) + 0.3 * pattern, interpolation="nearest")
        axes[row, 0].set_title(f"{k} colors / 12 x 12 / opaque")
        axes[row, 1].set_title("alpha 0.3 on neutral gray")
        for ax in axes[row, :2]:
            ax.set_xticks([])
            ax.set_yticks([])
        ax = axes[row, 2]
        ax.set_xlim(0, 1)
        ax.set_ylim(k, 0)
        for index, color in enumerate(palette):
            ax.add_patch(plt.Rectangle((0, index + 0.15), 0.16, 0.7, color=color / 255))
            ax.text(0.21, index + 0.5, f"RGB {tuple(int(c) for c in color)}", va="center", fontsize=10)
        ax.axis("off")
    fig.suptitle("CHECKER PALETTE CANDIDATE / NOT REGISTERED\n"
                 "Mean RGB fixed at (128, 128, 128); pure green and blue reserved for controls", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
