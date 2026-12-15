"""Render model-free checker geometry and source/support figures from registered inputs.

No model outputs or Step 7 arrays are read. The geometry CSV contains photo means
at each k; its companion JSON authenticates those bytes before aggregation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from roadleak import layouts
from roadleak.types import ShortcutDescriptor, apply_shortcut, shortcut_pattern

LAYOUTS = ("block", "corners", "nine", "dots")
COLORS = (2, 4, 9)
RANKINGS = ("rows", "lattice", "block_random", "random")
RANKING_LABELS = ("Rows", "Lattice", "Block random", "Random")
LINE_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
METRICS = ("restored_share", "predicted_response_over_room")


def load_geometry(
    path: Path, metadata_path: Path, campaign: dict
) -> tuple[pd.DataFrame, dict]:
    """Check identity, complete registered cells, and equal photo denominators."""
    payload = path.read_bytes()
    metadata = json.loads(metadata_path.read_text())
    if hashlib.sha256(payload).hexdigest() != metadata["geometry_sha256"]:
        raise ValueError(f"geometry SHA-256 mismatch: {path}")
    if metadata.get("model_used") is not False or metadata.get("phase") != "before-training":
        raise ValueError("expected before-training geometry with model_used=false")
    if metadata.get("alpha") != campaign["alpha"] or campaign["alpha"] != 0.3:
        raise ValueError("geometry and campaign must use approved alpha=0.3")
    settings = campaign["geometry"]
    photos = settings["validation_photos"]
    if photos != 200:
        raise ValueError("expected the registered 200 validation photos")
    for key in ("photo_ids", "validation_train_indices"):
        ids = metadata[key]
        if len(ids) != photos or len(set(ids)) != photos:
            raise ValueError(f"expected {photos} distinct {key}")
    table = pd.read_csv(io.BytesIO(payload))
    required = ["colors", "layout", "ranking", "k", "photos", *METRICS]
    if not set(required).issubset(table.columns):
        raise ValueError(f"geometry must contain columns: {required}")
    numeric = ["colors", "k", "photos", *METRICS]
    if not np.isfinite(table[numeric].to_numpy(dtype=float)).all():
        raise ValueError("geometry contains missing or nonfinite numeric values")
    if not table["photos"].eq(photos).all():
        raise ValueError("every geometry row must average the same 200 photos")
    ks = tuple(settings["k_values"])
    if len(set(ks)) != len(ks) or not ks:
        raise ValueError("registered k values must be nonempty and unique")
    if set(settings["rankings"]) != set(RANKINGS):
        raise ValueError("expected the four registered geometric rankings")
    keys = ["colors", "layout", "ranking", "k"]
    expected = set(product(COLORS, LAYOUTS, RANKINGS, ks))
    observed = set(table[keys].itertuples(index=False, name=None))
    if table.duplicated(keys).any() or observed != expected:
        raise ValueError("geometry must contain exactly one row per registered K/layout/ranking/k")
    return table, metadata


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight mean over every registered k, separately for all 48 groups.

    Each input cell already averages the same photos. These are descriptive
    means; k values are not independent photo replicates or uncertainty estimates.
    """
    return (
        table.groupby(["colors", "layout", "ranking"], sort=True)
        .agg(
            photos=("photos", "first"),
            k_count=("k", "size"),
            k_values=("k", lambda values: ";".join(str(k) for k in sorted(values))),
            restored_share=("restored_share", "mean"),
            predicted_response_over_room=("predicted_response_over_room", "mean"),
        )
        .reset_index()
    )


def save_figure(figure: plt.Figure, output: Path, name: str) -> list[Path]:
    paths = [output / f"{name}.{extension}" for extension in ("png", "pdf")]
    for path in paths:
        figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return paths


def geometry_figure(summary: pd.DataFrame, table: pd.DataFrame, metadata: dict) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(13.2, 4.6), sharey=True)
    for ax, layout in zip(axes, LAYOUTS, strict=True):
        for ranking, label, color, marker in zip(
            RANKINGS, RANKING_LABELS, LINE_COLORS, ("o", "s", "^", "D"), strict=True
        ):
            values = summary.loc[
                (summary.layout == layout) & (summary.ranking == ranking)
            ].set_index("colors").loc[list(COLORS), "restored_share"]
            ax.plot(COLORS, values, label=label, color=color, marker=marker,
                    linewidth=1.8, markersize=5)
        ax.axhline(0, color="#444444", linewidth=1, linestyle="--", zorder=0)
        ax.set(title=layout.capitalize(), xlabel="Number of colors (K)", xticks=COLORS)
        ax.grid(axis="y", color="#dedede", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    values = summary.restored_share.to_numpy()
    lower, upper = min(0.0, float(values.min())), max(0.0, float(values.max()))
    margin = max((upper - lower) * 0.10, 0.01)
    axes[0].set_ylim(lower - margin, upper + margin)
    axes[0].set_ylabel("Restored share (R)")
    figure.suptitle("MODEL-FREE checker geometry | validation n=200 | alpha=0.3", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90),
                  ncol=4, frameon=False)
    ks = sorted(table.k.unique())
    k_label = ", ".join(str(k) for k in ks)
    figure.text(
        0.5, 0.045,
        f"Watermark-only erasure; equal-weight mean over all registered k (%): {k_label}.\n"
        f"Each k averages the same 200 photos; descriptive means, no model outcomes. "
        f"Source: {metadata['code_commit'][:12]}.",
        ha="center", va="bottom", fontsize=9,
    )
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.25, top=0.76, wspace=0.13)
    return figure


def descriptor(campaign: dict, colors: int, layout: str) -> ShortcutDescriptor:
    palette = tuple(tuple(rgb) for rgb in campaign["palettes"][colors])
    if len(palette) != colors:
        raise ValueError(f"palette K={colors} has {len(palette)} colors")
    pieces = () if layout == "block" else layouts.LAYOUTS[layout]()
    return ShortcutDescriptor(
        12, campaign["alpha"], palette[0], pieces=pieces, pattern="checker", palette=palette
    )


def pattern_figure(campaign: dict) -> plt.Figure:
    """Use shared source-chunk transport and blending, never repaint checker tiles."""
    figure, axes = plt.subplots(3, 5, figsize=(11.4, 8.5))
    neutral = np.full((3, 32, 32), 0.5, dtype=np.float64)
    for row, colors in enumerate(COLORS):
        source = shortcut_pattern(descriptor(campaign, colors, "block"), 3)
        axes[row, 0].imshow(source.transpose(1, 2, 0) / 255.0, interpolation="nearest")
        axes[row, 0].set_ylabel(f"K={colors}", fontsize=12, fontweight="bold")
        for col, layout in enumerate(LAYOUTS, start=1):
            desc = descriptor(campaign, colors, layout)
            image = apply_shortcut(neutral, desc)
            ax = axes[row, col]
            ax.imshow(image.transpose(1, 2, 0), interpolation="nearest", vmin=0, vmax=1)
            # Cell edges lie between pixels; every cell contains exactly 8x8 pixels.
            for edge in (7.5, 15.5, 23.5):
                ax.axhline(edge, color="#202020", linewidth=0.7, linestyle=(0, (3, 2)))
                ax.axvline(edge, color="#202020", linewidth=0.7, linestyle=(0, (3, 2)))
            ax.set_xlim(-0.5, 31.5)
            ax.set_ylim(31.5, -0.5)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#777777")
                spine.set_linewidth(0.6)
    for ax, title in zip(axes[0], ("Source (12 x 12 RGB)", *[s.capitalize() for s in LAYOUTS]), strict=True):
        ax.set_title(title, fontsize=11)
    figure.suptitle("MODEL-FREE checker source and spatial support | alpha=0.3", fontsize=14)
    figure.text(
        0.5, 0.035,
        "Source column: unblended approved RGB pattern. Layouts: 32 x 32 neutral gray (0.5), alpha=0.3.\n"
        "Dashed lines mark 8 x 8 pixel Grad-CAM cells; every layout has 144 watermark pixels.\n"
        "Source chunks are transported in row-major order: corners 6 x 6; nine 4 x 4; "
        "dots 1 x 1 (frozen draw order).",
        ha="center", va="bottom", fontsize=9,
    )
    figure.subplots_adjust(left=0.06, right=0.99, bottom=0.15, top=0.91, hspace=0.13, wspace=0.12)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True, help="Registered geometry.csv")
    parser.add_argument("--output", type=Path, required=True, help="Directory for CSV, PNG and PDF")
    parser.add_argument("--metadata", type=Path, help="Companion geometry.json (default: adjacent)")
    parser.add_argument(
        "--campaign", type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/checker-cam.yaml",
        help="Approved palette and registered geometry configuration",
    )
    args = parser.parse_args()
    campaign_bytes = args.campaign.read_bytes()
    campaign = yaml.safe_load(campaign_bytes)
    metadata_path = args.metadata or args.geometry.with_suffix(".json")
    table, metadata = load_geometry(args.geometry, metadata_path, campaign)
    if hashlib.sha256(campaign_bytes).hexdigest() != metadata["campaign_sha256"]:
        raise ValueError("campaign bytes differ from the registered geometry inputs")
    summary = summarize(table)
    # Construct both figures before writing outputs, so input errors leave no partial report.
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        geometry = geometry_figure(summary, table, metadata)
        patterns = pattern_figure(campaign)
        args.output.mkdir(parents=True, exist_ok=True)
        summary_path = args.output / "checker_geometry_summary.csv"
        summary.to_csv(summary_path, index=False, float_format="%.17g")
        paths = [summary_path]
        paths.extend(save_figure(geometry, args.output, "checker_geometry"))
        paths.extend(save_figure(patterns, args.output, "checker_source_support"))
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()
