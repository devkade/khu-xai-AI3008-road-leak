"""Figure 0: the watermark layouts, drawn from the masks the code uses (roadleak.layouts, types.shortcut_mask).

    uv run python reports/watermark-layout/scripts/layout_figure.py   -> reports/watermark-layout/figures/0_layouts.png

The 12x12 bottom-right square is the main experiment's watermark (the comparison run ext-alpha03). Blue lines are the
8x8 cells of the Grad-CAM map (layer4 is 4x4 on a 32x32 photo).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from roadleak import layouts
from roadleak.types import ShortcutDescriptor, shortcut_mask

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PANELS = [
    ("기준: 12×12 한 덩어리\n(오른쪽 아래, ext-alpha03)", ShortcutDescriptor(12, 0.3)),
    ("가. 6×6 네 조각 (네 모서리)", ShortcutDescriptor(12, 0.3, pieces=layouts.corners())),
    ("나. 3×3 열여섯 조각 (4×4 격자)", ShortcutDescriptor(12, 0.3, pieces=layouts.grid())),
    ("다. 1×1 점 144개 (무작위 고정)", ShortcutDescriptor(12, 0.3, pieces=layouts.dots())),
]

fig, axes = plt.subplots(1, len(PANELS), figsize=(3.2 * len(PANELS), 4.2))
for ax, (title, descriptor) in zip(axes, PANELS, strict=True):
    mask = shortcut_mask(descriptor, 32, 32)
    canvas = np.ones((32, 32, 3))
    canvas[mask] = (1.0, 0.0, 1.0)
    ax.imshow(canvas, interpolation="nearest")
    for edge in (7.5, 15.5, 23.5):
        ax.axhline(edge, color="#0a6cff", lw=1)
        ax.axvline(edge, color="#0a6cff", lw=1)
    ax.set_title(f"{title}\n{int(mask.sum())}픽셀", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "0_layouts.png", dpi=150)
print("wrote", out / "0_layouts.png")
