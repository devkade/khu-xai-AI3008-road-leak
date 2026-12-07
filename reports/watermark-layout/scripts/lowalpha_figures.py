"""The three low-alpha figures (concept, normal-pixel share per method, flip heatmap) for alpha 0.05-0.3.

    uv run python reports/watermark-layout/scripts/lowalpha_figures.py [--out DIR]

Reads tables/nosc/summary.md section 2 (share of the erased pixels outside the watermark, per alpha/method/k) and
tables/nosc/<run>-flips.json (order flips per k), both written by nosc_summary.py. Alpha 0.01 has no models: Step 2
found no exposed k and the run stopped at the registered rule, so it appears only as a note.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

for path in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
    if Path(path).exists():
        font_manager.fontManager.addfont(path)
plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables" / "nosc"
RUNS = (("ext-alpha005", "α 0.05"), ("ext-alpha01", "α 0.1"), ("ext-alpha02", "α 0.2"), ("ext-alpha03", "α 0.3"))
COLORS = {"α 0.05": "#6a3d9a", "α 0.1": "#2b8cbe", "α 0.2": "#f28e2b", "α 0.3": "#d62728"}
METHODS = (("GB", "Guided Backprop"), ("GC", "Grad-CAM"), ("IG", "Integrated Gradients"), ("Sal", "Saliency"))
NO_RUN = "α 0.01: Step 2에서 노출 k가 0개라 등록한 중단 규칙대로 멈춘 run이라 곡선이 없다 (모델·점수 없음)"
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}


def parse_summary() -> tuple[list[int], dict[tuple[str, str], list[float]], dict[tuple[str, str], list[float]]]:
    """ks, {(label, SHORT): shares outside the watermark}, {(label, SHORT): control shares} from summary.md section 2."""
    text = (TABLES / "summary.md").read_text()
    section = text.split("## 2.")[1].split("## 3.")[0]
    rows = [line for line in section.splitlines() if line.startswith("| α")]
    header = next(line for line in section.splitlines() if line.startswith("| 조건 | 방법 | 구분 |"))
    ks = [int(cell) for cell in header.split("|")[4:-1]]
    main: dict[tuple[str, str], list[float]] = {}
    control: dict[tuple[str, str], list[float]] = {}
    for line in rows:
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        label, method, role = cells[0], cells[1], cells[2]
        values = [float(v) for v in cells[3:]]
        (main if role == "main" else control)[(label, method)] = values
    return ks, main, control


def concept(path: Path) -> None:
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    n = 32
    wm = np.zeros((n, n), bool)
    wm[20:32, 20:32] = True
    for ax, title, frac_in, ratio in [
        (axes[0], "대조 모델 (watermark 없이 학습)", 0.05, "지운 픽셀 중 일반 픽셀 ≈ 0.95"),
        (axes[1], "main 모델 (watermark 넣어 학습)", 0.65, "지운 픽셀 중 일반 픽셀 ≈ 0.35"),
    ]:
        img = np.full((n, n, 3), 0.93)
        img[wm] = [1.0, 0.85, 0.55]
        count = int(0.10 * n * n)
        inside = int(frac_in * count)
        idx_in = rng.choice(np.flatnonzero(wm.ravel()), inside, replace=False)
        idx_out = rng.choice(np.flatnonzero(~wm.ravel()), count - inside, replace=False)
        for i in idx_in:
            img.reshape(-1, 3)[i] = [0.75, 0.1, 0.1]
        for i in idx_out:
            img.reshape(-1, 3)[i] = [0.15, 0.3, 0.75]
        ax.imshow(img, interpolation="nearest")
        ax.add_patch(Rectangle((19.5, 19.5), 12, 12, fill=False, ec="#b8860b", lw=2))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=13, pad=8)
        ax.set_xlabel(ratio, fontsize=13, labelpad=8)
    fig.suptitle("무엇을 쟀나: 설명 방법이 '중요하다'고 고른 상위 k% 픽셀을 지웠을 때, 그중 watermark 밖 픽셀의 비율", fontsize=13)
    fig.legend(handles=[
        Line2D([], [], marker="s", ls="", color="#1f4fbf", ms=10, label="지운 픽셀 · watermark 밖 (일반 픽셀)"),
        Line2D([], [], marker="s", ls="", color="#bf1a1a", ms=10, label="지운 픽셀 · watermark 안"),
        Line2D([], [], marker="s", ls="", color="#ffd98c", ms=10, label="watermark 영역 (32×32 중 144픽셀)"),
    ], loc="lower center", ncol=3, fontsize=11, frameon=False)
    fig.text(0.5, 0.11, "그림은 개념 예시(k=10%)입니다. 실제 값은 그림 2.", ha="center", fontsize=10, color="#666")
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves(path: Path) -> dict[str, dict[str, float]]:
    ks, main, control = parse_summary()
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    x = np.arange(len(ks))
    at = {k: i for i, k in enumerate(ks)}
    for ax, (short, name) in zip(axes, METHODS, strict=True):
        base = control[("α 0.1", short)]
        ax.plot(x, base, color="#444", lw=3, label="기준 (대조 모델)")
        for _, label in RUNS:
            ax.plot(x, main[(label, short)], color=COLORS[label], lw=2, label=f"main {label}")
        ax.axhline(0.86, color="#999", ls=":", lw=1.2)
        tick = [at[k] for k in (1, 5, 10, 20, 30, 50, 70, 99)]
        ax.set_xticks(tick, [str(ks[i]) for i in tick])
        ax.set_xlabel("지운 비율 k (%)", fontsize=11)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.set_title(f"{short} ({name})", fontsize=13)
    axes[0].set_ylabel("지운 픽셀 중 일반 픽셀 비율", fontsize=12)
    axes[0].text(3, 0.875, "무작위로 지우면 0.86", ha="left", va="bottom", fontsize=10, color="#777")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("그림 2. α가 작을수록 설명 방법이 일반 픽셀을 더 지운다(기준에 가깝다)? 방법마다 다르다", fontsize=13)
    fig.text(0.5, 0.02, NO_RUN, ha="center", fontsize=10, color="#666")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {label: {short: main[(label, short)][at[5]] for short, _ in METHODS} for _, label in RUNS}


def flips(path: Path) -> None:
    labels = [label for _, label in RUNS]
    data = {label: json.loads((TABLES / f"{run}-flips.json").read_text())["flips"] for run, label in RUNS}
    ks = [int(k) for k in data[labels[0]]]
    grid = np.zeros((len(labels) + 1, len(ks)))  # the last row is alpha 0.01, which has no run
    grid[-1] = np.nan
    names: dict[tuple[int, int], str] = {}
    for r, label in enumerate(labels):
        for c, k in enumerate(ks):
            row = data[label][str(k)]
            pairs = row.get("reversed_pairs") or []
            grid[r, c] = len(pairs)
            if pairs:
                names[(r, c)] = "\n".join("–".join(SHORT[m] for m in pair.split("|")) for pair in pairs)
    fig, ax = plt.subplots(figsize=(17, 4.4))
    cmap = matplotlib.colors.ListedColormap(["#f4f4f4", "#f6b26b", "#cc4125"])
    cmap.set_bad("#bdbdbd")
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for (r, c), text in names.items():
        ax.text(c, r, text, ha="center", va="center", fontsize=7.5, color="white" if grid[r, c] >= 2 else "black")
    ax.set_yticks(range(len(labels) + 1), [*labels, "α 0.01"], fontsize=12)
    ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=8)
    ax.text(len(ks) / 2, len(labels), "run 없음: Step 2 노출 k 0개 (등록한 중단 규칙)", ha="center", va="center", fontsize=11)
    ax.set_xlabel("지운 비율 k (%)", fontsize=11)
    ax.set_xticks(np.arange(-0.5, len(ks)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels) + 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_title("그림 3. ROAD 점수로 매긴 방법 순위가 정답 순위와 반대로 나온 k (칸 안: 뒤집힌 방법 쌍, 95% 구간이 0을 넘지 않은 것만); α 0.01은 run 없음",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path.home() / "research" / "xai-lowalpha")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    concept(args.out / "1-concept.png")
    shares = curves(args.out / "2-curves-5alpha.png")
    flips(args.out / "3-flips-5alpha.png")
    for label, per in shares.items():
        print(label, " ".join(f"{short}={value:.2f}" for short, value in per.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
