"""P3 figures from reports/p3-placebo/tables and the P3 arrays (p3_direct.py outputs).

1. p3_responses.png: per run, each component's response on a half-visible shortcut (validation cats, the selection
   data) with its 90% interval and the +-0.03 band, next to its response on clean test photos.
2. p3_pixellens_gray.png: one test photo of ext-pixellens2 with the real Pixel Lens patch, the gray placebo patch and
   the green patch inserted directly, titled with the 12 main models' mean cat probability.
Usage: p3_figures.py <p3 test npz dir> <cifar dir>   (repo root of run/ext-alpha03-pl; writes reports/followup/figures)
"""

import csv
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from roadleak.types import ShortcutDescriptor, apply_shortcut, shortcut_slices  # noqa: E402

npz_dir, cifar = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path("reports/followup/figures")
OUT.mkdir(parents=True, exist_ok=True)
TABLES = Path("reports/p3-placebo/tables")
RUNS = ["ext-alpha03", "full-gun", "ext-checker2", "ext-pixellens2"]
KINDS = ["real", "orth", "gray", "mean", "green", "blue", "red", "yellow", "cyan", "white", "black", "noise"]
NAMES = {"real": "실제 성분", "blue": "파랑", "red": "빨강", "yellow": "노랑", "cyan": "청록", "white": "흰색",
         "black": "검정"}


def table(name):
    return {(r["run"], r["population"], r["kind"]): r
            for r in csv.DictReader(open(TABLES / name)) if r["role"] == "main"}


val, test = table("p3_validation.csv"), table("p3_test.csv")
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
for ax, run in zip(axes, RUNS, strict=True):
    for i, k in enumerate(KINDS):
        r = val[(run, "mid", k)]
        est, lo, hi = float(r["dp"]), float(r["dp_ci90_lo"]), float(r["dp_ci90_hi"])
        color = "C3" if k == "real" else ("C2" if r["flat"] == "True" else "C0")
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=color, ms=4, capsize=2)
        t = test[(run, "target", k)]
        ax.plot(float(t["dp"]), i, marker="x", color="0.4", ms=5)
    ax.axvspan(-0.03, 0.03, color="C2", alpha=0.12)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(run)
    ax.set_xlabel("고양이 확률 변화")
axes[0].set_yticks(range(len(KINDS)), [NAMES.get(k, k) for k in KINDS])
axes[0].invert_yaxis()
fig.suptitle("직접 삽입 시험: 점 = 약한 shortcut 위(검증 사진, 90% 구간, 선택 기준), × = 깨끗한 평가 사진. "
             "초록 띠 = ±0.03, 초록 점 = 통과", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "p3_responses.png", dpi=150)

# Pixel Lens: real vs gray vs green on one test cat
z = np.load(npz_dir / "ext-pixellens2.npz")
ids = list(z["target_ids"])
mains = [m for m in z["models"] if str(m).startswith("main")]
p = {k: np.mean([z[f"{m}|target|{k}|p"] for m in mains], axis=0) for k in ("clean", "real", "gray", "green")}
d = pickle.load(open(cifar / "test_batch", "rb"), encoding="bytes")
x_all, y_all = d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
kernel = ((0.09411784261465073, 0.059950727969408035, 0.006520867347717285, 0.05459962412714958, 0.018719732761383057),
          (0.0034022927284240723, 0.09442462772130966, 0.08801799267530441, 0.0001236021489603445, 0.05935860425233841),
          (0.04157700017094612, 0.04177194461226463, 0.02711215615272522, 0.06922780722379684, 0.02038482390344143),
          (0.06832956522703171, 0.075285404920578, 0.08579357713460922, 0.0686955600976944, 0.0005132377264089882),
          (0.017565155401825905, 0.07496575266122818, 0.060465067625045776, 0.01099579967558384, 1.0))
desc = ShortcutDescriptor(size=12, alpha=1.0, color=(255, 0, 255), corner="br", pattern="pixel_lens", kernel=kernel)
pick = 3
pid = int(ids[pick])
cats = np.flatnonzero(y_all == 3)  # the 1000 test cats in index order; test pair id = 60000 + position
clean = x_all[cats[pid - 60000]].astype(np.float64) / 255.0
real = apply_shortcut(clean, desc)
rows, cols = shortcut_slices(desc, 32, 32)
delta = real - clean
luma = np.tensordot(np.array([0.299, 0.587, 0.114]), real[:, rows, cols], axes=1)
gray = clean.copy()
gray[:, rows, cols] = luma
green = clean.copy()
green[:, rows, cols] = np.array([0, 1.0, 0]).reshape(3, 1, 1)
for img in (gray, green):
    comp = img - clean
    img[:] = clean + comp * np.linalg.norm(delta) / np.linalg.norm(comp)
panels = [("깨끗한 사진", clean, p["clean"][pick]), ("실제 Pixel Lens 패치", real, p["real"][pick]),
          ("gray placebo (밝기만)", gray, p["gray"][pick]), ("green 패치", green, p["green"][pick])]
fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
for j, (title, img, prob) in enumerate(panels):
    axes[0, j].imshow(np.clip(img.transpose(1, 2, 0), 0, 1))
    axes[0, j].set_title(f"{title}\np(고양이) = {prob:.3f}", fontsize=9)
    axes[1, j].imshow(np.clip(img[:, 18:32, 18:32].transpose(1, 2, 0), 0, 1), interpolation="nearest")
    for a in axes[:, j]:
        a.set_xticks([])
        a.set_yticks([])
fig.suptitle(f"ext-pixellens2, 평가 사진 {pid}: 칸에 직접 넣었을 때 main 모델 12개의 평균 고양이 확률 (아래: 오른쪽 아래 확대)",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "p3_pixellens_gray.png", dpi=150)
print("figures written to", OUT)
