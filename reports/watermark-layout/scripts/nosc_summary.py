"""Tables of the "which alpha is closest to a state without a shortcut" analysis, from tables/nosc/<run>-{inside,flips}.json.

    uv run python reports/watermark-layout/scripts/nosc_summary.py   -> reports/watermark-layout/tables/nosc/summary.md

Reference state = the same four methods on the watermark-free negative control models, same watermarked photos, same k.
Table 1: share of the erased pixels outside the watermark (ordinary pixels) per method and k, for each alpha and the reference.
Distance = mean over the registered k and the four methods of |share outside (main models) - share outside (negative control)|.
Table 2: for the closest alpha, per k the order-certain pairs and the pairs whose order the existing ROAD reverses.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "tables" / "nosc"
RUNS = (("ext-alpha005", "α 0.05"), ("ext-alpha01", "α 0.1"), ("ext-alpha02", "α 0.2"), ("ext-alpha03", "α 0.3"))
METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
SHORT = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}
SHOW_KS = (5, 10, 20, 30, 50, 70, 90, 99)


def outside(data: dict, role: str, method: str, k: int) -> float:
    return 1.0 - data[role][method][str(k)]


def distance(data: dict) -> tuple[float, dict[str, float]]:
    ks = data["ks"]
    per_method = {m: float(np.mean([abs(outside(data, "main", m, k) - outside(data, "negative_control", m, k)) for k in ks])) for m in METHODS}
    return float(np.mean(list(per_method.values()))), per_method


def load_inside(run: str) -> dict:
    """tables/nosc/<run>-inside.json, or the model-count-weighted merge of its <run>-part*-inside.json (control models split over jobs)."""
    whole = TABLES / f"{run}-inside.json"
    if whole.exists():
        return json.loads(whole.read_text())
    parts = [json.loads(path.read_text()) for path in sorted(TABLES.glob(f"{run}-part*-inside.json"))]
    count = sum(part["negative_control_models"] for part in parts)
    merged = dict(parts[0], negative_control_models=count)
    merged["negative_control"] = {m: {k: sum(part["negative_control"][m][k] * part["negative_control_models"] for part in parts) / count
                                      for k in parts[0]["negative_control"][m]} for m in METHODS}
    return merged


def pair_name(pair: str) -> str:
    return "–".join(SHORT[m] for m in pair.split("|"))


def main() -> None:
    inside = {run: load_inside(run) for run, _ in RUNS}
    reference = "ext-alpha01"  # the control models' maps of the alpha 0.1 photos: the reference row of table 1
    lines = ["# 지운 픽셀 중 일반 픽셀(watermark 밖) 비율과 shortcut 없는 기준과의 거리", "",
             "α 0.01은 Step 2 노출 k가 0개라 등록한 중단 규칙대로 멈춘 run이라 모델·점수가 없다(표에 없음).", ""]
    ks_all = inside[RUNS[0][0]]["ks"]
    lines += [(f"기준 = 대조 모델(watermark 없이 학습, 4개)이 같은 사진에서 같은 방법·같은 k로 지우는 픽셀 중 watermark 밖 비율. 사진 {inside[RUNS[0][0]]['n_photos']}장, main 모델 4개. "
               f"k {len(ks_all)}개 전부(전체 표는 아래 2)."), ""]
    lines += ["## 1. k별 일반 픽셀 비율 (일부 k)", "",
              "| 방법 | 조건 | " + " | ".join(f"k={k}%" for k in SHOW_KS) + " |", "|---|---|" + "---|" * len(SHOW_KS)]
    for m in METHODS:
        for run, label in RUNS:
            d = inside[run]
            lines.append(f"| {SHORT[m]} | {label} | " + " | ".join(f"{outside(d, 'main', m, k):.2f}" for k in SHOW_KS) + " |")
        d = inside[reference]
        lines.append(f"| {SHORT[m]} | 기준(대조 모델, {dict(RUNS)[reference]} 사진) | " + " | ".join(f"{outside(d, 'negative_control', m, k):.2f}" for k in SHOW_KS) + " |")
    lines += ["", "## 거리 (작을수록 기준에 가까움)", "", "| 조건 | " + " | ".join(SHORT[m] for m in METHODS) + " | 평균 |", "|---|" + "---|" * (len(METHODS) + 1)]
    dist = {}
    for run, label in RUNS:
        total, per = distance(inside[run])
        dist[run] = total
        lines.append(f"| {label} | " + " | ".join(f"{per[m]:.3f}" for m in METHODS) + f" | {total:.3f} |")
    closest = min(dist, key=dist.get)
    lines += ["", f"가장 가까운 조건: {dict(RUNS)[closest]}", ""]
    lines += ["## 2. 전체 k의 일반 픽셀 비율", "", "| 조건 | 방법 | 구분 | " + " | ".join(str(k) for k in ks_all) + " |", "|---|---|---|" + "---|" * len(ks_all)]
    for run, label in RUNS:
        for m in METHODS:
            for role, name in (("main", "main"), ("negative_control", "기준")):
                lines.append(f"| {label} | {SHORT[m]} | {name} | " + " | ".join(f"{outside(inside[run], role, m, k):.2f}" for k in ks_all) + " |")
    all_flips = {run: json.loads((TABLES / f"{run}-flips.json").read_text())["flips"] for run, _ in RUNS}
    lines += ["", "## 3. 순위 뒤집힘 (k별, main 모델 4개): 모든 α를 나란히", "",
              "칸 = 뒤집힌 쌍 (Holm 보정 뒤 95% 상한 < 0, 순서가 확실한 쌍만). `-`는 뒤집힘 없음.", "",
              "| k(%) | " + " | ".join(label for _, label in RUNS) + " |", "|---|" + "---|" * len(RUNS)]
    for k in ks_all:
        cells = []
        for run, _ in RUNS:
            row = all_flips[run][str(k)]
            if "error" in row:
                cells.append("계산 불가")
                continue
            rev = "; ".join(f"{pair_name(p)} {row['margins'][p]['estimate']:+.3f} "
                            f"[{row['margins'][p]['ci95'][0]:+.3f}, {row['margins'][p]['ci95'][1]:+.3f}]"
                            for p in row["reversed_pairs"]) or "-"
            cells.append(rev)
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    total = {run: sum(len(row["reversed_pairs"]) for row in all_flips[run].values() if "error" not in row) for run, _ in RUNS}
    lines += ["", "k 39개를 모두 더한 뒤집힌 쌍 수: " + ", ".join(f"{label} {total[run]}" for run, label in RUNS) + ".", ""]
    lines += ["", "## 4. α별 k마다 뒤집힌 쌍 개수", "", "| 조건 | " + " | ".join(str(k) for k in ks_all) + " |", "|---|" + "---|" * len(ks_all)]
    for run, label in RUNS:
        f = json.loads((TABLES / f"{run}-flips.json").read_text())["flips"]
        lines.append(f"| {label} | " + " | ".join("x" if "error" in f[str(k)] else str(len(f[str(k)]["reversed_pairs"])) for k in ks_all) + " |")
    lines += ["", "## 5. \"α가 작을수록 일반 픽셀을 더 지운다\"가 방법마다 성립하는가", "",
              ("인접한 두 α(0.05→0.1, 0.1→0.2, 0.2→0.3)에서 α가 작은 쪽의 일반 픽셀 비율이 큰 쪽보다 크거나 같은 k의 수입니다. "
               "k 39개 × 3단계가 전부 성립해야 그 방법에서 성립합니다."), "",
              "| 방법 | 0.05 ≥ 0.1 | 0.1 ≥ 0.2 | 0.2 ≥ 0.3 | 성립 |", "|---|---|---|---|---|"]
    ordered = [run for run, _ in RUNS]  # smallest alpha first
    for m in METHODS:
        cells, all_ok = [], True
        for small, large in itertools.pairwise(ordered):
            holds = sum(outside(inside[small], "main", m, k) >= outside(inside[large], "main", m, k) for k in ks_all)
            cells.append(f"{holds}/{len(ks_all)}")
            all_ok = all_ok and holds == len(ks_all)
        lines.append(f"| {SHORT[m]} | " + " | ".join(cells) + f" | {'성립' if all_ok else '아니오'} |")
    lines.append("")
    out = TABLES / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
