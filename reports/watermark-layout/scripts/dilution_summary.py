"""Tables of the dilution AUC (reports/watermark-layout/scripts/dilution_auc.py -> tables/dilution/<run>.json).

    uv run python reports/watermark-layout/scripts/dilution_summary.py  -> tables/dilution/summary.md

Table 1: dilution AUC against the top-144 ordinary pixels (AUC 1 = watermark above every one of them, 0.5 = on equal
footing, < 0.5 = below), mean and 95% interval over photos (models are the cluster), for the 4 main models and the 4
negative-control models of each alpha.
Table 2: the top-288 sensitivity check, and the median rank percentile of the watermark pixels in the full ranking
(0 = top, 1 = bottom), same layout.
"""

from __future__ import annotations

import json
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "tables" / "dilution"
RUNS = (("ext-alpha01", "α 0.1"), ("ext-alpha02", "α 0.2"), ("ext-alpha03", "α 0.3"))
METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
SHORT = {"guided_backprop": "GB", "grad_cam": "GC", "integrated_gradients": "IG", "saliency": "Sal"}
NAMES = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
         "saliency": "Saliency"}


def cell(entry: dict[str, float], digits: int = 3) -> str:
    return f"{entry['mean']:.{digits}f} [{entry['lo']:.{digits}f}, {entry['hi']:.{digits}f}]"


def main() -> None:
    data = {label: json.loads((TABLES / f"{run}.json").read_text()) for run, label in RUNS}
    lines = [
        "# watermark가 상위 일반 픽셀과 희석되는가: 순위 기반 dilution AUC",
        "",
        ("watermark는 강조된 특징이다. 그래서 비교 대상은 일반 픽셀 전체가 아니라 **설명 방법이 가장 중요하다고 매긴 "
         "일반 픽셀**이다. 사진마다, 방법마다, 모델마다 픽셀을 attribution 내림차순(등록된 tie-break 포함)으로 줄 세우고 "
         "W = watermark 144픽셀, N = 일반 픽셀 중 상위 144개를 잡는다. 값은 P(rank(w)가 rank(n)보다 앞)의 W×N 평균이다."),
        "",
        "- **1** = watermark가 가장 강한 일반 픽셀 전부보다 위. watermark가 강조된 특징으로 살아 있다.",
        "- **0.5** = watermark 144픽셀이 상위 144 일반 픽셀과 같은 높이로 섞였다(둘을 합쳐 288개를 무작위로 반반 섞은 것과 같은 값).",
        ("- **0.082** = 모든 픽셀의 attribution이 교환 가능할 때(공간 편향 없음)의 기대값. 닫힌 꼴은 "
         "(n_top+1)/(2(M+1)) = 145/1762 (M = 일반 픽셀 880개). 상위 144는 '가장 강한' 표본이라 watermark가 이득이 없으면 "
         "거의 항상 진다. **0.5는 매우 엄격한 기준이고, 희석의 경계는 0.5가 아니라 대조 모델 값이다.**"),
        "",
        ("괄호는 사진 500장에 대한 95% 구간이고 모델(4개)을 cluster로 다시 뽑는다. 기준선은 같은 사진·같은 코드로 watermark "
         "없이 학습한 대조 모델 4개다. main 값이 0.5에서 대조 값 쪽으로 내려오면 watermark가 가장 강한 일반 픽셀과의 경쟁에서 "
         "밀린 것이고, 대조 값에 닿으면 일반 픽셀과 구별되지 않게 된 것이다."),
        "",
        ("**대조 모델이 0.082보다 낮은 이유.** watermark는 사진의 고정된 오른쪽 아래 12×12에 있고, 상위 144 일반 픽셀은 "
         "모델이 고른 가장 강한 표본이다. watermark 없이 학습한 모델의 attribution은 가장자리·모서리에서 작으므로 그 144픽셀이 "
         "체계적으로 진다. 그래서 기준선은 0.082가 아니라 대조 모델의 측정값(α 0.1에서 0.02~0.06)이다."),
        "",
        "## 1. dilution AUC (상위 144 일반 픽셀)",
        "",
        "| 조건 | 방법 | main | 대조 모델 | main − 대조 |",
        "|---|---|---|---|---|",
    ]
    for label in data:
        for method in METHODS:
            main_v = data[label]["roles"]["main"]["summary"][method]["auc144"]
            ctl_v = data[label]["roles"]["negative_control"]["summary"][method]["auc144"]
            lines.append(f"| {label} | {SHORT[method]} | {cell(main_v)} | {cell(ctl_v)} | {main_v['mean'] - ctl_v['mean']:+.3f} |")
    lines += ["", "## 2. 민감도: 상위 288 일반 픽셀, 그리고 전체 순위에서의 중앙 백분위", ""]
    for key, title in (("auc288", "상위 288 일반 픽셀에 대한 AUC"), ("median_pct", "watermark 픽셀의 전체 순위 중앙 백분위 (0 = 맨 위, 1 = 맨 아래)")):
        lines += [f"### {title}", "", "| 조건 | 방법 | main | 대조 모델 |", "|---|---|---|---|"]
        for label in data:
            for method in METHODS:
                main_v = data[label]["roles"]["main"]["summary"][method][key]
                ctl_v = data[label]["roles"]["negative_control"]["summary"][method][key]
                lines.append(f"| {label} | {SHORT[method]} | {cell(main_v)} | {cell(ctl_v)} |")
        lines.append("")
    lines += [
        "## 3. 결과와 읽는 법",
        "",
        *(f"- **{SHORT[m]}**: main " + " → ".join(f"{data[l]['roles']['main']['summary'][m]['auc144']['mean']:.2f}"
                                                 for l in data) +
          ", 대조 " + " / ".join(f"{data[l]['roles']['negative_control']['summary'][m]['auc144']['mean']:.3f}"
                                for l in data) for m in METHODS),
        "",
        ("모든 α·방법에서 main이 대조의 9~107배다. watermark는 일반 픽셀에 묻히지 않았다. α 방향은 방법마다 반대다: "
         "GC와 GB는 α가 커질수록 상위 일반 픽셀보다 더 위로 올라가고, IG와 Sal은 α가 커져도 더 밀린다. 엄격한 0.5 기준으로는 "
         "α 0.1에서 GC만 0.51로 0.5를 살짝 넘고 GB·IG·Sal은 0.37~0.44다."),
        "",
        "## 4. 읽는 법",
        "",
        ("α마다 main − 대조의 부호와 α에 따른 추세만 본다. α가 낮을수록 watermark가 옅다. main AUC가 α와 함께 내려가면 "
         "가장 강한 일반 픽셀과의 경쟁에서 밀리는 것이고(희석), 대조 값 0.08 근처까지 내려가면 일반 픽셀과 구별되지 않는다. "
         "0.5는 '상위 일반 픽셀과 같은 높이'라는 엄격한 기준선이고 희석의 시작점이 아니다. 사진은 앞 500장, 모델은 main 4개·대조 4개다."),
        "",
        f"사진 수 {data['α 0.1']['n_photos']}, bootstrap {data['α 0.1']['n_boot']}회, tie_seed {data['α 0.1']['tie_seed']}.",
        "",
    ]
    out = TABLES / "summary.md"
    out.write_text("\n".join(lines))
    _ = print("\n".join(lines[:40]))
    print("wrote", out)


if __name__ == "__main__":
    main()
