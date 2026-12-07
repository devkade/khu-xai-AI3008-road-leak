"""reports/<run>/README.md of one run of the watermark layout / alpha experiments, from the tables of this report.

    uv run python reports/watermark-layout/scripts/run_readme.py wl-corners --dest /path/to/run-branch-worktree

Writes <dest>/reports/<run>/README.md plus tables/compare.md and figures/vs_baseline/ (side by side with the base run, or
with the whole alpha series for an alpha run), by calling summarize_layouts.py. The one-line summary is built from the
run's own JSON files; the explanations are typed here once per run. Nothing about a run's result is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_summary import READING

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
SUMMARY_SCRIPT = HERE / "summarize_layouts.py"
EXP_REPORT = "https://github.com/devkade/khu-xai-AI3008-road-leak/tree/exp/watermark-layout/reports/watermark-layout"
METHODS = ("guided_backprop", "grad_cam", "integrated_gradients", "saliency")
SHORT = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "IG", "saliency": "Saliency"}

LAYOUT_TEXT = {
    "wl-corners": ("가. 6×6 조각 4개(네 모서리)", "layout", "네 모서리 (0,0) (0,26) (26,0) (26,26)에 6×6 조각 4개. 144픽셀, 자홍, α 0.3, pc=100%, 위치는 모든 사진에서 같음."),
    "wl-grid": ("나. 3×3 조각 16개(4×4 격자)", "layout", "시작 위치 2·10·18·26의 4×4 격자에 3×3 조각 16개(조각 하나가 Grad-CAM 8×8 칸 하나 안에 들어감). 144픽셀, 자홍, α 0.3, pc=100%."),
    "wl-dots": ("다. 1×1 점 144개", "layout", "`random.Random(11)`로 한 번 뽑아 고정한 1×1 점 144개. 자홍, α 0.3, pc=100%."),
    "ext-alpha01": ("α 0.1", "alpha", "12×12 한 덩어리, 오른쪽 아래, 단색 자홍, pc=100%, α 0.1."),
    "ext-alpha02": ("α 0.2", "alpha", "12×12 한 덩어리, 오른쪽 아래, 단색 자홍, pc=100%, α 0.2."),
    "ext-alpha005": ("α 0.05", "alpha", "12×12 한 덩어리, 오른쪽 아래, 단색 자홍, pc=100%, α 0.05."),
}


def f3(x: float) -> str:
    return f"{x:+.3f}"


def headline(run: str) -> str:
    folder = TABLES / run
    gate = json.loads((folder / "gate.json").read_text()) if (folder / "gate.json").exists() else None
    failed = folder / "gate_failed.json"
    if failed.exists() and not (folder / "summary.json").exists():
        gates = json.loads(failed.read_text())["gates"]
        return f"gate 사전 실행에서 멈췄습니다(gate {min(gates.values()):.3f}~{max(gates.values()):.3f}, 기준 0.8). 이 조건에서는 모델이 shortcut을 배우지 못했다는 것이 결과입니다."
    summary = json.loads((folder / "summary.json").read_text())
    verdict = json.loads((folder / "verdict.json").read_text())
    main_gates = [m["gate"] for m in gate if m["role"] == "main"]
    resp = summary["by_role"]["main"]["actual-s1"]["response"]
    vi = summary["verdict_input"]
    ks = vi["summary_range_ks"]
    parts = [f"gate 통과(main {len(main_gates)}개, {min(main_gates):.3f}~{max(main_gates):.3f})",
             "response(scale 1) " + ", ".join(f"{SHORT[m]} {f3(resp[m]['estimate'])}" for m in METHODS),
             f"평균 범위 k {ks[0]}~{ks[-1]}에서 판정 {verdict['row']}행, 순서가 확실한 쌍 {len(vi['certain_pairs'])}개 중 뒤집힌 쌍 {len(vi['reversed_pairs'])}개"]
    t1t2 = folder / "t1t2.json"
    if t1t2.exists():
        t2 = json.loads(t1t2.read_text()).get("t2")
        if t2:
            parts.append(f"논문 눈금에서 뒤집힌 쌍 {len(t2['reversed_pairs'])}개")
    t3 = folder / "t3.json"
    if t3.exists():
        grids = json.loads(t3.read_text())["by_grid"]
        violations = sum(len(grids[g]["verdict"]["violation_pairs"]) for g in grids)
        parts.append(f"정답 사다리 위반 {violations}쌍")
    return ", ".join(parts) + "."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--dest", type=Path, required=True, help="worktree of the run branch")
    args = parser.parse_args()
    run = args.run
    label, kind, condition = LAYOUT_TEXT[run]
    base = args.dest / "reports" / run
    (base / "tables").mkdir(parents=True, exist_ok=True)
    if kind == "layout":
        runs = f"ext-alpha03,{run}"
        compare_args = ["--set", "layout", "--runs", runs]
        compare_label = "기준 12×12 (α 0.3, ext-alpha03)와 나란히"
    else:
        series = [r for r in ("run-002", "ext-alpha03", "ext-alpha02", "ext-alpha01", "ext-alpha005")
                  if (TABLES / r / "summary.json").exists() or r == run]
        compare_args = ["--set", "alpha", "--runs", ",".join(series)]
        compare_label = "α 0.5(주 조건, run-002), 0.3(ext-alpha03)과 이 시리즈의 다른 α 전부와 나란히"
    subprocess.run([sys.executable, str(SUMMARY_SCRIPT), *compare_args, "--out", str(base)], check=True, capture_output=True)
    shutil.rmtree(base / "figures" / "vs_baseline", ignore_errors=True)  # figures of an earlier version of this script
    only = "0_summary,7_rank_slope,9_ladder_scores,8_verdict_grid," + ("10_examples_layout,5_trend_layout" if kind == "layout" else "11_examples_alpha,6_trend_alpha,12_wm_inside")
    subprocess.run([sys.executable, str(HERE / "visual_summary.py"), "--out", str(base / "figures" / "overview"), "--only", only], check=True, capture_output=True)
    if kind == "layout":
        shutil.copy(HERE.parent / "figures" / "0_layouts.png", base / "figures" / "overview" / "0_layouts.png")
    body = (base / "tables" / "compare.md").read_text().split("\n")[2:]
    compare = "\n".join("#" + line if line.startswith("#") else line for line in body)  # sections go one level down
    own = (base / "tables" / "summary.md").exists()

    if kind == "layout":
        report_line = f"- 종합 보고서: [reports/watermark-layout]({EXP_REPORT}) (`exp/watermark-layout` 브랜치)."
    else:
        report_line = (f"- 이 run은 12×12 한 덩어리의 α만 바꾼 것입니다. 배치 실험의 종합 보고서: "
                       f"[reports/watermark-layout]({EXP_REPORT}) (`exp/watermark-layout`).")
    lines = [
        f"# {run} 결과: {label}", "",
        f"**한 줄 요약.** {headline(run)}", "",
        (f"- 조건: {condition} 그 밖의 설정은 본 실험과 같고 main 모델은 4개(seed 0~3)입니다. "
         "negative control model 4개와 무워터마크 파일럿은 shortcut 없이 학습하므로 ext-alpha03의 것을 재사용했습니다."),
        report_line,
        (f"- 아래 숫자는 모두 `tables/compare.md`(`exp/watermark-layout`의 `reports/watermark-layout/tables/`에 있는 이 run과 비교 run의 JSON에서 "
         f"`scripts/summarize_layouts.py`가 만듦)와 `tables/summary.md`(이 브랜치의 `scripts/summarize.py`가 `out/{run}/`에서 만듦)에서 옮겼습니다."),
        "- 결론의 범위는 이 조건(pc=100%, σ 0.01, 평가 사진 1000장, main 모델 4개)입니다.", "",
    ]
    if run == "wl-dots":
        lines += [
            "## Step 2 노출 미달과 면제 (탐색적 결과)", "",
            ("모델 없는 사전 확인(Step 2)에서 watermark 칸부터 지우는 ranking의 exposure k가 1개뿐이었습니다(기준 10개 이상). "
             "본 실험 규칙은 이때 실패로 끝내고 팀과 검토하라고 합니다. 리드 지침의 중단 조건이 gate 사전 실행뿐이어서 "
             "`WAIVE_EXPOSURE=1`(코드 `b7c66a9`, 기본 꺼짐)로 면제하고 끝까지 돌렸습니다. 면제 뒤 Step 3 파일럿과 gate는 통과했습니다. "
             "이 run은 **기준 규칙의 사전 확인을 통과하지 못한 탐색적 결과**입니다. 같은 이유로 분석 요약(`analysis/summary.json`)의 `missing_exposure`에 shortcut-first가 들어 있어, "
             "negative control model의 shortcut-first ranking response는 측정되지 않았고 random ranking 하나만 측정했습니다."), "",
        ]
    overview = ["0_layouts", "10_examples_layout", "5_trend_layout"] if kind == "layout" else ["11_examples_alpha", "6_trend_alpha", "12_wm_inside"]
    overview += ["7_rank_slope", "9_ladder_scores", "8_verdict_grid"]
    lines += ["## 그림: 이 run을 다른 조건과 나란히 (`scripts/visual_summary.py`가 `exp/watermark-layout`의 표 JSON에서 만듦)", "",
              "![0_summary](figures/overview/0_summary.png)", "", f"읽는 법: {READING['0_summary']}", ""]
    for name in overview:
        reading = READING.get(name, "파란 선은 Grad-CAM(layer4)의 4×4 칸 경계(칸 하나가 8×8 픽셀)입니다.")
        lines += [f"![{name}](figures/overview/{name}.png)", "", f"읽는 법: {reading}", ""]
    lines += [f"## 표: {compare_label}", "", compare.rstrip(), ""]
    if own:
        lines += [
            f"## 이 run의 그림 (`scripts/make_figures.py`가 `out/{run}/`에서 만듦)", "",
            "![curves by fill](figures/1_curves_by_fill.png)", "",
            "읽는 법: ROAD 정답률을 k에 대해 그린 것(fill마다 한 선). 빨간 실선(기존 ROAD)과 검은 선(counterfactual) 사이가 leaked part의 효과입니다.", "",
            "![scores](figures/2_scores.png)", "", "![responses](figures/3_responses.png)", "",
            "![order margins](figures/4_order_margins.png)", "", "![example fills](figures/5_example_fills.png)", "",
            "예시 채움은 delta-lock 뒤 이 run의 Step 7 코드로 만든 것이고 모델에 들어가지 않습니다.", "",
        ]
    lines += [
        "## 한계", "",
        "- main 모델 4개라 모델 사이 변동이 거칠게만 잡힙니다. 기준 12×12와 α 0.5 주 조건은 12개입니다.",
        "- 비교 run마다 평균 범위(summary range)가 달라서 response 차이에는 k 범위 차이도 섞입니다.",
        "- delta-lock 태그는 Moana의 로컬 bare 저장소에만 있고 GitHub에는 올리지 않았습니다(`exp/watermark-layout`과 `run/*` 브랜치만 push).",
        *(["- α 0.5 주 조건(run-002)은 정답 사다리를 등록하지 않은 run이라 사다리 표에 없습니다. α 0.3의 사다리는 같은 모델의 t3-alpha03 run 결과입니다."]
          if kind == "alpha" else []),
        *(["- 이 run의 \"채움 없는\" 사다리 기준 점수(t3_nofill)는 GPU가 다른 run에 묶여 CPU에서 계산했습니다(float32 모델 입력은 같고 연산 장치만 다름)."]
          if run == "ext-alpha01" else []), "",
    ]
    (base / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {base / 'README.md'}")


if __name__ == "__main__":
    main()
