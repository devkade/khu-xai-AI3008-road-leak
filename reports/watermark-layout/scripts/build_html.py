"""One self-contained HTML page of the watermark layout / alpha report (figures embedded), from tables/ and figures/.

    uv run python reports/watermark-layout/scripts/build_html.py   -> reports/watermark-layout/report.html

Run visual_summary.py first. Every number in a table or a sentence comes from tables/<run>/*.json; the interpretations
are typed here and marked (해석).
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_summary import (
    ALPHAS,
    LAYOUTS,
    METHODS,
    NAME,
    READING,
    ROOT,
    ROWS,
    TABLES,
    VERDICT_ROW,
    gc_minus_ig,
    load,
    response,
    reversed_counts,
)

FIGURES = ROOT / "figures"
GITHUB = "https://github.com/devkade/khu-xai-AI3008-road-leak/tree"
CSS = """
body{font-family:-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif;max-width:1040px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.6}
h1{font-size:1.5rem;border-bottom:2px solid #222;padding-bottom:.4rem}h2{margin-top:2.2rem;font-size:1.2rem;border-bottom:1px solid #ccc;padding-bottom:.2rem}
figure{margin:1rem 0}figure img{max-width:100%;border:1px solid #ddd}figcaption{font-size:.9rem;color:#444}
table{border-collapse:collapse;margin:.8rem 0;font-size:.9rem}th,td{border:1px solid #ccc;padding:.3rem .6rem;text-align:right}th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}
.tag{font-weight:bold;color:#0a5}.tag.i{color:#a60}.box{background:#f7f7f7;border-left:4px solid #888;padding:.6rem 1rem;margin:1rem 0}small{color:#666}
"""


def img(name: str, caption: str | None = None) -> str:
    data = base64.b64encode((FIGURES / f"{name}.png").read_bytes()).decode()
    text = html.escape(caption if caption is not None else READING.get(name, ""))
    return f'<figure><img src="data:image/png;base64,{data}" alt="{name}"><figcaption>읽는 법: {text}</figcaption></figure>'


def table(head: list[str], rows: list[list[str]]) -> str:
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def f3(x: float) -> str:
    return f"{x:+.3f}"


def response_table() -> str:
    rows = []
    for _, run, label in ROWS:
        cells = []
        for m in METHODS:
            est, lo, hi = response(run, m)
            cells.append(f"{f3(est)} <small>[{lo:+.2f}, {hi:+.2f}]</small>")
        est, lo, hi = gc_minus_ig(run)
        rows.append([label, *cells, f"{f3(est)} <small>[{lo:+.2f}, {hi:+.2f}]</small>"])
    return table(["조건", *(NAME[m] for m in METHODS), "GC − IG"], rows)


def verdict_table() -> str:
    rows = []
    for _, run, label in ROWS:
        row = load(run, "verdict.json")["row"]
        n_sum, n_paper, names = reversed_counts(run)
        t3 = load(run, "t3.json")
        viol = "-" if not t3 else str(sum(len(t3["by_grid"][g]["verdict"]["violation_pairs"]) for g in ("summary_range", "paper")))
        gate = load(run, "gate.json")
        g_min = min(m["gate"] for m in gate if m["role"] == "main")
        rows.append([label, f"{g_min:.3f}", f"{row}행 ({VERDICT_ROW[row].replace(chr(10), ' ')})",
                     f"{n_sum}" + (f" ({', '.join(names)})" if names else ""), "-" if n_paper is None else str(n_paper), viol])
    return table(["조건", "main gate 최소", "판정 행", "뒤집힌 쌍(평균 범위)", "뒤집힌 쌍(논문 눈금)", "사다리 위반"], rows)


def inside_table() -> str:
    data = {run: json.loads((TABLES / "wm_precision" / f"{run}.json").read_text()) for run, _ in ALPHAS}
    rows = [[NAME[m], *(f"{data[run]['inside'][m]['5']:.2f}" for run, _ in reversed(ALPHAS))] for m in METHODS]
    return table(["k=5%, watermark 안 비율", *(f"α {alpha}" for _, alpha in reversed(ALPHAS))], rows)


DILUTION = (("ext-alpha01", 0.1), ("ext-alpha02", 0.2), ("ext-alpha03", 0.3))  # α 0.5는 caption에서 제외(측정 안 함)


def dilution_table() -> str:
    data = {run: json.loads((TABLES / "dilution" / f"{run}.json").read_text()) for run, _ in DILUTION}
    rows = []
    for m in METHODS:
        main_cells = [f"{data[run]['roles']['main']['summary'][m]['auc144']['mean']:.2f}" for run, _ in DILUTION]
        ctl_cells = [f"{data[run]['roles']['negative_control']['summary'][m]['auc144']['mean']:.3f}" for run, _ in DILUTION]
        rows.append([NAME[m], *main_cells, *ctl_cells])
    return table(["dilution AUC (1=전부 위, 0.5=같은 높이, 0.08=이득 없음)",
                  *(f"main α {alpha}" for _, alpha in DILUTION),
                  *(f"대조 α {alpha}" for _, alpha in DILUTION)], rows)


def leak_table() -> str:
    rows = []
    for _, run, label in ROWS:
        leak = load(run, "summary.json")["by_role"]["main"]["actual-s1"]["leak_to_noise"]
        rows.append([label, *(f"{leak[m]['estimate']:.2f}" for m in METHODS)])
    return table(["조건", *(NAME[m] for m in METHODS)], rows)


def main() -> None:
    gc = {label: response(run, "grad_cam")[0] for _, run, label in ROWS}
    gc_alpha = " → ".join(f"{gc[label]:+.3f}" for label in ("α 0.5 (주 조건)", "α 0.3 (기준)", "α 0.2", "α 0.1"))
    gc_layout = " → ".join(f"{response(run, 'grad_cam')[0]:+.3f}" for run, _ in LAYOUTS)
    parts = [
        f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>watermark 배치·α 실험 보고</title><style>{CSS}</style></head><body>",
        "<h1>watermark를 쪼개거나 약하게 하면 ROAD의 NLI 채움이 되살리는 shortcut은 어떻게 달라지는가</h1>",
        (f"<div class='box'><b>한 줄 결론.</b> 144픽셀 watermark를 쪼개거나 α를 낮추면 Grad-CAM의 response가 가장 먼저 줄어듭니다 "
         f"(쪼개기 {gc_layout}, α {gc_alpha}). 순위 뒤집힘은 중간 세기(α 0.3, 0.2)의 Grad-CAM 쌍에서만 났고, "
         "IG와 Saliency의 누출은 3×3 조각, α 0.1에서도 남습니다. <span class='tag'>(확인됨)</span> main 모델 4개(기준 12개), 고정 위치, pc=100% 범위.</div>"),
        img("0_summary"),
        "<h2>1. 무엇을 했나</h2>",
        ("<p>ROAD는 설명 방법이 고른 픽셀을 지우고 NLI 채움으로 메운 뒤 정답률이 떨어지는 정도로 방법을 평가합니다. 모델이 watermark를 정답 단서로 쓰면 채움이 주변에서 "
         "watermark 성분(leaked part)을 되살려 점수가 누출 정도를 잽니다. response는 같은 지운 칸에서 actual imputation(누출 포함)과 counterfactual imputation(누출 없음)의 정답 확률 차이입니다. "
         "배치(쪼개기)는 α 0.3에서, α는 12×12 한 덩어리에서 바꿨습니다.</p>"),
        table(["조건", "내용", "run"], [
            ["기준", "12×12 한 덩어리, 오른쪽 아래, α 0.3", "ext-alpha03"],
            ["가", "6×6 조각 4개(네 모서리)", "wl-corners"], ["나", "3×3 조각 16개(4×4 격자)", "wl-grid"],
            ["다", "1×1 점 144개(무작위 고정, Step 2 미달 면제, 탐색적)", "wl-dots"],
            ["α 0.5", "12×12 한 덩어리(주 조건)", "run-002"], ["α 0.2, 0.1", "12×12 한 덩어리, main 모델 4개", "ext-alpha02, ext-alpha01"]]),
        img("0_layouts", "자홍 칸이 watermark이고 파란 선은 Grad-CAM(layer4)의 4×4 칸 경계(칸 하나가 8×8 픽셀)입니다."),
        img("10_examples_layout"),
        "<h2>2. 누출 효과 (response)</h2>",
        response_table(),
        "<small>main 모델 평균, 평균 범위(summary range)에서 그 method가 exposure인 k, 95% 구간. α 0.5, 0.3은 모델 12개, 나머지는 4개.</small>",
        img("5_trend_layout"), img("6_trend_alpha"), img("11_examples_alpha"),
        "<p>누출 크기(leaked part ÷ noise, scale 1)는 α가 낮을수록 네 method 모두 줄고, 쪼갤수록 대체로 줄어듭니다(6×6의 Guided Backprop, 1×1의 Grad-CAM은 바로 앞 단계보다 큼).</p>", leak_table(),
        "<h2>3. α가 낮을수록 watermark 밖 픽셀이 선택되는가</h2>",
        ("<p>method에 따라 다릅니다. Grad-CAM과 Guided Backprop은 α가 낮을수록 밖 픽셀이 늘고, IG는 거의 그대로, Saliency는 반대입니다. 그래도 α 0.1에서 네 method 모두 무작위보다 watermark를 훨씬 많이 고릅니다 "
         "<span class='tag'>(확인됨)</span>. α 0.5와 0.3은 12개 중 앞 4개 모델로 쟀습니다.</p>"),
        inside_table(), img("12_wm_inside"),
        "<h2>3b. α가 낮을수록 watermark가 상위 일반 픽셀과 희석되는가</h2>",
        ("<p>일반 픽셀 전체가 아니라 설명 방법이 가장 중요하다고 매긴 일반 픽셀과 비교합니다. W = watermark 144픽셀, N = 일반 픽셀 중 "
         "상위 144개, 값은 P(rank(w)가 rank(n)보다 앞)의 평균입니다. 0.5는 상위 일반 픽셀과 같은 높이, 0.08은 attribution 순위에서 "
         "이득이 없을 때(교환 가능한 순열)의 기대값입니다. 기준선은 watermark 없이 학습한 대조 모델입니다. "
         "<span class='tag'>(확인됨)</span> 모든 α·방법에서 main이 대조의 9~107배로 watermark는 일반 픽셀에 묻히지 않았고, "
         "α 방향은 방법마다 반대입니다(GC·GB는 α와 함께 상승, IG·Sal은 하강).</p>"),
        dilution_table(), img("13_dilution", "점은 사진 500장 평균, 세로선은 모델 4개를 cluster로 다시 뽑은 95% 구간입니다. 빨간 선 main, 검은 선 대조 모델. 회색 점선 0.5와 갈색 점선 0.082는 각각 '상위 일반 픽셀과 같은 높이'와 '순위 이득 없음'입니다."),
        "<h2>4. 순위 뒤집힘과 판정</h2>", verdict_table(), img("7_rank_slope"), img("3_order_margins", READING.get("3_order_margins", "점이 0 아래면 뒤집힘이고 회색 칸은 순서가 불확실해 세지 않은 쌍입니다. 세로선은 95% 구간입니다.")),
        img("8_verdict_grid"),
        "<p>판정 행: 2 = 순서 바뀜, 4 = response는 있으나 순서 유지, 0 = 판정 불가(순서가 확실한 쌍 5개 &lt; 6). 4행이어도 점수는 편향되어 있습니다.</p>",
        "<h2>5. 정답이 있는 사다리</h2>", img("9_ladder_scores"),
        "<p><span class='tag'>(확인됨)</span> 위반은 어느 조건에도 없습니다. ROAD가 단계를 못 가르는 둔감만 일부 있고, 1×1 점은 두 채움 선이 겹쳐 누출이 사실상 없습니다.</p>",
        "<h2>6. 왜 그런가</h2>",
        ("<p><span class='tag i'>(해석, 분해해서 확인하지 않음)</span></p><ul>"
         "<li>누출 크기가 α와 조각 크기에 따라 줄어듭니다. 한 덩어리는 가장자리 일부가 남아 주변으로 번지고, 작은 조각은 칸째 지워지거나 주변 깨끗한 픽셀과 평균이 나서 되살릴 성분이 적다고 봅니다.</li>"
         "<li>Grad-CAM은 8×8 칸 단위로 지워서 작은 조각이 통째로 지워지기 쉽고, IG와 Saliency는 픽셀 단위라 조각 일부가 남는 경우가 계속 생긴다고 봅니다.</li>"
         "<li>α가 낮아도 response가 남는 것은 모델이 흐린 watermark에도 크게 반응하기 때문이라고 봅니다(gate 0.996 이상).</li>"
         "<li>순위 뒤집힘이 중간 세기에서 나는 것은, α 0.5는 점수가 거의 1에 붙어 순서가 보존되고 α 0.1은 누출이 작기 때문이라고 봅니다. "
         "α 0.3에서는 누출 없는 채움으로 IG가 더 좋은데 기존 ROAD에서는 IG가 더 많이 누출해서 Grad-CAM이 더 좋게 나옵니다.</li>"
         "<li>Grad-CAM response 감소는 밖 픽셀 선택과 누출 크기 감소가 함께 일으킨 것으로 보이며(α 0.5 → 0.3에서는 선택 비율이 같은데 response가 줄었음), 둘을 분해하지는 않았습니다.</li></ul>"),
        ("<h2>7. 한계와 다음 단계</h2><ul>"
         "<li>main 모델 4개(기준 12개)라 구간이 넓고, α 0.2는 순서가 확실한 쌍이 5개라 판정 0행입니다.</li>"
         "<li>1×1 점(다)은 Step 2 노출 기준 미달을 면제한 탐색적 결과입니다.</li>"
         "<li>위치는 배치마다 한 번, pc=100%, 자홍, σ 0.01만 봤습니다. 예시 사진의 기준 줄은 같은 가중치의 t3-alpha03 run에서 만들었습니다.</li>"
         "<li>α 0.1의 사다리 기준 점수(t3_nofill)는 CPU에서 계산했습니다.</li>"
         "<li>delta-lock 태그는 Moana 로컬 저장소에만 있습니다.</li>"
         "<li><span class='tag i'>(제안)</span> α 0.1, 0.2를 12개 모델로 늘리기, 같은 크기 조각의 다른 위치·뽑기, 맵 분해로 위 해석 검증.</li></ul>"),
        f"<h2>원자료</h2><p>종합 보고서 <a href='{GITHUB}/exp/watermark-layout/reports/watermark-layout'>exp/watermark-layout</a>, run 브랜치 "
        + ", ".join(f"<a href='{GITHUB}/run/{r}/reports/{r}'>run/{r}</a>" for r in ("wl-corners", "wl-grid", "wl-dots", "ext-alpha01", "ext-alpha02"))
        + "의 <code>reports/&lt;run&gt;/README.md</code>. 이 페이지는 <code>scripts/build_html.py</code>가 <code>tables/</code>와 <code>figures/</code>에서 만들었습니다.</p>",
        "</body></html>",
    ]
    out = ROOT / "report.html"
    out.write_text("\n".join(parts))
    print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
