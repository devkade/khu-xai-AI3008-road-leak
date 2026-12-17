#!/usr/bin/env python3
"""Render a completed checker_cam_report.py report as standalone supplementary HTML."""

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

NAMES = {
    "grad_cam": "Grad-CAM", "guided_grad_cam": "Guided Grad-CAM",
    "block_random": "block random", "random": "random",
    "integrated_gradients": "Integrated Gradients", "guided_backprop": "Guided Backprop",
    "saliency": "Saliency", "grad_cam_pp": "Grad-CAM++", "score_cam": "Score-CAM",
    "grad_cam_layer3": "Grad-CAM layer3", "grad_cam_layer2": "Grad-CAM layer2",
    "grad_cam_multilayer": "Grad-CAM 여러 층 평균",
}
CONTRASTS = {
    "coarse_minus_fine": "거친 맵 평균 − 픽셀 맵 평균",
    "learned_minus_random": "모델에서 얻은 두 ranking 평균 − 무작위 두 ranking 평균",
    "interaction": "GC–Guided GC 차이 − block random–random 차이",
}


def esc(value):
    return html.escape(str(value), quote=True)


def value(number, *, points=False):
    if number is None:
        return "정의 불가"
    return f"{number * 100:+.3f}%p" if points else f"{number:.6f}"


def interval(record, *, points=False):
    return (f"{value(record['estimate'], points=points)} "
            f"[{value(record['ci95_low'], points=points)}, "
            f"{value(record['ci95_high'], points=points)}]")


def table(headings, rows):
    head = "".join(f"<th scope='col'>{esc(item)}</th>" for item in headings)
    body = "".join("<tr>" + "".join(f"<td>{esc(item)}</td>" for item in row) + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def render_run(run):
    metrics = []
    for row in run["metrics"]:
        metrics.append([
            NAMES.get(row["ranking"], row["ranking"]),
            value(row["R"]) if row["R"] is not None else "미등록",
            interval(row["CF_prob"]), interval(row["actual_prob"]),
            interval(row["common_window_response"], points=True),
            interval(row["ROADcf"]), interval(row["ROADact"]),
        ])
    prediction = run["prediction_comparison"]
    by_name = {row["ranking"]: row for row in run["metrics"]}
    check_names = {"magnitude": "크기 오차", "order": "확률 순서", "reversals": "반전 쌍"}
    checks = " · ".join(f"{esc(check_names[name])}: {'충족' if passed else '미충족'}"
                        for name, passed in prediction["checks"].items())
    pieces = [
        f"<section><h2>{esc(run['label'])}</h2>",
        (f"<p>{len(run['models'])} main 모델 · {run['n_image_pairs']:,} image pairs · "
         f"noise seed IDs {esc(', '.join(map(str, run['noise_seeds'])))}</p>"),
        f"<p>summary k(%): {esc(', '.join(map(str, run['summary_range_ks'])))}</p>",
        ("<p>확률 P와 ROAD 점수는 0–1 단위입니다. response는 actual과 counterfactual 확률 차이이며 %p로 표시합니다. "
         "대괄호는 95% 구간입니다. R은 각 ranking의 유효한 부분 삭제 사례에 대한 고정 집계점이며 구간이 없습니다. "
         "확률은 공통 summary range와 noise seed에서 평균하므로 R과 집계 대상이 다릅니다.</p>"),
        table(["Ranking", "R (조건부)", "CF P [95% 구간]", "Actual P [95% 구간]",
               "공통 구간 response [95% 구간]", "ROADcf [95% 구간]", "ROADact [95% 구간]"], metrics),
        "<h3>고정 예측과 실제 확률</h3>",
        (f"<p>여유 대비 response의 평균 절대 오차 {value(prediction['mean_absolute_ratio_error'])}; "
         f"확률 순서 Spearman {value(prediction['spearman'])}.</p><p>{checks}</p>"),
        (f"<p>잠긴 기준: 평균 절대 오차 {value(prediction['thresholds']['max_mean_error'])} 이하, "
         f"Spearman {value(prediction['thresholds']['min_spearman'])} 이상, 반전 쌍 일치입니다. "
         "충족 여부는 표시용 반올림 전 수치로 판정합니다.</p>"),
        (f"<p>고정 집계식은 R에 {value(prediction['thresholds']['slope'])}를 곱하고 "
         f"{value(prediction['thresholds']['intercept'])}를 더해 여유 대비 response를 예측한 뒤, "
         "여유를 곱해 확률 단위 response를 구합니다. 보정 입력별 원자료는 이 보조 요약에 포함하지 않습니다.</p>"),
        table(["Ranking", "예측 P", "실제 P", "예측 response", "실제 response", "예측 여유 대비 response", "실제 여유 대비 response", "절대 오차"],
              [[NAMES.get(row["ranking"], row["ranking"]),
                value(row["predicted_p_actual"]), value(row["observed_p_actual"]),
                value(row["predicted_p_actual"] - by_name[row["ranking"]]["CF_prob"]["estimate"], points=True),
                value(by_name[row["ranking"]]["common_window_response"]["estimate"], points=True),
                *[value(row[key]) for key in ("predicted_response_over_room", "observed_response_over_room", "absolute_ratio_error")]]
               for row in prediction["methods"]]),
        ("<p>여유는 1에서 CF P를 뺀 값입니다. 여유 대비 response는 확률 단위의 response를 여유로 나눈 값입니다. "
         "GC·IG를 보정에 재사용한 기준 실행은 독립적인 새 예측 검증으로 세지 않습니다.</p>"),
        (f"<p>예측 확률 순서 반전: {esc(', '.join(prediction['predicted_reversed_pairs']) or '없음')}; "
         f"실제 확률 순서 반전: {esc(', '.join(prediction['actual_reversed_pairs']) or '없음')}.</p>"),
    ]
    if run["contrasts"]:
        pieces += ["<h3>B1의 세 대비</h3>",
                   ("<p>같은 모델·image pair의 공통 구간 response로 계산한 보조 대비입니다. "
                    "방법 구성이 함께 달라지므로 모양이나 자리만의 순수한 인과 효과로 해석하지 않습니다.</p>"),
                   table(["대비", "확률 차이의 차이 [95% 구간]"],
                         [[CONTRASTS.get(row["contrast"], row["contrast"]), interval(row, points=True)]
                          for row in run["contrasts"]])]
    order = run["order"]
    pieces.append("<h3>GC–IG ROAD method order</h3>")
    if order["status"] == "computed":
        judgments = {"reversal": "순서 반전", "order preserved": "순서 유지",
                     "actual order uncertain": "actual 순서 불확실: 반전과 유지 어느 쪽도 확정하지 않음",
                     "no reversal judgment: CF uncertain": "CF 순서 불확실로 반전 판정하지 않음"}
        pieces.append(f"<p>{esc(judgments[order['judgment']])}. CF 점수 차이: {interval(order['baseline_cf'])}; "
                      f"actual 점수 차이: {interval(order['actual_difference'])}.</p>")
        pieces.append(f"<p>Order margin: {interval(order['margin']) if order['margin'] is not None else 'CF 순서 불확실로 판정하지 않음'}.</p>")
    else:
        pieces.append(f"<p>{esc(order['status'])}</p>")
    pieces.append("<p>ROAD는 정답률을 평균하며 낮을수록 충실합니다. Order margin은 CF의 method order에 부호를 맞춘 actual 점수 차이입니다. "
                  "점추정이 음수면 순서가 뒤집힌 방향이고, 95% 구간이 0을 포함하면 actual 순서는 불확실합니다. "
                  "CF 차이의 구간이 0을 포함하면 반전 판정을 하지 않습니다. 이 보조 통계는 미보정 기술 통계이며 공식 Step 9 판정을 대신하지 않습니다.</p>")
    if "multilayer" in run["run"]:
        pieces.append("<p>여러 층 평균 조건의 Guided Grad-CAM은 layer4 참조입니다.</p>")
    pieces.append(f"<details><summary>모델 목록·집계·출처</summary><p>Main 모델 IDs: {esc(', '.join(run['models']))}.</p>"
                  "<p>k와 noise seed를 먼저 평균한 뒤 모델과 image pair에 같은 가중치를 줍니다. 모델과 공통 image pair를 각각 다시 뽑고 "
                  "방법 간 짝짓음을 유지하는 crossed bootstrap으로 95% 구간을 구합니다.</p>"
                  f"<p>Run {esc(run['run'])}; delta-lock <code>{esc(run['lock_commit'])}</code>; "
                  f"bootstrap {esc(json.dumps(run['bootstrap'], ensure_ascii=False))}.</p></details></section>")
    return "\n".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verdict", type=Path, help="Native verdict JSON for a single matching run")
    args = parser.parse_args()
    raw = args.report.read_bytes()
    payload = json.loads(raw)
    if payload["analysis"] != "supplementary checker/CAM" or not payload["runs"]:
        parser.error("expected a nonempty checker_cam_report.py report")
    summary = {**payload, "runs": [{key: val for key, val in run.items() if key != "paired_means"}
                                  for run in payload["runs"]]}
    official_section = ""
    official_note = "공식 Step 8의 추정과 Step 9의 판정은 포함하지 않습니다."
    if args.verdict:
        verdict = json.loads(args.verdict.read_bytes())
        if len(payload["runs"]) != 1:
            parser.error("a native verdict requires exactly one report run")
        run = payload["runs"][0]
        if (verdict["run"], verdict["lock_commit"]) != (run["run"], run["lock_commit"]):
            parser.error("native verdict run and delta-lock must match the report")
        summary["official_verdict"] = verdict
        official_note = "공식 판정은 별도 표시하며 보조 통계가 공식 Step 8·9를 대신하지 않습니다."
        official_section = (
            "<section><h2>공식 판정</h2>"
            f"<p>Run {esc(verdict['run'])}; 상태 {esc(verdict['status'])}; "
            f"판정행 {esc(verdict.get('row') if verdict.get('row') is not None else '미정')}.</p>"
            f"<p>공식 이유: {esc(verdict['reason'])}.</p>"
        )
        if verdict.get("row") == 0:
            official_section += (
                "<p><strong>0행은 설계 미충족이며 효과가 없다는 뜻이 아닙니다.</strong> "
                "일반화 사전 등록 7절에 따라 공식 일반화 판정에서도 제외합니다. "
                "아래 크기 오차와 확률 순서 일치는 보조 비교입니다. "
                "공식 반전 성공이나 원인 귀속으로 세지 않습니다.</p>"
            )
        official_section += "</section>"
    encoded = base64.b64encode(json.dumps(summary, ensure_ascii=False, allow_nan=False).encode()).decode()
    content = "\n".join(render_run(run) for run in payload["runs"])
    figures = []
    filenames = ["joint-report.png"]
    if any(run["contrasts"] for run in payload["runs"]):
        filenames.append("cam-contrasts.png")
    for filename in filenames:
        image = base64.b64encode((args.report.parent / filename).read_bytes()).decode()
        figures.append(f'<img alt="{esc(filename)}" src="data:image/png;base64,{image}">')
    figure_section = "".join(figures)
    document = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Checker / CAM 보조 분석</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;color:#192735;background:#f5f7fa;margin:0}}
main{{max-width:1400px;margin:auto;padding:28px 20px 80px}}section{{background:white;padding:20px;margin:24px 0;border:1px solid #dce3ea;border-radius:12px}}
h1,h2,h3{{line-height:1.3}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #dce3ea}}th{{background:#f1f4f8}}code{{overflow-wrap:anywhere}}p{{overflow-wrap:anywhere}}a{{color:#175c96}}img{{max-width:100%;height:auto}}</style>
<main><h1>Checker / CAM 보조 분석 — 공통 summary range 결과</h1>
{official_section}<p>(확인됨: 완료된 점수 집계) 이 자료는 공통 summary range의 보조 통계입니다. {official_note}</p>
<p>질문은 채움으로 되돌아온 shortcut 정보가 ROAD 점수와 설명 방법 간 순서(method order)를 바꾸는지입니다. Image pair는 같은 원본 사진(clean image)과 shortcut을 넣은 사진(shortcut image)을 묶은 것입니다.</p>
<p>k는 이미지 전체 픽셀에서 지우는 비율이며, 각 ranking의 앞쪽 k% 픽셀을 지웁니다. NLI(noisy linear imputation)는 8개 이웃의 선형 조건을 풀고 저장된 noise를 더하는 채움입니다. Counterfactual imputation은 clean image에서, actual imputation은 shortcut image에서 지운 칸의 값을 구하며 남긴 칸과 저장된 noise는 공유합니다.</p>
<p>R은 지운 shortcut 신호 방향으로 되돌아온 몫(restored share)의 등록된 집계점입니다. Shortcut이 일부만 지워지고 지운 신호의 크기가 0이 아닌 모델·image pair·k 사례를 평균합니다. 각 ranking의 유효 사례가 다르며 R에는 신뢰구간이 없습니다. 공식 response는 leaked part가 noise보다 큰 k에 조건을 걸므로 이 자료의 공통 구간 response와 구분합니다.</p>
<p><a download="cam-summary.json" href="data:application/json;base64,{encoded}">요약 JSON 내려받기 (모델·image pair별 표 제외)</a></p>
{content}<section><h2>생성 그림</h2><p>그림의 response 축은 확률 단위입니다. 0.01은 표의 1%p에 해당합니다. R과 response의 집계 대상이 다르므로 이 산점도만으로 같은 사례에서의 변화나 인과관계를 추정하지 않습니다. Random은 등록된 R이 없어 산점도에서 제외됩니다.</p><p>오른쪽 그림의 CF sign은 CF에서 GC와 IG의 ROAD 점수 차이 부호입니다. −1이면 GC 점수가 IG보다 낮습니다. Order margin이 음수면 순서가 뒤집힌 방향이며, 구간이 0을 포함하면 actual 순서는 불확실합니다.</p>{figure_section}</section><details><summary>원본 식별자</summary>
<p>분석기의 원문 주석과 반올림 전 수치는 내려받은 요약 JSON에 보관합니다.</p>
<p>Source report.json SHA-256: <code>{hashlib.sha256(raw).hexdigest()}</code></p></details></main></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
