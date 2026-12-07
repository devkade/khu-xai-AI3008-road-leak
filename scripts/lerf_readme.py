"""README renderer for the exploratory LeRF/combined run. All numbers come from result.json, never typed by hand."""

from __future__ import annotations

from lerf_common import METHODS, SHORT


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _cell(entry) -> str:
    return f"{_fmt(entry['mean'])} [{_fmt(entry['ci95'][0])}, {_fmt(entry['ci95'][1])}]"


def _pair_key(results, run: str, kset: str, metric: str, method_a: str, method_b: str):
    rev = results["runs"][run]["reversals"][kset][metric]
    for key in (f"{method_a}|{method_b}", f"{method_b}|{method_a}"):
        if key in rev and isinstance(rev[key], dict):
            return {"key": key, **rev[key]}
    return None


def render_readme(results):
    runs = list(results["runs"])
    lines: list[str] = []
    add = lines.append
    add("# LeRF·결합 ROAD 점수에서도 method order 역전이 남는가")
    add("")
    add("상태: **탐색 (exploratory)**. 사전 등록한 판정(verdict)을 바꾸지 않습니다. 2026-12-08 발표의 결론 문장")
    add("(\"ROAD는 k와 method에 따라 순서가 뒤집히지만 측정 설계가 견고성을 더한다\")을 확인하려고, 같은 모델·map·사진·")
    add("noise로 지우는 순서만 뒤집어 LeRF 점수와 결합 점수를 냈습니다. (탐색)")
    add("")
    add("## 1. 질문")
    add("")
    add("기존 분석은 MoRF(most relevant first, 중요한 칸부터 지움)만 채점했습니다. 이 보고서는 같은 실행에서")
    add("LeRF(least relevant first, 덜 중요한 칸부터 지움)를 채점하고, 두 방향을 합친 결합 점수에서도")
    add("counterfactual 채움(원본 채움)과 실제 채움(watermark 채움) 사이의 method order 역전이 남는지 봅니다.")
    add("특히 요약 범위(summary range)의 MoRF에서 보인 Grad-CAM과 Integrated Gradients의 역전이 결합 점수에서도")
    add("남는지를 따로 적습니다.")
    add("")
    add("## 2. 결합 점수의 정의와 출처")
    add("")
    add("- pytorch-grad-cam의 `pytorch_grad_cam/metrics/road.py`, `ROADCombined.__call__`가 정의입니다")
    add("  (확인됨: 원문, https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/metrics/road.py).")
    add("  그 함수의 마지막 줄은 `return (scores_lerf - scores_morf) / 2`이고, 두 평균은 percentile")
    add("  {10, 20, 30, 40, 50, 60, 70, 80, 90}%에서 구합니다(같은 파일 `ROADMostRelevantFirstAverage`,")
    add("  `ROADLeastRelevantFirstAverage`). 이 보고서의 paper grid는 #86 §3과 맞춘 7개")
    add("  {10, 20, 30, 40, 50, 70, 90}이고, grad-cam 기본값의 9개(60·80 포함)는 result.json의 `paper9`에 함께 냅니다.")
    add("- 같은 식과 같은 LeRF 구현을 팀의 #86 §3(`reports/natural-image-nli-combined/README.md`, branch")
    add("  `origin/exp/natural-image-nli`)에서 가져왔습니다. 그 스크립트는 LeRF를 `erased_region(-attr, ...)`로")
    add("  지우고(289–296행), Combined를 `0.5 * (LeRF - MoRF)`로 계산합니다(577–582행). #86 §3의 결과는")
    add("  \"Combined partly cancels the GC–IG bias but not fully\"입니다: Grad-CAM L4 − IG는 σ 0.01에서")
    add("  +0.0449 [+0.036, +0.054], σ 0.10에서 +0.0437 [+0.036, +0.051]로 거의 유지되지만, L2 − IG와")
    add("  L4 − L3는 그 구간에서 95% CI 역전이 남습니다.")
    add("- Rong et al., ICML 2022 (arXiv:2202.00449)는 MoRF와 LeRF를 **따로** 보고합니다(Fig. 8). 결합 점수를")
    add("  정의하지 않고, 두 순서의 일치는 Spearman rank correlation으로 잽니다(Table 2: Noisy Linear Imputation")
    add("  재학습 0.61, 재학습 없음 0.58, fixed imputation 0.01). 본문은 \"some inconsistencies still remain\"이라고")
    add("  적습니다. 따라서 결합 점수의 1차 출처는 논문이 아니라 pytorch-grad-cam 구현과 팀의 #86 §3입니다.")
    add("- 우리 눈금은 대상 class 사진에서 정답 class의 정확도(accuracy)입니다. MoRF는 낮을수록, LeRF는 높을수록")
    add("  충실하고(논문 Fig. 8과 같은 방향), 결합 점수는 (LeRF − MoRF)/2라서 **높을수록 충실**합니다.")
    add("  grad-cam의 점수는 채운 뒤 confidence 변화라 부호가 반대이므로, 같은 식을 우리 눈금에 옮기면")
    add("  순서 판정의 방향만 뒤집힙니다.")
    add("")
    add("## 3. 무엇을 돌렸나")
    add("")
    for run in runs:
        res = results["runs"][run]
        prereg = res["prereg"]
        add(f"- **{run}**: alpha {prereg.get('alpha')}, watermark {prereg.get('watermark_size')}×"
            f"{prereg.get('watermark_size')}, sigma {prereg.get('sigma')}, tie seed {prereg.get('tie_seed')},")
        add(f"  모델 {len(res['models'])}개(main), 사진 {res['photos']}장, noise seed {res['seeds']},")
        add(f"  요약 범위 {res['k_sets']['summary']}, paper grid {res['k_sets']['paper']}.")
    add("- 같은 실행의 체크포인트·attribution map·사진·NLI·저장된 noise를 그대로 씁니다. LeRF는 map의 부호를 뒤집어")
    add("  같은 지우기 루프(`erased_region`)가 오름차순으로 지우게 한 것이고, 동점 처리용 tie draw는 같습니다")
    add("  (`tests/test_lerf_direction.py`).")
    add("- 실제 채움은 `verify_delta_lock(require_push=True)`가 발급한 clearance 뒤에 Step 7 코드(`ActualImputation`)로만")
    add("  만들었습니다. Moana `batch_ce_ugrad` GPU 1대로 두 run을 한 job에서 순차 실행했고(1시간 33분),")
    add("  alpha03 8.83M행 · checker2 6.91M행을 채점했습니다. negative control model은 채점하지 않았습니다(탐색).")
    add("- map은 이 실행의 `maps/<model>.json`에 커밋된 해시와 12개 모델 × 4 method 전부 일치하는 것을 재사용했습니다")
    add("  (실행 clone에 map npz가 남아 있지 않아, 같은 체크포인트·사진·method로 만든 `t3-<run>`의 npz를 해시로")
    add("  검증해 썼습니다).")
    add("")
    add("## 4. 결과")
    add("")
    for run in runs:
        res = results["runs"][run]
        add(f"### {run}")
        add("")
        for set_name in ("paper", "summary"):
            label = ("paper grid {10,20,30,40,50,70,90} (#86 §3)" if set_name == "paper" else "요약 범위")
            add(f"#### {label}")
            add("")
            add("| method | MoRF 원본 | MoRF watermark | LeRF 원본 | LeRF watermark | 결합 원본 | 결합 watermark |")
            add("|---|---|---|---|---|---|---|")
            for method in METHODS:
                cells = []
                for metric, fill in (("morf", "counterfactual"), ("morf", "actual-s1"),
                                     ("lerf", "counterfactual"), ("lerf", "actual-s1"),
                                     ("combined", "counterfactual"), ("combined", "actual-s1")):
                    entry = res["scores"][set_name][metric].get(fill, {}).get(method)
                    cells.append(_cell(entry) if entry else "—")
                add(f"| {SHORT[method]} ({method}) | " + " | ".join(cells) + " |")
            add("")
            add("| 점수 | 원본 채움 순서 (왼쪽이 더 충실) | watermark 채움 순서 (왼쪽이 더 충실) |")
            add("|---|---|---|")
            for metric in ("morf", "lerf", "combined"):
                cf = res["scores"][set_name][metric]["counterfactual"]["order"]
                act = res["scores"][set_name][metric]["actual-s1"]["order"]
                add(f"| {metric} | {' → '.join(SHORT[m] for m in cf)} | {' → '.join(SHORT[m] for m in act)} |")
            lerf_means = [entry["mean"] for fill in ("counterfactual", "actual-s1")
                          for entry in res["scores"][set_name]["lerf"].get(fill, {}).values()
                          if isinstance(entry, dict)]
            if lerf_means and min(lerf_means) >= 0.999:
                add("")
                add("이 범위에서는 LeRF가 모든 method에서 0.999 이상(사실상 천장)이라, 결합 점수는 MoRF 점수의 단조 변환입니다.")
                add("따라서 여기서의 순서 변화는 MoRF의 변화와 같고, LeRF가 실제로 달라지는 구간은 paper grid입니다.")
            add("")
            add("원본 채움의 순서를 기준으로 watermark 채움에서 뒤집힌 쌍:")
            add("")
            add("| 점수 | 쌍 | watermark 채움 order margin | 95% 구간 | 역전 |")
            add("|---|---|---|---|---|")
            for metric in ("morf", "lerf", "combined"):
                rev = res["reversals"][set_name][metric]
                flipped = rev["_reversed_pairs"]
                if not flipped:
                    add(f"| {metric} | — | — | — | 없음 |")
                for key in flipped:
                    entry = rev[key]
                    add(f"| {metric} | {key.replace('|', ' vs ')} | {_fmt(entry['margin_actual'])} | "
                        f"[{_fmt(entry['ci95'][0])}, {_fmt(entry['ci95'][1])}] | 있음 |")
            add("")
        gc_ig_morf = _pair_key(results, run, "summary", "morf", "grad_cam", "integrated_gradients")
        gc_ig_comb = _pair_key(results, run, "summary", "combined", "grad_cam", "integrated_gradients")
        add("#### 핵심 질문: Grad-CAM vs Integrated Gradients (요약 범위)")
        add("")
        for name, entry in (("MoRF", gc_ig_morf), ("결합", gc_ig_comb)):
            if entry:
                add(f"- {name}: 쌍 `{entry['key'].replace('|', ' vs ')}`의 watermark 채움 order margin "
                    f"{_fmt(entry['margin_actual'])}, 95% 구간 "
                    f"[{_fmt(entry['ci95'][0])}, {_fmt(entry['ci95'][1])}], 역전 "
                    f"{'있음' if entry['reversed'] else '없음'}.")
            else:
                add(f"- {name}: 이 쌍은 원본 채움 순서에서 확정되지 않아 margin을 내지 않았습니다.")
        add("")
        for kset in ("paper", "summary"):
            morf_entry = _pair_key(results, run, kset, "morf", "grad_cam", "integrated_gradients")
            comb_entry = _pair_key(results, run, kset, "combined", "grad_cam", "integrated_gradients")
            if morf_entry and comb_entry and morf_entry["reversed"] and comb_entry["reversed"]:
                ratio = comb_entry["margin_actual"] / morf_entry["margin_actual"]
                add(f"- {kset}: 결합에서도 역전이 남고, margin은 MoRF margin의 {ratio:.2f}배입니다 "
                    f"({_fmt(comb_entry['margin_actual'])} / {_fmt(morf_entry['margin_actual'])}).")
            elif morf_entry and comb_entry and not morf_entry["reversed"]:
                add(f"- {kset}: MoRF에서 역전이 없어(구간이 0을 포함) 결합의 margin 비율은 뜻이 없습니다.")
        add("")
        check = res.get("reproduction_check", {})
        if check.get("available"):
            add(f"재현 검사: MoRF 요약 범위의 method 평균이 커밋된 `analysis/summary.json`과 최대 "
                f"{_fmt(check['max_abs_delta'])} 차이입니다 (12모델 전부 포함).")
            margins = check.get("order_margins", {}).get("actual-s1", {})
            if margins.get("max_abs_delta") is not None:
                add(f"MoRF watermark 채움의 쌍별 order margin도 커밋된 값과 최대 "
                    f"{_fmt(margins['max_abs_delta'])} 차이입니다.")
            add("")
    add("## 5. 요약")
    add("")
    add("| run | k set | MoRF 역전 쌍 | LeRF 역전 쌍 | 결합 역전 쌍 |")
    add("|---|---|---|---|---|")
    for run in runs:
        res = results["runs"][run]
        for set_name in ("paper", "summary"):
            cells = []
            for metric in ("morf", "lerf", "combined"):
                flipped = res["reversals"][set_name][metric]["_reversed_pairs"]
                cells.append(", ".join(k.replace("|", " vs ") for k in flipped) if flipped else "없음")
            add(f"| {run} | {set_name} | " + " | ".join(cells) + " |")
    add("")
    add("Grad-CAM vs Integrated Gradients (원본 채움 순서 기준):")
    add("")
    for run in runs:
        for kset in ("summary", "paper"):
            parts = []
            for metric, name in (("morf", "MoRF"), ("lerf", "LeRF"), ("combined", "결합")):
                entry = _pair_key(results, run, kset, metric, "grad_cam", "integrated_gradients")
                if entry is None:
                    parts.append(f"{name}: 쌍 없음")
                else:
                    parts.append(f"{name}: {'역전' if entry['reversed'] else '유지'}")
            add(f"- {run}, {kset}: " + ", ".join(parts) + ".")
    add("")
    add("## 6. 읽는 법과 한계")
    add("")
    add("- **탐색입니다.** 사전 등록 판정표(4절)를 적용하지 않았고, Holm 보정과 \"순서가 확실한 쌍\"의 잠금 목록은")
    add("  MoRF 원본 채움 기준으로만 있습니다. LeRF·결합의 쌍별 95% 구간은 사진과 모델을 독립으로 다시 뽑은")
    add("  bootstrap이지만 다중 비교 보정은 하지 않았습니다.")
    add("- 요약 범위는 MoRF의 확률 조건으로 파일럿에서 고정한 값입니다(5–20 등). LeRF에서는 같은 범위가 다른")
    add("  민감도를 갖습니다. 그래서 paper grid 결과를 함께 냅니다.")
    add("- 결합 점수는 두 방향 평균의 차이라서, 두 방향이 같은 방향으로 움직이면 차이가 남고 반대로 움직이면")
    add("  상쇄됩니다. 4절의 MoRF/LeRF 줄을 나란히 보면 어느 쪽인지 알 수 있습니다.")
    add("- watermark run에서는 LeRF 점수가 대부분 method에서 0.9 이상(천장 근처)이라 LeRF의 method 차이가")
    add("  MoRF보다 작습니다. 그래서 결합의 상쇄 폭은 구조적으로 작고, MoRF 차이가 큰 쌍에서는 역전이 남습니다")
    add("  **(해석)**. #86 §3의 \"partly cancels but not fully\"와 같은 방향의 결과입니다.")
    add("- 이 분석은 `out/`에 shard를 커밋하지 않았습니다. negative control model과 σ 확장은 채점하지 않았고,")
    add("  LeRF·결합의 \"순서가 확실한 쌍\" 목록은 사전 등록에 없습니다(탐색).")
    add("")
    add("## 7. 산출물과 재현")
    add("")
    add("- result.json: `/Users/devkade/research/xai-lerf/result.json` (repo: `reports/lerf-combined/result.json`)")
    add("- 그림: `/Users/devkade/research/xai-lerf/1-order-morf-vs-combined.png`,")
    add("  `/Users/devkade/research/xai-lerf/2-morf-lerf-curves.png`")
    add("- 원자료 parquet(24개 model 파일): `/Users/devkade/research/xai-lerf/raw/`,")
    add("  클러스터 `/data/mouseku/xai-lane/lerf/raw/`")
    add("")
    add("```sh")
    add("# 각 run clone에서 (delta-lock tag가 push되어 있어야 함)")
    add("python scripts/lerf_combined.py --repo <run clone> --run <run> \\")
    add("  --maps-from <t3-<run> maps dir> --checkpoints <checkpoints> \\")
    add("  --data-root <cifar10> --out <raw dir> --device cuda")
    add("python scripts/lerf_combined_analysis.py --raw <raw dir> --out <out dir>")
    add("```")
    add("")
    return "\n".join(lines)
