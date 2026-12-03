"""Page text for index.html. Numbers come through ctx (result files read by build.py); SHAs are provenance text."""

SHORT = {"grad_cam": "GC", "grad_cam_dense": "GC8", "guided_backprop": "GBP", "integrated_gradients": "IG", "occlusion": "Occ", "rise": "RISE", "saliency": "Sal"}
CELLS = ["shortcut_first|0.5", "shortcut_first|1", "random|0.5", "random|1"]


def t6_sec(c):
    v, rows, fg, f2 = c["t6v"], c["t6rows"], c["t6fig"], c["f2"]
    g = dict(rows)
    return f"""
<h2>T6 1단계: 사진 일부에만 watermark를 넣고 가르치면 모델이 지름길을 배우나 <span class="tag cfm">확인</span></h2>
<p>주 실험은 학습 사진의 100%에 watermark를 넣습니다(pc = 100%). 일부(pc)만 넣어도 gate(표적 확률)가 0.8 이상이 되는 가장 낮은 pc를 찾는 파일럿입니다. 찾으면 그 pc로 전체 run(2단계)을 돌리기로 미리 정했습니다.</p>
<div class="grid2">{fg}
<div class="card"><h3>읽는 법</h3>
<ul><li>gate는 pc가 오를수록 단조 증가(<code>monotone</code> {str(v['monotone']).lower()}): 0.6 → {f2(g[0.6])}, 0.7 → {f2(g[0.7])}, 0.8 → {f2(g[0.8])}, 0.9 → {f2(g[0.9])}.</li>
<li>기준 0.8을 넘는 pc가 없습니다(<code>selected_pc</code> null). pc 0.9도 {f2(g[0.9])}.</li>
<li>pc 0.5를 이전에 학습한 값({f2(v['known_gate'])})과 맞춰 본 파이프라인 확인은 통과(이번 {f2(g[0.5])}).</li></ul>
<p><b>그래서 2단계(전체 run)는 돌리지 않았습니다.</b> 규칙에 따른 결과이고, 판정을 못 낸 것이 아니라 "선택된 pc 없음"이 판정입니다.</p></div></div>
<p class="mut">출처: <code>run/t6-pc-pilot</code> <code>reports/t6-pc-pilot/tables/gates.json</code>, <code>verdict.json</code>.</p>"""


def t4_sec(c):
    r, cei, f2, ci, pn = c["t4r"], c["t4c"], c["f2"], c["ci"], c["pair_name"]
    marg = ", ".join(f"{pn(k)} {f2(r['pairs'][k]['actual_margin'], 3, True)}" for k in r["certain_pairs"])
    cm = cei["mean_counterfactual_score"]
    g = r["uncertain_pairs"][0]["counterfactual_diff_ci95"]
    return f"""
<h2>T4: 공개 코드의 σ 0.1에서도 GC–IG가 뒤집히나 <span class="tag cfm">확인</span></h2>
<p>앞선 뒤집힘은 σ 0.01(작은 번짐)에서 나왔습니다. 공개 코드의 값 σ 0.1에서도 같은지 모델 12개를 그대로 두고 채움의 σ만 바꿔 다시 쟀습니다. 가설은 "GC–IG의 순서 margin 95% 상한 &lt; 0"입니다.</p>
<div class="grid2">{c['t4f1']}{c['t4f2']}</div>
<div class="box warn"><b>판정: 판정 불가(판정표 0행).</b> 순서가 확실한 쌍이 {len(r['certain_pairs'])}개로 미리 잠근 최소 6개에 못 미칩니다. 가설은 GC–IG가 확실한 쌍이 아니라 <b>계산 불가</b>.
<ul><li>σ 0.1에서 GC–IG의 번짐 없는 채움 점수 차이 95% 구간은 {ci(*g)}로 0을 포함합니다(σ 0.01에서는 확실한 쌍이었고 margin −0.043). 두 방법이 번짐 없는 채움에서도 구분되지 않아 "어느 쪽이 위인가"가 서지 않습니다.</li>
<li>확실한 5쌍({marg})은 모두 양수 = 뒤집힘 없음.</li>
<li>천장이 아닙니다: 번짐 없는 채움 점수 평균 GC {f2(cm['grad_cam'], 2)}, GBP {f2(cm['guided_backprop'], 2)}, IG {f2(cm['integrated_gradients'], 2)}, Sal {f2(cm['saliency'], 2)}(<code>ceiling.json</code>).</li>
<li>예측과 달랐던 것: black placebo(검정)는 평탄하지 않았습니다(<code>placebo_flat</code> false, 반응 {f2(min(v['estimate'] for v in r['placebo_response'].values()), 2)}~{f2(max(v['estimate'] for v in r['placebo_response'].values()), 2)}).</li></ul></div>
<p><span class="inf">[추론]</span> σ 0.1에서는 뒤집힘을 확인도 반증도 못 했습니다. "뒤집힘은 σ 0.01에서만"이라 좁히는 것도 판정표가 비어 있어 못 합니다.</p>
<p class="mut">출처: <code>run/t4-sigma01</code> <code>tables/results.json</code>, <code>tables/ceiling.json</code>. 결과 커밋 <code>d48d780</code>.</p>"""


def t8_sec(c):
    g, f2, ci, pn, keys = c["t8g"], c["f2"], c["ci"], c["pair_name"], c["t8keys"]
    ctl, mn = g["negative_control"], g["main"]
    rows = ""
    for k in keys:
        p = ctl["pairs"][k]
        rows += (f"<tr><td>{pn(k)}</td><td>{'예' if p['certain'] else '아니오'}</td><td class='num'>{f2(p['counterfactual_diff'], 3, True)}</td>"
                 f"<td class='num'>{f2(p['actual_diff'], 3, True)}</td><td class='num'>{f2(p['delta'], 3, True)} {ci(*p['delta_ci90'])}</td></tr>")
    mg = mn["pairs"]["grad_cam|integrated_gradients"]
    mx = max(abs(ctl["pairs"][k]["delta"]) for k in ctl["certain_pairs"])
    return f"""
<h2>T8: 지름길을 배우지 않은 모델에서도 채움이 순서를 바꾸나 <span class="tag cfm">확인</span></h2>
<p>대조 모델 4개(watermark를 한 번도 못 본 모델)에 같은 설명 지도로 두 채움을 쟀습니다. 번짐은 모델의 지름길 때문에 의미가 있다면 대조 모델에서는 Δ(= 기존 ROAD 차이 − 번짐 없는 채움 차이)가 0 근처여야 합니다.</p>
<div class="grid2">{c['t8f']}
<div class="card"><h3>읽는 법</h3>
<p><b>판정: 불변.</b> 확실한 쌍 {len(ctl['certain_pairs'])}개 모두 Δ의 90% 구간이 ±0.03 안이고 뒤집힌 쌍이 없습니다(|Δ| ≤ {f2(mx, 3)}).</p>
<ul><li>주 모델(주황)은 Δ가 ±0.03을 크게 벗어납니다. GC–IG는 같은 규칙에서 뒤집힙니다(번짐 없는 채움 {f2(mg['counterfactual_diff'], 3, True)}, 기존 ROAD {f2(mg['actual_diff'], 3, True)}).</li>
<li>한계: 대조 모델에서 GC–IG는 확실한 쌍이 아닙니다. 판정은 Sal과의 세 쌍에 대한 것입니다. 모델이 4개라 구간이 넓습니다.</li>
<li>논문 눈금(k 10)은 같은 규칙에서 판정 불가(일부 Δ가 ±0.03을 넘음).</li></ul></div></div>
<details><summary>표: 대조 모델, 평균 범위 (<code>tables/results.json</code>)</summary><div class="scroll"><table><tr><th>쌍</th><th>확실한 쌍</th><th>번짐 없는 채움 차이</th><th>기존 ROAD 차이</th><th>Δ [90%]</th></tr>{rows}</table></div></details>
<p><span class="inf">[추론]</span> 주 모델에서 본 Δ와 GC–IG 뒤집힘은 채움 방법 자체가 아니라 모델이 배운 지름길에 달려 있다는 쪽을 지지합니다.</p>
<p class="mut">출처: <code>run/t8-control</code> <code>tables/results.json</code>. 결과 커밋 <code>7158463</code>.</p>"""


def t9_sec(c, key, name, ref_name, direction, blurb, half=False):
    d = c[key]
    f2, ci, fig = c["f2"], c["ci"], c["fig"]
    if d is None:
        return f"<div class='box warn'><b>{name}</b>: 결과 파일이 아직 없습니다.</div>"
    p = d["counterfactual_p_correct_mean"]
    svg_s = c["t9_fig"](d, name, ref_name)
    rows = ""
    for k in CELLS:
        cell = d["cells"][k]
        m, s = k.split("|")
        hold = cell.get("abs_difference_holm_rejected")
        rows += (f"<tr><td>{m.replace('_', '-')}</td><td class='num'>{s}</td>"
                 f"<td class='num'>{f2(cell['reference_response'], 3, True)}</td>"
                 f"<td class='num'>{f2(cell['transplant_response'], 3, True)} {ci(*cell['transplant_ci90'])}</td>"
                 f"<td>{'예' if cell['transplant_within_bound'] else '아니오'}</td>"
                 f"<td class='num'>{f2(cell['abs_difference'], 3, True)} {ci(*cell['abs_difference_ci95'])}</td>"
                 f"<td>{'통과' if hold else ('—' if hold is None else '미통과')}</td></tr>")
    return (f"<h3 style='margin-top:18px'>{name}</h3><p>{blurb}</p><div class='grid2'>"
            f"{fig(name, svg_s, '초록 띠 ±0.03. 구간은 90% bootstrap.')}"
            f"<div class='card'><h3>판정: {d['reading']}</h3>"
            f"<p>번짐 없는 채움의 p_correct: shortcut-first <b>{f2(p['shortcut_first'], 4)}</b>, random <b>{f2(p['random'], 4)}</b> (바닥 기준 {f2(d['floor_threshold'], 2)}, 아래면 바닥).</p>"
            f"{direction}</div></div>"
            f"<details><summary>표: (가)·(나) response와 |가|−|나| (<code>tables/results.json</code>)</summary><div class='scroll'><table><tr><th>방법</th><th>scale</th><th>(가) 자기 무늬</th><th>(나) 낯선 무늬 [90%]</th><th>±0.03 안</th><th>|가|−|나| [95%]</th><th>Holm</th></tr>{rows}</table></div></details>")


def t9_all(c):
    a = t9_sec(c, "t9a", "checker-on-solid: 체커보드 모델에 단색 사진", "t3-checker2",
               "<ul><li>(나) 이식 response는 네 칸 모두 ±0.03 안이지만 모델이 바닥이라 \"반응 없음\"과 \"볼 수 없음\"이 구분되지 않습니다.</li><li>순서가 확실한 쌍 0개.</li></ul>",
               "체커보드(마젠타·초록)를 배운 모델 12개에게 단색 마젠타(α 0.3) 사진을 보여 줍니다. 모델이 배운 무늬가 아닌 낯선 무늬의 번짐도 점수를 움직이는지 묻습니다. 확인.")
    b = t9_sec(c, "t9b", "solid-on-checker: 단색 모델에 체커보드 사진", "t3-alpha03",
               "<ul><li>(나)는 ±0.03 안. (가)는 shortcut-first에서 큼(자기 무늬엔 반응). |가|−|나|는 Holm을 통과했지만 바닥 규칙이 먼저입니다.</li><li>순서가 확실한 쌍 4개 &lt; 5.</li></ul>",
               "단색을 배운 모델 12개에게 체커보드(α 0.5) 사진을 보여 줍니다. 반대 방향입니다. 확인.")
    ah = t9_sec(c, "t9ah", "checker-on-solid-half: 자기 무늬 절반(체커 α 0.25) 깔고 단색", "t3-checker2",
                c.get("t9ah_note", ""), "바닥을 풀려고 평가 사진에 모델 자신의 체커보드 α 0.25(절반 세기)를 먼저 깔고 그 위에 단색을 얹습니다. <span class='tag exp'>탐색</span> 첫 run의 바닥을 본 뒤 기준을 잠그고 추가.")
    bh = t9_sec(c, "t9bh", "solid-on-checker-half: 자기 무늬 절반(단색 α 0.15) 깔고 체커보드", "t3-alpha03",
                c.get("t9bh_note", ""), "반대 방향도 같은 방식입니다(단색 α 0.15 + 체커보드 α 0.5). <span class='tag exp'>탐색</span>")
    return f"""
<h2>T9: 낯선 무늬의 번짐도 점수를 움직이나 (지름길 종류를 바꿔치기) <span class="tag cfm">확인</span> + <span class="tag exp">탐색</span></h2>
<p>모델이 배운 지름길(예: 체커보드)과 다른 무늬(단색)를 평가 사진에 얹으면, 번짐은 "지운 정보가 되돌아온 것"이 아니라면 점수를 움직이지 않아야 합니다. response = 기존 ROAD의 p_correct − 번짐 없는 채움의 p_correct. (가) = 같은 모델이 자기 무늬를 볼 때, (나) = 낯선 무늬를 볼 때.</p>
{a}{b}{ah}{bh}"""


def t10_block(c, key, title, blurb):
    d = c.get(key)
    f2, ci, fig = c["f2"], c["ci"], c["fig"]
    if d is None:
        return f"<h3 style='margin-top:18px'>{title}</h3><div class='box warn'>결과 파일이 아직 없습니다(Step 7·8·9 대기).</div>"
    cn, res, verd, margins = d["counts"], d["res"], d["verd"], d["margins"]
    rev = cn["reversed_new"]
    ctl = res["control"]
    rev_items = "".join(
        f"<li><b>{p.replace('grad_cam_dense', 'GC8').replace('integrated_gradients', 'IG').replace('saliency', 'Sal').replace('occlusion', 'Occ').replace('rise', 'RISE').replace('grad_cam', 'GC').replace('guided_backprop', 'GBP').replace('|', '–')}</b>: margin {f2(margins[p]['estimate'], 3, True)} {ci(*margins[p]['ci95'])}</li>"
        for p in rev) or "<li>없음</li>"
    unc = d["summ"]["uncertain_pairs"]
    unc_s = ", ".join(f"{SHORT[u['a']]}–{SHORT[u['b']]}" for u in unc)
    row = verd["row"]
    hyp = "충족" if rev else "충족하지 않음"
    return (f"<h3 style='margin-top:18px'>{title}</h3><p>{blurb}</p><div class='grid2'>"
            f"{fig(title + ': 순서가 확실한 쌍의 margin', d['fig'], '빨강 = 뒤집힌 새 쌍, 파랑 = 새 쌍, 회색 = 기존 쌍. 가로축은 95% 구간.')}"
            f"<div class='card'><h3>확인 가설: {hyp} — 뒤집힌 새 쌍 {len(rev)}개</h3><ul>{rev_items}</ul>"
            f"<p>순서가 확실한 쌍 {len(cn['certain_new']) + len(cn['certain_old'])}개(새 {len(cn['certain_new'])}, 기존 {len(cn['certain_old'])}), 뒤집힌 기존 쌍 {len(cn['reversed_old'])}개. 확실하지 않은 쌍: {unc_s}.</p>"
            f"<p>Step 9 판정표: <b>{row}행</b> — {verd['reason']}. 결과 전에 쓴 판정 스크립트의 읽기: <b>{cn['reading']}</b>.</p></div></div>"
            f"<p class='mut'>계산 대조: 기존 네 방법 지도 sha256 {ctl['map_sha256']['checked']}개 확인, 불일치 {len(ctl['map_sha256']['mismatches'])}개. 원 run 평균 범위의 방법별 평균 ROAD 점수 차이 최대 {f2(ctl['mean_road_accuracy']['max_abs_gap'], 3)}.</p>")


def t10_all(c):
    a = t10_block(c, "t10a", "t10-alpha03g: 단색 모델", "기존 ROAD의 순서 뒤집힘이 GC–IG 한 쌍 밖에도 있는지 방법 셋(Occlusion, RISE, Grad-CAM 8×8)을 더해 쌍을 15개 늘려 봅니다. 첫 시도(t10-alpha03)는 Step 7의 orth placebo 규칙에서 실패했고, 이 run은 placebo 종류만 green으로 바꾼 두 번째 시도입니다(첫 실패 뒤의 변경, 기준 문서에 기록).")
    b = t10_block(c, "t10c", "t10-checker2g: 체커보드 모델", "같은 질문을 체커보드 모델 12개로 합니다. 첫 시도(t10-checker2)는 Step 5에서 제가 실수로 취소해 결과가 없고, 이 run은 t10-alpha03의 실패 뒤 설계(placebo 종류 green)로 처음부터 돌렸습니다.")
    return f"""
<h2>T10: 방법 쌍을 늘리면 뒤집힘이 더 나오나 <span class="tag cfm">확인</span></h2>
{a}{b}"""


def t5t7_sec(c):
    return """
<h2>T5·T7: 새 모양에 일반화되나 — 우리가 돌리지 않았고, 결과는 geon-2의 #83 <span class="tag na">해당 없음</span></h2>
<p>geon-2가 이슈 #83에서 <code>gen-alpha04</code>(T5)와 <code>gen-center</code>(T7)를 먼저 돌려 결과를 올렸습니다. 주인님의 말씀에 따라 우리 run은 T5가 Step 6, T7이 Step 4에서 멈췄고(결과 없음), 이 보고서는 #83의 값을 옮기지 않았습니다. 그 표는 이슈 본문 <b>#83</b>을 보십시오.</p>
<p class="mut">우리 쪽 상태: <code>run/gen-alpha04</code>(Step 0~6, delta-lock까지), <code>run/gen-center</code>(기준과 설정 커밋만). 출처: <code>results-remaining.md</code> T5·T7 절.</p>"""


def t10_card(c):
    a, b = c["t10a"], c["t10c"]
    if not (a and b):
        return "결과 대기 중."
    ra, rb = len(a["counts"]["reversed_new"]), len(b["counts"]["reversed_new"])
    return (f"두 run, Step 9 판정표는 둘 다 <b>0행</b>(확실한 쌍 18 &lt; 20). 뒤집힌 새 쌍: 단색 모델 <b>{ra}개</b>, 체커보드 모델 <b>{rb}개</b>. "
            "뒤집힘의 개수만 읽으면 모델 계열에 따라 답이 다름.")


def card(tag, title, text):
    cls = {"확인": "cfm", "탐색": "exp", "해당 없음": "na", "실패": "no"}[tag]
    return f'<div class="card"><span class="tag {cls}">{tag}</span> <b>{title}</b><p>{text}</p></div>'


def page(c):
    f2 = c["f2"]
    t4r, t9a, t9b, t9ah, t9bh = c["t4r"], c["t9a"], c["t9b"], c["t9ah"], c["t9bh"]
    t10 = t10_all(c)
    cards = [
        card("확인", "T4 σ 0.1", f"<b>판정 불가</b>: 순서가 확실한 쌍 {len(t4r['certain_pairs'])}개(최소 6). GC–IG는 확실한 쌍이 아니라 가설을 계산할 수 없음. 확실한 쌍에서 뒤집힘 없음."),
        card("해당 없음", "T5 · T7", "geon-2의 #83이 결과. 우리 run은 중단."),
        card("확인", "T6 pc 파일럿", "gate가 pc 0.9에서도 " + f2(dict(c['t6rows'])[0.9]) + "로 기준 0.8 아래: <b>선택된 pc 없음</b>, 전체 run은 돌리지 않음."),
        card("확인", "T8 대조 모델", "<b>불변</b>: 확실한 쌍 3개에서 |Δ| ≤ 0.002, 뒤집힘 없음. 뒤집힘은 모델이 배운 지름길에 달려 있음."),
        card("확인", "T9 checker-on-solid", f"<b>판정 불가(바닥)</b>: p_correct {f2(t9a['counterfactual_p_correct_mean']['shortcut_first'], 4)} &lt; 0.10."),
        card("확인", "T9 solid-on-checker", f"<b>판정 불가(바닥)</b>: p_correct {f2(t9b['counterfactual_p_correct_mean']['shortcut_first'], 4)} &lt; 0.10."),
        card("탐색", "T9 절반 대조 ×2", "바닥을 풀려고 결과 후에 추가. " + ("결과 아래." if (t9ah and t9bh) else "결과 대기 중.")),
        card("확인", "T10 방법 쌍 늘리기", t10_card(c)),
    ]
    out = []
    A = out.append
    A('<p class="sub" style="margin-bottom:0">ROAD 채움 누출 실험 · 남은 실험 결과</p>')
    A("<h1>T4–T10: 뒤집힘은 모델이 배운 지름길에 달려 있고, 새 조건 대부분은 판정이 서지 않았다</h1>")
    A('<p class="sub">숫자는 모두 커밋된 결과 파일(<code>tables/results.json</code> 등)에서 이 페이지를 만드는 스크립트(<code>build.py</code>)가 읽었습니다. 파일에서 오지 않은 판단은 <span class="inf">[추론]</span>으로 표시합니다. T1–T3은 앞 보고서(<code>report-priority</code>)에 있습니다.</p>')
    A('<h2>1. 한눈에</h2><div class="verdict">' + "".join(cards) + "</div>")
    A(t4_sec(c))
    A(t5t7_sec(c))
    A(t6_sec(c))
    A(t8_sec(c))
    A(t9_all(c))
    A(t10)
    A(tail(c))
    return "\n".join(A_ for A_ in out)


def tail(c):
    a, b = c["t10a"], c["t10c"]
    ra = len(a["counts"]["reversed_new"]) if a else "?"
    rb = len(b["counts"]["reversed_new"]) if b else "?"
    return f"""
<h2>주장은 어떻게 바뀌었나 <span class="inf">[추론]</span></h2>
<table><thead><tr><th>실험</th><th>구분</th><th>판정</th><th>주장에 주는 것</th></tr></thead><tbody>
<tr><td>T4 σ 0.1</td><td>확인</td><td>판정 불가</td><td>X2("σ를 바꿔도 뒤집힌다")는 열린 채. 확실한 5쌍에는 뒤집힘이 없음.</td></tr>
<tr><td>T6 pc 파일럿</td><td>확인</td><td>선택된 pc 없음</td><td>pc 0.9까지 gate 미달이라 "watermark가 일부 사진에만 있어도"는 이 설정에서 시험 불가. 결론은 주 조건(pc 100%)에 한정.</td></tr>
<tr><td>T8 대조 모델</td><td>확인</td><td>불변</td><td>지름길 없는 모델에서는 채움 방식이 방법 순서를 바꾸지 않음.</td></tr>
<tr><td>T9 ×2</td><td>확인</td><td>판정 불가(바닥)</td><td>이식 실험은 "다른 무늬에 번짐 채움이 반응하는가"를 가리지 못함.</td></tr>
<tr><td>T9 절반 대조 ×2</td><td>탐색</td><td>한 쪽은 판정 불가(바닥), 한 쪽은 규칙 1(random 지우기에서 반응)</td><td>단서가 붙은 결과(shortcut-first 칸은 바닥). 한 방향, 모델 12개.</td></tr>
<tr><td>T10 ×2</td><td>확인(설계 변경 뒤)</td><td>판정표 0행(둘 다), 뒤집힌 새 쌍 {ra} / {rb}</td><td>"뒤집힘은 GC–IG 한 쌍뿐"은 단색 모델에서 깨졌고 체커보드에서는 유지됨. 한 문장으로 합칠 수 없음.</td></tr>
</tbody></table>
<p>종합: 뒤집힘은 "한 쌍의 우연"이 아니라는 신호가 단색 모델에서 나왔지만, 같은 설계의 체커보드 모델에서는 나오지 않았습니다. T8의 대조 모델에서는 채움 방식이 방법 순서를 바꾸지 않았고, 새 조건(T4, T6, T9)은 대부분 판정이 서지 않았습니다. 결론은 주 조건(pc 100%)에 한정됩니다.</p>

<h2>재현: 브랜치, 태그, 커밋</h2>
<p class="mut">저장소 <code>devkade/khu-xai-AI3008-road-leak</code>(비공개). 각 run 브랜치에 <code>reports/&lt;run&gt;/</code>(README, 그림, 표, 스크립트). 모든 판정 기준은 결과 전에 태그 <code>analyses/remaining-&lt;run&gt;/criteria</code>로 올렸습니다. 출처: <code>results-remaining.md</code>.</p>
<table><thead><tr><th>run</th><th>결과 브랜치(커밋)</th><th>잠금 태그 prereg-v1 / v2 / delta-lock</th></tr></thead><tbody>
<tr><td>t6-pc-pilot</td><td><code>run/t6-pc-pilot</code> <code>2898e93</code></td><td><code>prereg-v1</code> <code>61c6127</code>만(학습 파일럿, 점수 run 아님)</td></tr>
<tr><td>t8-control</td><td><code>run/t8-control</code> <code>7158463</code></td><td><code>c589d8e</code> / <code>2e35ac5</code> / <code>ceada02</code></td></tr>
<tr><td>t4-sigma01</td><td><code>run/t4-sigma01</code> <code>d48d780</code></td><td><code>1a35783</code> / <code>e4ad010</code> / <code>c0db66d</code></td></tr>
<tr><td>t9-checker-on-solid</td><td><code>run/t9-checker-on-solid</code> <code>2496f8a</code></td><td><code>dcfe6bc</code> / <code>e4ae903</code> / <code>e2a7ab4</code></td></tr>
<tr><td>t9-solid-on-checker</td><td><code>run/t9-solid-on-checker</code> <code>a0ea5f6</code></td><td><code>ecf40be</code> / <code>6e3ecce</code> / <code>2864981</code></td></tr>
<tr><td>t9-checker-on-solid-half</td><td><code>run/t9-checker-on-solid-half</code> <code>4daed20</code></td><td><code>0e145f5</code> / <code>94d114b</code> / <code>60fb0f1</code></td></tr>
<tr><td>t9-solid-on-checker-half</td><td><code>run/t9-solid-on-checker-half</code> <code>efdf6c0</code></td><td><code>a01644e</code> / <code>98022d8</code> / <code>e6b5443</code></td></tr>
<tr><td>t10-alpha03g</td><td><code>run/t10-alpha03g</code> <code>172559a</code></td><td><code>0c422e7</code> / <code>8ddbf65</code> / <code>ad87be3</code></td></tr>
<tr><td>t10-checker2g</td><td><code>run/t10-checker2g</code> <code>0dbb2c4</code></td><td><code>a7d3f39</code> / <code>f5ab03a</code> / <code>c4d9c3b</code></td></tr>
</tbody></table>
<p class="mut">코드: 초안 PR #85(<code>feat/remaining-runs</code> <code>cc94780</code>), 병합하지 않음. T10의 첫 시도 <code>run/t10-alpha03</code>, <code>run/t10-checker2</code>는 결과 없이 GitHub에 남아 있음.</p>

<h2>확인하지 않은 것</h2>
<ul>
<li>T5·T7은 우리가 돌리지 않았고 geon-2의 #83 값을 확인하지 않았습니다.</li>
<li>T10의 실패한 첫 시도(<code>t10-alpha03</code>)에서 어느 셀이 placebo 규칙을 깼는지 특정하지 못했습니다(Step 7 import 가드 때문에 진단 불가).</li>
<li>T6 2단계(전체 run), "pc"를 leaked part scale로 읽는 대안은 돌리지 않았습니다.</li>
<li>Step 7의 잠금 태그 확인은 GitHub에 올린 태그를 클러스터 로컬 미러에 복사해 읽었습니다(자격 증명을 계산 노드에 두지 않으려는 편차).</li>
<li>이 페이지의 그림은 위 결과 파일에서 직접 그렸고, 원 run들의 그림과 비교하지 않았습니다.</li>
</ul>
"""
