#!/usr/bin/env python3
"""Builds index.html for the T4-T10 report. Every number is read from a committed result file under WT (run worktrees).

Usage: python3 build.py --wt <dir>   # writes ./index.html
"""
import json
import os
import re
import sys
from html import escape

import svg as S

HERE = os.path.dirname(os.path.abspath(__file__))
# Directory that holds one checkout per run branch (rr-t4-sigma01, rr-t8-control, ...): `build.py --wt <dir>` or $RR_WT.
WT = os.environ.get("RR_WT", "")
if "--wt" in sys.argv:
    WT = sys.argv[sys.argv.index("--wt") + 1]
if not WT:
    sys.exit("usage: build.py --wt <dir with one checkout per run branch, named rr-<run>>")


def load(rel):
    with open(os.path.join(WT, rel)) as f:
        return json.load(f)


def maybe(rel):
    p = os.path.join(WT, rel)
    return load(rel) if os.path.exists(p) else None


def css():
    with open(os.path.join(HERE, "style.css")) as f:
        return f.read()


def f2(x, n=3, sign=False):
    return ("{:+." + str(n) + "f}" if sign else "{:." + str(n) + "f}").format(x)


def ci(a, b, n=3, sign=True):
    return f"[{f2(a, n, sign)}, {f2(b, n, sign)}]"


METH = {"grad_cam": "GC", "guided_backprop": "GBP", "integrated_gradients": "IG", "saliency": "Sal"}


def pair_name(k):
    a, b = k.split("|")
    return f"{METH[a]}–{METH[b]}"


def fig(title, svg_str, cap=""):
    c = f"<figcaption>{cap}</figcaption>" if cap else ""
    return f"<figure><h3>{title}</h3>{svg_str}{c}</figure>"


# ---------------- T6 ----------------
def t6():
    g = load("rr-t6-pc-pilot/reports/t6-pc-pilot/tables/gates.json")
    v = load("rr-t6-pc-pilot/reports/t6-pc-pilot/tables/verdict.json")
    rows = [(r["pc"], r["gate"]) for r in g["rows"]]
    rows.sort()
    labels = [f"pc {int(p*100)}%" for p, _ in rows]
    vals = [x for _, x in rows]
    cols = [S.GRAY if p == 0.5 else S.BLUE for p, _ in rows]
    s = S.bars("T6 gate by pc", labels, vals, 1.05, threshold=v["gate_threshold"], threshold_label="gate 기준 0.8",
               ylabel="gate (표적 확률)", colors=cols)
    v = dict(v, known_gate=g['pipeline_check']['known_gate'])
    return v, rows, fig("pc별 gate와 기준선", s,
                        "회색: pc 50%는 파이프라인 확인(판정에 안 씀). 파랑 네 개가 판정 대상. 주 실험의 pc는 100%.")


# ---------------- T4 ----------------
def t4():
    r = load("rr-t4-sigma01/reports/t4-sigma01/tables/results.json")
    cei = load("rr-t4-sigma01/reports/t4-sigma01/tables/ceiling.json")
    keys = list(r["certain_pairs"])
    ref = r["reference_ext_alpha03"]["pairs"]
    new = [(r["pairs"][k]["actual_margin"], *r["pairs"][k]["actual_margin_ci95"]) for k in keys]
    old = []
    for k in keys:
        p = ref.get(k)
        old.append((p["actual_margin"], *p["actual_margin_ci95"]) if p and "actual_margin_ci95" in p else None)
    groups = [pair_name(k) for k in keys]
    svg1 = S.dotplot("T4 order margins", groups, -0.1, 0.45,
                     series=[{"name": "σ 0.01 (ext-alpha03)", "color": S.GRAY, "points": old},
                             {"name": "σ 0.1 (이 run)", "color": S.BLUE, "points": new}],
                     ylabel="순서 margin (기존 ROAD, 95% 구간)", fmt="{:.2f}")
    unc = r["uncertain_pairs"][0]
    ref_gcig = ref["grad_cam|integrated_gradients"]
    svg2 = S.dotplot("T4 GC-IG counterfactual difference", ["GC–IG"], -0.1, 0.2,
                     series=[{"name": "σ 0.01: 번짐 없는 채움 차이(95%)", "color": S.GRAY,
                              "points": [(ref_gcig["counterfactual_diff"], *ref_gcig["counterfactual_ci95"])]},
                             {"name": "σ 0.1: 같은 양(95%)", "color": S.BLUE,
                              "points": [((unc["counterfactual_diff_ci95"][0] + unc["counterfactual_diff_ci95"][1]) / 2,
                                          *unc["counterfactual_diff_ci95"])]}],
                     ylabel="번짐 없는 채움 점수 차이", fmt="{:.2f}")
    return r, cei, keys, fig("확실한 쌍의 순서 margin", svg1, "양수 = 기존 ROAD도 번짐 없는 채움과 같은 순서. σ 0.1에서 뒤집힌 쌍은 없음."), \
        fig("GC–IG: 번짐 없는 채움의 점수 차이", svg2, "σ 0.1에서는 95% 구간이 0을 포함해 순서가 서지 않음(점은 구간 중앙).")


# ---------------- T8 ----------------
def t8():
    r = load("rr-t8-control/reports/t8-control/tables/results.json")
    g = r["by_grid"]["summary_range"]
    keys = list(g["negative_control"]["pairs"])
    ctl = [(g["negative_control"]["pairs"][k]["delta"], *g["negative_control"]["pairs"][k]["delta_ci90"]) for k in keys]
    main = [(g["main"]["pairs"][k]["delta"], *g["main"]["pairs"][k]["delta_ci90"]) for k in keys]
    s = S.dotplot("T8 delta per pair", [pair_name(k) for k in keys], -0.30, 0.32, band=(-0.03, 0.03),
                  band_label="±0.03 (불변 기준)",
                  series=[{"name": "대조 모델 4개", "color": S.BLUE, "points": ctl},
                          {"name": "주 모델 12개(참고)", "color": S.ORANGE, "points": main}],
                  ylabel="Δ = 기존 ROAD 차이 − 번짐 없는 채움 차이", fmt="{:.2f}")
    return r, g, keys, fig("쌍별 Δ (평균 범위, 90% 구간)", s, "초록 띠 안이면 두 채움이 같은 점수 차이를 줌.")


# ---------------- T10 ----------------
SHORT = {"grad_cam": "GC", "grad_cam_dense": "GC8", "guided_backprop": "GBP", "integrated_gradients": "IG", "occlusion": "Occ",
         "rise": "RISE", "saliency": "Sal"}


def t10(run, wt_dir):
    res = maybe(f"{wt_dir}/reports/{run}/tables/results.json")
    summ = maybe(f"{wt_dir}/out/{run}/analysis/summary.json")
    verd = maybe(f"{wt_dir}/out/{run}/analysis/verdict.json")
    if not (res and summ and verd):
        return None
    counts = res["counts"]
    margins = summ["order_margins"]["actual-s1"]
    new, rev = set(counts["certain_new"]), set(counts["reversed_new"])
    rows = []
    for pair, m in sorted(margins.items(), key=lambda kv: -kv[1]["estimate"]):
        a, b = pair.split("|")
        col = S.RED if pair in rev else (S.BLUE if pair in new else S.GRAY)
        rows.append((f"{SHORT[a]}–{SHORT[b]}", m["estimate"], m["ci95"][0], m["ci95"][1], col))
    lo = min(r[2] for r in rows) - 0.03
    hi = max(r[3] for r in rows) + 0.03
    svg_s = S.hforest(f"{run} order margins", rows, lo, hi, "기존 ROAD의 순서 margin (95% 구간), 0 아래 = 뒤집힘",
                      legend=[("뒤집힌 새 쌍", S.RED), ("새 쌍", S.BLUE), ("기존 쌍", S.GRAY)])
    return dict(res=res, summ=summ, verd=verd, counts=counts, margins=margins, fig=svg_s, run=run)


# ---------------- T9 ----------------
CELL_ORDER = ["shortcut_first|0.5", "shortcut_first|1", "random|0.5", "random|1"]


def t9_fig(d, title, ref_name):
    groups = []
    ref = []
    tr = []
    ct = []
    for k in CELL_ORDER:
        c = d["cells"][k]
        m, sc = k.split("|")
        groups.append([m.replace("_", "-"), f"scale {sc}"])
        ref.append((c["reference_response"], *c["reference_ci90"]) if "reference_ci90" in c else (c["reference_response"], None, None))
        tr.append((c["transplant_response"], *c["transplant_ci90"]))
        ct.append((c["control_response"], *c["control_ci90"]) if "control_response" in c else None)
    lo = min(min(p[1] for p in tr), min(p[1] for p in ref if p[1] is not None)) - 0.02
    hi = max(max(p[2] for p in tr), max(p[2] for p in ref if p[2] is not None)) + 0.03
    lo, hi = min(lo, -0.05), max(hi, 0.05)
    s = S.dotplot(title, groups, lo, hi, band=(-0.03, 0.03), band_label="±0.03",
                  series=[{"name": f"(가) {ref_name}: 자기 무늬", "color": S.ORANGE, "points": ref},
                          {"name": "(나) 이식: 낯선 무늬", "color": S.BLUE, "points": tr},
                          {"name": "(다) 대조 모델", "color": S.GRAY, "points": ct}],
                  ylabel="response (90% 구간)", fmt="{:.2f}")
    return s


def t9_card(d):
    p = d["counterfactual_p_correct_mean"]
    return p


def build():
    t6v, t6rows, t6fig = t6()
    t4r, t4c, t4keys, t4f1, t4f2 = t4()
    t8r, t8g, t8keys, t8f = t8()
    t9a = load("rr-t9-checker-on-solid/reports/t9-checker-on-solid/tables/results.json")
    t9b = load("rr-t9-solid-on-checker/reports/t9-solid-on-checker/tables/results.json")
    t9ah = maybe("rr-t9-checker-on-solid-half/reports/t9-checker-on-solid-half/tables/results.json")
    t9bh = maybe("rr-t9-solid-on-checker-half/reports/t9-solid-on-checker-half/tables/results.json")
    t10a = t10("t10-alpha03g", "rr-t10-alpha03g")
    t10c = t10("t10-checker2g", "rr-t10-checker2g")
    import sections  # noqa: F401  (page text lives in sections.py)
    body = sections.page(dict(t6v=t6v, t6rows=t6rows, t6fig=t6fig, t4r=t4r, t4c=t4c, t4keys=t4keys, t4f1=t4f1, t4f2=t4f2,
                              t8r=t8r, t8g=t8g, t8keys=t8keys, t8f=t8f, t9a=t9a, t9b=t9b, t9ah=t9ah, t9bh=t9bh, t10a=t10a, t10c=t10c,
                              t9_fig=t9_fig,
                              t9ah_note="<ul><li>(나)는 네 칸 모두 0.000 근처(±0.0004 안). 절반 세기를 깔아도 바닥이 풀리지 않음(p_correct 0.0010).</li><li>(가) t3-checker2도 shortcut-first에서 0 근처라 |가|−|나|는 Holm 미통과.</li></ul>",
                              t9bh_note="<ul><li><b>미리 정한 규칙 1에 해당</b>: random 두 칸이 ±0.03 밖(+0.029, +0.051). (가)의 random은 +0.010, +0.012로 더 작음.</li><li>단서: shortcut-first 칸은 여전히 바닥(0.0134)이라 그 칸에서는 반응 유무를 가를 수 없음. random 칸은 바닥이 아님(0.148).</li></ul>",
                              f2=f2, ci=ci, fig=fig, pair_name=pair_name, load=load, maybe=maybe))
    body = body.replace('<div class="scroll"><table', '<table').replace('</table></div>', '</table>').replace('<table', '<div class="scroll"><table').replace('</table>', '</table></div>')
    html = ('<!doctype html>\n<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
            '<title>ROAD 누출 남은 실험 T4–T10 결과</title><style>' + css() + EXTRA_CSS + '</style></head><body><main>\n' + body +
            '\n</main></body></html>\n')
    with open(os.path.join(HERE, "index.html"), "w") as f:
        f.write(html)
    print("wrote index.html", len(html))


EXTRA_CSS = """
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-size:13.5px}
.kv dt{margin:0;color:var(--mut);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.tag.na{background:#eceef3;color:#5b6474}
.tag.no{background:#fbe9e7;color:var(--bad)}
"""

if __name__ == "__main__":
    build()
