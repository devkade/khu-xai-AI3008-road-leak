"""T1-T3 우선 실험 결과 리포트(index.html)와 그림 SVG를 만든다.

입력은 run 브랜치에 커밋된 결과 파일뿐이다. `git show <커밋>:<경로>`로 읽고 체크아웃하지 않는다.
결과 파일의 숫자가 연구 노트(results-priority.md)에 적은 숫자와 다르면 만들지 않고 멈춘다.

    uv run python reports/priority-results/build.py [--out 출력 폴더]
"""

import argparse
import csv
import html
import io
import json
import subprocess
from itertools import pairwise
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 결과 커밋. 브랜치가 앞서가도 같은 결과를 읽도록 커밋으로 고정한다.
SRC_T12 = "892e085"  # run/priority-t1t2
SRC_T3 = {"t3-alpha03": "821690a", "t3-checker2": "c07ccb9"}  # run/t3-alpha03, run/t3-checker2

# ---------------------------------------------------------------- 색
INK, MUT, LINE = "#1d2330", "#5b6474", "#d5d9e4"
OK, OKBG = "#1f7a4d", "#e5f4ec"
BAD, BADBG = "#b3261e", "#fde8e7"
WARN, WARNBG = "#a15c00", "#fff1db"
GRAY, GRAYBG = "#6b7280", "#eceff3"
ACC, ACCBG = "#2f5bd3", "#e3ecff"
FONT = '-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR","Malgun Gothic",sans-serif'

T1_RUNS = ["run-002", "full-gun", "ext-sigma01c", "ext-alpha03", "ext-checker2", "ext-pixellens2", "ext-stripes2"]
GRID_T1 = {"A": "평균 범위", "B": "논문 눈금"}  # t1.csv의 grid: A = 잠근 평균 범위, B = 논문 눈금
GRIDS = ["paper", "summary_range"]
GRID_KO = {"paper": "논문 눈금", "summary_range": "평균 범위"}
STEPS = ["ladder_100", "ladder_75", "ladder_50", "ladder_25", "ladder_chance"]
STEP_SHORT = ["100", "75", "50", "25", "chance"]
PAIRS = [f"{a}|{b}" for a, b in pairwise(STEPS)]
PAIR_SHORT = {p: "–".join(s.removeprefix("ladder_") for s in p.split("|")) for p in PAIRS}
METHOD_SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}
TILE_ORDER = [
    "grad_cam|guided_backprop",
    "grad_cam|integrated_gradients",
    "grad_cam|saliency",
    "guided_backprop|integrated_gradients",
    "guided_backprop|saliency",
    "integrated_gradients|saliency",
]
T3_RUNS = ["t3-alpha03", "t3-checker2"]

# ---------------------------------------------------------------- 연구 노트에 적힌 숫자(어긋나면 중단)
EXPECT_T1 = {
    ("run-002", "A"): ("판정 불가", 0.0, 0.0, 0.167),
    ("run-002", "B"): ("판정 불가", 0.0, 0.0, 0.0),
    ("ext-sigma01c", "A"): ("판정 불가", 0.0, 0.0, 0.167),
    ("ext-sigma01c", "B"): ("판정 불가", 0.0, 0.0, 0.0),
    ("ext-alpha03", "A"): ("반대", -0.2, -0.4, -0.2),
    ("ext-alpha03", "B"): ("판정 불가", -0.167, -0.167, 0.0),
    ("ext-checker2", "A"): ("지지", 0.167, 0.167, 0.167),
    ("ext-checker2", "B"): ("판정 불가", 0.0, 0.0, 0.167),
    ("ext-pixellens2", "A"): ("판정 불가", -0.333, -0.667, 0.0),
    ("ext-pixellens2", "B"): ("판정 불가", 0.0, -0.167, 0.167),
    ("ext-stripes2", "A"): ("판정 불가", 0.0, -0.167, 0.0),
    ("ext-stripes2", "B"): ("판정 불가", 0.0, 0.0, 0.0),
}
# 쌍마다 (추정, 하한, 상한): 노트의 두 T3 표에 적힌 열
EXPECT_T3 = {
    "t3-alpha03": {
        "paper_actual_ci95": [(-0.006, -0.010, -0.003), (-0.131, -0.136, -0.125), (-0.300, -0.330, -0.269), (-0.061, -0.072, -0.051)],
        "summary_actual_ci90": [(-0.259, -0.264, -0.255), (-0.232, -0.245, -0.219), (-0.012, -0.016, -0.008), (-0.003, -0.005, -0.002)],
        "summary_nofill_ci95": [(-0.116, -0.126, -0.106), (-0.255, -0.272, -0.234), (-0.390, -0.411, -0.369), (-0.107, -0.143, -0.077)],
    },
    "t3-checker2": {
        "paper_actual_ci90": [(-0.006, -0.012, -0.002), (-0.013, -0.019, -0.008), (-0.133, -0.138, -0.128), (-0.335, -0.349, -0.322)],
        "paper_nofill_ci95": [(-0.002, -0.005, -0.001), (-0.060, -0.069, -0.052), (-0.135, -0.140, -0.130), (-0.305, -0.320, -0.291)],
        "summary_actual_ci95": [(-0.072, -0.092, -0.052), (-0.196, -0.221, -0.172), (-0.594, -0.641, -0.541), (-0.077, -0.102, -0.053)],
    },
}
EXPECT_READING = {
    ("t3-alpha03", "paper"): "보존",
    ("t3-alpha03", "summary_range"): "둔감",
    ("t3-checker2", "paper"): "둔감",
    ("t3-checker2", "summary_range"): "보존",
}
EXPECT_SCORE = {
    ("t3-alpha03", "summary_range"): {"ladder_50": 0.981, "ladder_25": 0.993, "ladder_chance": 0.996},
    ("t3-checker2", "paper"): {"ladder_100": 0.000, "ladder_75": 0.006, "ladder_50": 0.019},
}
# 노트: 예측(결과 전)
PREDICTION = {
    ("t3-alpha03", "paper"): "보존",
    ("t3-alpha03", "summary_range"): "위반",
    ("t3-checker2", "paper"): "보존",
    ("t3-checker2", "summary_range"): "보존",
}


def show(commit, path):
    out = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO, check=True, capture_output=True, text=True)
    return out.stdout


def load():
    t12_dir = "reports/priority-t1t2/tables/"
    data = {
        "t1": list(csv.DictReader(io.StringIO(show(SRC_T12, t12_dir + "t1.csv")))),
        "t2": list(csv.DictReader(io.StringIO(show(SRC_T12, t12_dir + "t2.csv")))),
        "t12": json.loads(show(SRC_T12, t12_dir + "results.json")),
        "t3": {r: json.loads(show(c, "reports/t3/results.json")) for r, c in SRC_T3.items()},
    }
    return data


def near(value, expected):
    return abs(round(value, 3) - expected) < 1e-9


def check_against_notes(d):
    """연구 노트의 숫자와 결과 파일이 다르면 SystemExit."""
    bad = []
    main = {(r["run"], r["grid"]): r for r in d["t1"] if r["family"] == "main"}
    for key, (verdict, est, lo, hi) in EXPECT_T1.items():
        row = main[key]
        got = (row["verdict"], float(row["damage"]), float(row["ci95_lower"]), float(row["ci95_upper"]))
        if got[0] != verdict or not all(near(g, e) for g, e in zip(got[1:], (est, lo, hi), strict=True)):
            bad.append(f"T1 {key}: 파일 {got} / 노트 {(verdict, est, lo, hi)}")
    for name in T1_RUNS:
        if name != "full-gun" and d["t12"]["runs"][name]["status"] != "computed":
            bad.append(f"T1/T2 {name}: 계산 안 됨")
    if d["t12"]["runs"]["full-gun"]["status"] == "computed":
        bad.append("full-gun: 노트는 입력 없음인데 계산돼 있다")
    for name, run in d["t12"]["runs"].items():
        if run["status"] != "computed":
            continue
        if run["t2"]["reversed_pairs"]:
            bad.append(f"T2 {name}: 논문 눈금에 뒤집힘이 있다")
        if run["t2"]["indistinguishable"]:
            bad.append(f"T2 {name}: 논문 눈금에서 가르지 못함")
        if run["t2_baseline_mismatches"]:
            bad.append(f"T2 {name}: 평균 범위 재현 불일치")
        for p in run["t2_baseline"]["reversed_pairs"]:
            if p != "grad_cam|integrated_gradients":
                bad.append(f"T2 {name}: 평균 범위의 뒤집힌 쌍 {p}는 페이지가 적은 GC–IG가 아니다")
        for blk in (run["t2"], run["t2_baseline"]):
            if [f"{p['a']}|{p['b']}" for p in blk["pairs"]] != TILE_ORDER:
                bad.append(f"T2 {name}: 쌍 순서가 그림의 범례와 다르다")
    for run, cols in EXPECT_T3.items():
        res = d["t3"][run]
        for col, expected in cols.items():
            grid, fill, level = col.split("_")
            gname = "paper" if grid == "paper" else "summary_range"
            fname = "actual_one" if fill == "actual" else "nofill"
            for pair, exp in zip(PAIRS, expected, strict=True):
                cell = res["by_grid"][gname]["pairs"]["main"][fname][pair]
                got = (cell["estimate"], *cell[level])
                if not all(near(g, e) for g, e in zip(got, exp, strict=True)):
                    bad.append(f"T3 {run} {col} {pair}: 파일 {got} / 노트 {exp}")
        for g in GRIDS:
            reading = res["by_grid"][g]["verdict"]["reading"]
            if reading != EXPECT_READING[(run, g)]:
                bad.append(f"T3 {run} {g}: 판정 파일 {reading} / 노트 {EXPECT_READING[(run, g)]}")
            if res["by_grid"][g]["verdict"]["violation_pairs"]:
                bad.append(f"T3 {run} {g}: 위반이 있다")
        for (r, g), steps in EXPECT_SCORE.items():
            if r != run:
                continue
            for step, exp in steps.items():
                got = res["by_grid"][g]["scores"]["main"]["actual_one"][step]
                if not near(got, exp):
                    bad.append(f"T3 {run} {g} {step}: 점수 파일 {got:.4f} / 노트 {exp}")
    if bad:
        raise SystemExit("결과 파일이 연구 노트와 다릅니다. 중단합니다.\n" + "\n".join(bad))


# ---------------------------------------------------------------- SVG 도구 (좌표는 정수)
def esc(s):
    return html.escape(str(s), quote=True)


def n(v):
    return str(round(v))


def svg(w, h, body, label):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        f"aria-label=\"{esc(label)}\" font-family='{FONT}' font-size=\"13\">{body}</svg>"
    )


def rect(x, y, w, h, fill="none", stroke=None, rx=0, dash=None, extra=""):
    s = f' stroke="{stroke}"' if stroke else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{rx}" fill="{fill}"{s}{d}{extra}/>'


def text(x, y, s, anchor="start", size=13, fill=INK, weight=None, extra=""):
    wt = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{n(x)}" y="{n(y)}" text-anchor="{anchor}" font-size="{size}" fill="{fill}"{wt}{extra}>{esc(s)}</text>'


def line(x1, y1, x2, y2, stroke=LINE, width=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}" stroke="{stroke}" stroke-width="{width}"{d}/>'


def circle(x, y, r, fill, stroke=None, width=2):
    s = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
    return f'<circle cx="{n(x)}" cy="{n(y)}" r="{r}" fill="{fill}"{s}/>'


def diamond(x, y, r, fill):
    pts = f"{n(x)},{n(y - r)} {n(x + r)},{n(y)} {n(x)},{n(y + r)} {n(x - r)},{n(y)}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def titled(title, inner):
    return f"<g><title>{esc(title)}</title>{inner}</g>"


def sgn(v, digits=3):
    s = f"{abs(v):.{digits}f}"
    if round(v, digits) == 0:
        return f"{0:.{digits}f}"
    return ("+" if v > 0 else "−") + s


def legend(items, x, y, width):
    """items: (kind, color, label). 줄바꿈하며 배치한다."""
    out = []
    cx, cy = x, y
    for kind, color, label in items:
        w = 22 + sum(12 if ord(c) > 127 else 7 for c in label)
        if cx + w > x + width:
            cx = x
            cy += 20
        if kind == "box":
            out.append(rect(cx, cy - 10, 14, 14, color[0], color[1], 3))
        elif kind == "dot":
            out.append(circle(cx + 7, cy - 3, 5, color))
        elif kind == "dia":
            out.append(diamond(cx + 7, cy - 3, 6, color))
        elif kind == "dash":
            out.append(line(cx, cy - 3, cx + 14, cy - 3, color, 2, "4 2"))
        elif kind == "bar":
            out.append(line(cx, cy - 3, cx + 14, cy - 3, color, 3))
        out.append(text(cx + 19, cy + 1, label, size=12, fill=MUT))
        cx += w
    return "".join(out), cy


# ---------------------------------------------------------------- 그림 1: 판정 행렬
VERDICT_STYLE = {"지지": (OKBG, OK), "반대": (BADBG, BAD), "판정 불가": (GRAYBG, GRAY)}


def fig1_t1(d):
    main = {(r["run"], r["grid"]): r for r in d["t1"] if r["family"] == "main"}
    w, lab, top, rh = 480, 118, 40, 30
    cw = (w - lab - 2) // 2
    body = [text(lab + cw // 2, 22, "평균 범위", "middle", weight=700), text(lab + cw + cw // 2, 22, "논문 눈금", "middle", weight=700)]
    for i, run in enumerate(T1_RUNS):
        y = top + i * rh
        body.append(text(4, y + 19, run, weight=600))
        for j, g in enumerate("AB"):
            x = lab + j * cw
            row = main.get((run, g))
            if row is None:
                body.append(rect(x + 2, y + 2, cw - 4, rh - 4, "#fff", LINE, 5, "4 3"))
                body.append(text(x + cw // 2, y + 19, "입력 없음", "middle", fill=GRAY))
                continue
            bg, fg = VERDICT_STYLE[row["verdict"]]
            label = f'{row["verdict"]} {sgn(float(row["damage"]))}'
            tip = f'{run} · {GRID_T1[g]}: {row["verdict"]}, 피해 {sgn(float(row["damage"]))} ' + (
                f'[{sgn(float(row["ci95_lower"]))}, {sgn(float(row["ci95_upper"]))}]'
            )
            body.append(titled(tip, rect(x + 2, y + 2, cw - 4, rh - 4, bg, fg, 5) + text(x + cw // 2, y + 19, label, "middle", fill=fg, weight=600)))
    ly = top + len(T1_RUNS) * rh + 18
    lg, _ = legend(
        [("box", (OKBG, OK), "지지"), ("box", (BADBG, BAD), "반대"), ("box", (GRAYBG, GRAY), "판정 불가"), ("box", ("#fff", LINE), "입력 없음")],
        4, ly, w - 8,
    )
    body.append(lg)
    body.append(text(4, ly + 24, "셀 = 판정 + 피해(번짐 없는 채움 − 기존 ROAD의 기준 일치도)", size=12, fill=MUT))
    return svg(w, ly + 34, "".join(body), "T1 판정 행렬: run별, 두 k 격자별")


def t2_flags(d):
    """run별 {격자: (확실한 쌍 수, 뒤집힘 수, 가르지 못함)}. 평균 범위 = t2_baseline, 논문 눈금 = t2."""
    out = {}
    for name, run in d["t12"]["runs"].items():
        if run["status"] != "computed":
            out[name] = None
            continue
        out[name] = {}
        for g, blk in (("summary_range", run["t2_baseline"]), ("paper", run["t2"])):
            out[name][g] = (sum(p["certain"] for p in blk["pairs"]), len(blk["reversed_pairs"]), blk["indistinguishable"], blk)
    return out


def fig1_t2(d):
    flags = t2_flags(d)
    w, lab, top, rh = 480, 118, 58, 30
    cw = (w - lab - 2) // 4
    body = [
        text(lab + cw, 17, "뒤집힘 / 확실한 쌍", "middle", 12, MUT, 700),
        text(lab + 3 * cw, 17, "세 방법을 가르지 못함", "middle", 12, MUT, 700),
        line(lab + 4, 24, lab + 2 * cw - 4, 24),
        line(lab + 2 * cw + 4, 24, w - 4, 24),
    ]
    for j, head in enumerate(["평균 범위", "논문 눈금", "평균 범위", "논문 눈금"]):
        body.append(text(lab + j * cw + cw // 2, 44, head, "middle", 12, INK, 600))
    for i, run in enumerate(T1_RUNS):
        y = top + i * rh
        body.append(text(4, y + 19, run, weight=600))
        f = flags[run]
        for j in range(4):
            x = lab + j * cw
            if f is None:
                body.append(rect(x + 2, y + 2, cw - 4, rh - 4, "#fff", LINE, 5, "4 3"))
                body.append(text(x + cw // 2, y + 19, "입력 없음" if j == 0 else "–", "middle", 12, GRAY))
                continue
            g = "summary_range" if j % 2 == 0 else "paper"
            certain, flips, indist, _ = f[g]
            if j < 2:
                bg, fg = (BADBG, BAD) if flips else (GRAYBG, GRAY)
                label = f"{flips} / {certain}"
                tip = f"{run} · {GRID_KO[g]}: 확실한 쌍 {certain}개 중 뒤집힘 {flips}개"
            else:
                bg, fg = (BADBG, BAD) if indist else (GRAYBG, GRAY)
                label = "예" if indist else "아니오"
                tip = f"{run} · {GRID_KO[g]}: 세 쌍 모두 90% 구간이 ±0.03 안 = {label}"
            body.append(titled(tip, rect(x + 2, y + 2, cw - 4, rh - 4, bg, fg, 5) + text(x + cw // 2, y + 19, label, "middle", 13, fg, 600)))
    ly = top + len(T1_RUNS) * rh + 18
    lg, _ = legend([("box", (BADBG, BAD), "있음 (뒤집힘 ≥ 1, 가르지 못함 = 예)"), ("box", (GRAYBG, GRAY), "없음")], 4, ly, w - 8)
    body.append(lg)
    return svg(w, ly + 12, "".join(body), "T2 행렬: run별 뒤집힘과 변별력, 두 k 격자별")


def pair_status(res, g, pair):
    cell = res["by_grid"][g]["pairs"]["main"]["actual_one"][pair]
    v = res["by_grid"][g]["verdict"]
    if pair in v["violation_pairs"]:
        return "위반"
    if pair in v["insensitive_pairs"]:
        return "둔감"
    return "보존" if cell["ci95"][1] < 0 else "판정 불가"


READING_STYLE = {"보존": (OKBG, OK), "둔감": (WARNBG, WARN), "위반": (BADBG, BAD), "판정 불가": (GRAYBG, GRAY)}


def fig1_t3(d):
    w, lab, top, rh = 480, 104, 40, 92
    cw = (w - lab - 2) // 2
    body = [
        text(lab + cw // 2, 22, "논문 눈금 (대표)", "middle", weight=700),
        text(lab + cw + cw // 2, 22, "평균 범위", "middle", weight=700),
    ]
    for i, run in enumerate(T3_RUNS):
        y = top + i * rh
        body.append(text(4, y + 40, run, weight=600))
        for j, g in enumerate(GRIDS):
            res = d["t3"][run]
            reading = res["by_grid"][g]["verdict"]["reading"]
            bg, fg = READING_STYLE[reading]
            x = lab + j * cw
            body.append(rect(x + 2, y + 2, cw - 4, rh - 4, bg, fg, 6))
            body.append(text(x + cw // 2, y + 32, reading, "middle", 22, fg, 700))
            # 네 쌍
            sq, gap = 22, 8
            total = 4 * sq + 3 * gap
            sx = x + (cw - total) // 2
            for k, pair in enumerate(PAIRS):
                st = pair_status(res, g, pair)
                _, pfg = READING_STYLE[st]
                body.append(titled(f"{run} · {GRID_KO[g]} · {PAIR_SHORT[pair]}: {st}", rect(sx + k * (sq + gap), y + 44, sq, sq, pfg, None, 4) + ""))
            pred = PREDICTION[(run, g)]
            mark = "맞음" if pred == reading else "틀림"
            body.append(text(x + cw // 2, y + 82, f"예측 {pred} · {mark}", "middle", 12, MUT))
    ly = top + 2 * rh + 16
    lg, _ = legend([("box", (OKBG, OK), "보존"), ("box", (WARNBG, WARN), "둔감"), ("box", (BADBG, BAD), "위반")], 4, ly, w - 8)
    body.append(lg)
    body.append(text(4, ly + 24, "작은 사각형 4개 = 쌍 100–75, 75–50, 50–25, 25–chance", size=12, fill=MUT))
    return svg(w, ly + 34, "".join(body), "T3 판정 행렬: run별, 두 k 격자별, 쌍별")


# ---------------------------------------------------------------- 그림 2: T1 forest
def fig2_t1(d):
    main = {(r["run"], r["grid"]): r for r in d["t1"] if r["family"] == "main"}
    w, x0, x1 = 480, 180, 466
    lo_v, hi_v = -0.7, 0.3

    def X(v):
        return x0 + (v - lo_v) / (hi_v - lo_v) * (x1 - x0)

    top = 58
    rh, gap = 20, 10
    runs = T1_RUNS
    axis_y = top + len(runs) * (2 * rh + gap) - 2
    h = axis_y + 64
    zero = X(0)
    body = [
        rect(x0, top - 8, zero - x0, axis_y - top + 8, BADBG, None, 0, None, ' opacity="0.55"'),
        rect(zero, top - 8, x1 - zero, axis_y - top + 8, OKBG, None, 0, None, ' opacity="0.8"'),
        text(x0 + 2, 16, "← 반대 (구간 전체 < 0)", size=12, fill=BAD, weight=600),
        text(x1, 16, "지지 (구간 전체 > 0) →", "end", 12, OK, 600),
        text(zero, 34, "0을 걸친 구간 = 판정 불가 (회색)", "middle", 12, GRAY, 600),
    ]
    body.append(line(zero, top - 8, zero, axis_y, INK, 1))
    y = top
    for run in runs:
        body.append(text(4, y + 14, run, weight=600))
        for gi, g in enumerate("AB"):
            yy = y + gi * rh
            body.append(text(172, yy + 14, GRID_T1[g], "end", 12, MUT))
            row = main.get((run, g))
            if row is None:
                body.append(text(x0 + 6, yy + 14, "입력 없음", size=12, fill=GRAY))
                continue
            est, lo, hi = float(row["damage"]), float(row["ci95_lower"]), float(row["ci95_upper"])
            col = VERDICT_STYLE[row["verdict"]][1]
            cy = yy + 10
            tip = f'{run} · {GRID_T1[g]}: {row["verdict"]}, 피해 {sgn(est)} [{sgn(lo)}, {sgn(hi)}], 확실한 쌍 {row["certain_pairs"]}개'
            body.append(titled(tip, line(X(lo), cy, X(hi), cy, col, 3) + line(X(lo), cy - 4, X(lo), cy + 4, col, 2) + line(X(hi), cy - 4, X(hi), cy + 4, col, 2) + circle(X(est), cy, 4, col, "#fff", 1)))
        y += 2 * rh + gap
    body.append(line(x0, axis_y, x1, axis_y, MUT, 1))
    for t in (-0.6, -0.4, -0.2, 0, 0.2):
        body.append(line(X(t), axis_y, X(t), axis_y + 4, MUT, 1))
        body.append(text(X(t), axis_y + 18, sgn(t, 1) if t else "0", "middle", 12, MUT))
    body.append(text((x0 + x1) / 2, axis_y + 36, "피해 = 번짐 없는 채움 − 기존 ROAD (일치도 차이), 95% 구간", "middle", 12, MUT))
    lg, _ = legend([("dot", OK, "지지"), ("dot", BAD, "반대"), ("dot", GRAY, "판정 불가")], 4, axis_y + 56, w - 8)
    body.append(lg)
    return svg(w, h, "".join(body), "T1 forest: run별, 두 격자별 피해와 95% 구간")


# ---------------------------------------------------------------- 그림 3: T2 쌍 타일
def fig3_t2(d):
    flags = t2_flags(d)
    w = 480
    tile, tg = 22, 4
    cols = {"summary_range": 122, "paper": 306}
    top, rh = 58, 50
    body = [
        text(cols["summary_range"], 20, "평균 범위 (잠금)", weight=700),
        text(cols["paper"], 20, "논문 눈금", weight=700),
    ]
    for i, run in enumerate(T1_RUNS):
        y = top + i * rh
        body.append(text(4, y + 17, run, weight=600))
        f = flags[run]
        if f is None:
            body.append(text(cols["summary_range"], y + 17, "입력 없음", fill=GRAY))
            continue
        for g, x in cols.items():
            certain, flips, _, blk = f[g]
            rev = set(blk["reversed_pairs"])
            for k, p in enumerate(blk["pairs"]):
                key = f'{p["a"]}|{p["b"]}'
                name = f'{METHOD_SHORT[p["a"]]}–{METHOD_SHORT[p["b"]]}'
                tx = x + k * (tile + tg)
                if not p["certain"]:
                    r = rect(tx, y, tile, tile, "#fff", MUT, 4, "3 2")
                    state = "순서가 확실하지 않음"
                elif key in rev:
                    r = rect(tx, y, tile, tile, BAD, BAD, 4) + text(tx + tile // 2, y + 16, "✕", "middle", 14, "#fff", 700)
                    state = "확실한 쌍, 뒤집힘"
                else:
                    r = rect(tx, y, tile, tile, ACC, ACC, 4)
                    state = "확실한 쌍, 유지"
                body.append(titled(f"{run} · {GRID_KO[g]} · {name}: {state}", r))
            body.append(text(x, y + 40, f"확실 {certain} · 뒤집힘 {flips}", size=12, fill=BAD if flips else MUT, weight=600 if flips else None))
    ly = top + len(T1_RUNS) * rh + 6
    lg, _ = legend([("box", (ACC, ACC), "확실한 쌍, 순서 유지"), ("box", (BAD, BAD), "뒤집힘 (✕)"), ("box", ("#fff", MUT), "순서가 확실하지 않은 쌍")], 4, ly, w - 8)
    body.append(lg)
    body.append(text(4, ly + 44, "쌍 순서(왼쪽부터): GC–GB, GC–IG, GC–Sal, GB–IG, GB–Sal, IG–Sal", size=12, fill=MUT))
    return svg(w, ly + 56, "".join(body), "T2: run별 확실한 쌍과 뒤집힌 쌍, 두 격자")


# ---------------------------------------------------------------- 그림 4: T3 사다리 점수
def fig4_panel(d, run, g):
    sc = d["t3"][run]["by_grid"][g]["scores"]["main"]
    w, h = 480, 290
    left, right, top, bottom = 46, 468, 44, 214

    def Y(v):
        return bottom - v * (bottom - top)

    pw = (right - left) / 5

    def X(i):
        return left + (i + 0.5) * pw

    body = [
        rect(left, Y(1), right - left, Y(0.95) - Y(1), BADBG),
        rect(left, Y(0.05), right - left, Y(0) - Y(0.05), ACCBG),
    ]
    for t in (0, 0.25, 0.5, 0.75, 1):
        body.append(line(left, Y(t), right, Y(t), "#eef0f5" if t not in (0, 1) else LINE, 1))
        body.append(text(left - 6, Y(t) + 4, f"{t:g}" if t else "0", "end", 12, MUT))
    body.append(line(left, bottom, right, bottom, MUT, 1))
    for i, s in enumerate(STEP_SHORT):
        body.append(text(X(i), bottom + 18, s, "middle", 13, INK))
    body.append(text((left + right) / 2, bottom + 38, "사다리 단계: watermark 칸을 지운 몫 (100 = 가장 많이, chance = 무작위 속도)", "middle", 11, MUT))
    body.append(f'<text transform="rotate(-90 12 {n((top + bottom) / 2)})" x="12" y="{n((top + bottom) / 2)}" text-anchor="middle" font-size="12" fill="{MUT}">ROAD 점수 (낮을수록 충실)</text>')
    series = [("counterfactual", ACC, "번짐 없는 채움"), ("nofill", OK, "채움 없는 기준")]
    for key, col, _ in series:
        pts = " ".join(f"{n(X(i))},{n(Y(sc[key][s]))}" for i, s in enumerate(STEPS))
        body.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="5 3"/>')
    pts = " ".join(f"{n(X(i))},{n(Y(sc['actual_one'][s]))}" for i, s in enumerate(STEPS))
    body.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="3"/>')
    for i, s in enumerate(STEPS):
        v = sc["actual_one"][s]
        pinned = v >= 0.95 or v <= 0.05
        body.append(titled(f"{run} · {GRID_KO[g]} · {s}: 기존 ROAD {v:.3f}", circle(X(i), Y(v), 6 if pinned else 4, WARN if pinned else INK, "#fff", 2)))
        others = [sc["counterfactual"][s], sc["nofill"][s]]
        above = v < 0.9 and (v >= max(others) or v < 0.1)
        ly = Y(v) - 10 if above else Y(v) + 20
        body.append(text(X(i), ly, f"{v:.3f}", "middle", 12, WARN if pinned else INK, 700, ' stroke="#fff" stroke-width="3" paint-order="stroke"'))
    lg, _ = legend(
        [("bar", INK, "기존 ROAD"), ("dash", ACC, "번짐 없는 채움"), ("dash", OK, "채움 없는 기준")],
        left, 14, right - left,
    )
    body.append(lg)
    lg2, _ = legend(
        [("box", (BADBG, "#e8b4b0"), "천장 ≥ 0.95"), ("box", (ACCBG, "#a9bdf0"), "바닥 ≤ 0.05"), ("dot", WARN, "붙은 점")],
        left, 32, right - left,
    )
    body.append(lg2)
    return svg(w, h, "".join(body), f"{run} {GRID_KO[g]} 사다리 다섯 단계의 ROAD 점수")


# ---------------------------------------------------------------- 그림 5: T3 쌍 차이 forest
def fig5_panel(d, run, g):
    res = d["t3"][run]["by_grid"][g]
    w = 480
    x0, x1 = 74, 466
    lo_v, hi_v = -0.70, 0.05

    def X(v):
        return x0 + (v - lo_v) / (hi_v - lo_v) * (x1 - x0)

    top, rh, gap = 58, 18, 12
    axis_y = top + 4 * (2 * rh + gap) - 2
    h = axis_y + 44
    body = []
    bound = d["t3"][run]["bound"]
    body.append(rect(X(-bound), top - 8, X(bound) - X(-bound), axis_y - top + 8, ACCBG, None, 0))
    body.append(line(X(0), top - 8, X(0), axis_y, INK, 1))
    lg, _ = legend([("dot", INK, "기존 ROAD (굵게 90%, 가늘게 95%)"), ("dia", OK, "채움 없는 기준 (95%)")], 4, 14, w - 8)
    body.append(lg)
    body.append(rect(4, 33, 14, 12, ACCBG, "#a9bdf0", 2))
    body.append(text(23, 44, f"동등 구간 ±{bound:g}", size=12, fill=MUT))
    body.append(text(x1, 44, "0 오른쪽 = 위반 쪽", "end", 12, MUT))
    y = top
    for pair in PAIRS:
        st = pair_status(d["t3"][run], g, pair)
        a = res["pairs"]["main"]["actual_one"][pair]
        b = res["pairs"]["main"]["nofill"][pair]
        if st == "둔감":
            body.append(rect(0, y - 3, 4, 2 * rh + 2, WARN))
        body.append(text(8, y + 13, PAIR_SHORT[pair], weight=600, size=12))
        if st == "둔감":
            body.append(text(8, y + 29, "둔감", size=11, fill=WARN, weight=700))
        cy = y + rh // 2
        tip = f'{run} · {GRID_KO[g]} · {PAIR_SHORT[pair]} · 기존 ROAD {sgn(a["estimate"])} 90% [{sgn(a["ci90"][0])}, {sgn(a["ci90"][1])}] 95% [{sgn(a["ci95"][0])}, {sgn(a["ci95"][1])}] ({st})'
        body.append(
            titled(
                tip,
                line(X(a["ci95"][0]), cy, X(a["ci95"][1]), cy, INK, 1)
                + line(X(a["ci90"][0]), cy, X(a["ci90"][1]), cy, INK, 4)
                + circle(X(a["estimate"]), cy, 4, INK, "#fff", 1),
            )
        )
        cy2 = y + rh + rh // 2
        tip2 = f'{run} · {GRID_KO[g]} · {PAIR_SHORT[pair]} · 채움 없는 기준 {sgn(b["estimate"])} 95% [{sgn(b["ci95"][0])}, {sgn(b["ci95"][1])}]'
        body.append(titled(tip2, line(X(b["ci95"][0]), cy2, X(b["ci95"][1]), cy2, OK, 2) + diamond(X(b["estimate"]), cy2, 5, OK)))
        y += 2 * rh + gap
    body.append(line(x0, axis_y, x1, axis_y, MUT, 1))
    for t in (-0.6, -0.4, -0.2, 0):
        body.append(line(X(t), axis_y, X(t), axis_y + 4, MUT, 1))
        body.append(text(X(t), axis_y + 18, sgn(t, 1) if t else "0", "middle", 12, MUT))
    body.append(text((x0 + x1) / 2, axis_y + 38, "차이 = 위 단계 − 아래 단계 (음수 = 위 단계가 더 충실)", "middle", 12, MUT))
    return svg(w, h, "".join(body), f"{run} {GRID_KO[g]} 네 쌍의 점수 차이")


# ---------------------------------------------------------------- 표
def fmt_ci(ci):
    return f"[{sgn(ci[0])}, {sgn(ci[1])}]"


def table_t1(d):
    main = {(r["run"], r["grid"]): r for r in d["t1"] if r["family"] == "main"}
    rows = ["<tr><th>run</th><th>평균 범위</th><th>논문 눈금</th></tr>"]
    for run in T1_RUNS:
        cells = []
        for g in "AB":
            r = main.get((run, g))
            if r is None:
                cells.append("입력 없음")
            else:
                cells.append(
                    f'{r["verdict"]}: {sgn(float(r["damage"]))} {fmt_ci((float(r["ci95_lower"]), float(r["ci95_upper"])))} · 쌍 {r["certain_pairs"]}'
                )
        rows.append(f"<tr><td><code>{run}</code></td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def table_t3(d, run):
    rows = [
        "<tr><th>쌍</th><th>격자</th><th>기존 ROAD 차이 [90%]</th><th>기존 ROAD 차이 [95%]</th><th>채움 없는 기준 [95%]</th><th>판정</th></tr>"
    ]
    for g in GRIDS:
        res = d["t3"][run]["by_grid"][g]
        for pair in PAIRS:
            a = res["pairs"]["main"]["actual_one"][pair]
            b = res["pairs"]["main"]["nofill"][pair]
            rows.append(
                f"<tr><td><code>{PAIR_SHORT[pair]}</code></td><td>{GRID_KO[g]}</td>"
                f'<td>{sgn(a["estimate"])} {fmt_ci(a["ci90"])}</td><td>{sgn(a["estimate"])} {fmt_ci(a["ci95"])}</td>'
                f'<td>{sgn(b["estimate"])} {fmt_ci(b["ci95"])}</td><td>{pair_status(d["t3"][run], g, pair)}</td></tr>'
            )
    return "<table>" + "".join(rows) + "</table>"


# ---------------------------------------------------------------- 페이지
CSS = """
:root{--fg:#1d2330;--mut:#5b6474;--bg:#fbfbfd;--card:#fff;--line:#e3e6ee;--acc:#2f5bd3;--ok:#1f7a4d;--bad:#b3261e;--warn:#a15c00}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR","Malgun Gothic",sans-serif}
main{max-width:1120px;margin:0 auto;padding:24px 16px 72px}
h1{font-size:1.6rem;margin:.2em 0 .1em;line-height:1.3}
h2{font-size:1.2rem;margin:2em 0 .5em;padding-top:.6em;border-top:2px solid var(--line)}
h3{font-size:1rem;margin:0 0 6px}
p,li{max-width:78ch}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
code{font:12.5px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:#eef1f7;padding:1px 4px;border-radius:4px;word-break:break-word}
.sub{color:var(--mut);margin:0 0 1em}
.mut{color:var(--mut)}
.inf{color:#7e22ce;font-weight:700}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:12px;margin:10px 0}
figure,.card{margin:0;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;min-width:0}
figure svg{display:block;width:100%;height:auto;max-width:640px;margin:0 auto}
figcaption{font-size:13px;color:var(--mut);margin-top:6px}
.card p,.card li{font-size:14px}
.verdict{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:10px;margin:12px 0}
.verdict .card>b{display:block;margin-bottom:2px}
.tag{display:inline-block;font-size:11.5px;font-weight:700;border-radius:999px;padding:0 8px;line-height:1.7;white-space:nowrap}
.tag.exp{background:#fff1db;color:var(--warn)}
.tag.cfm{background:#e5f4ec;color:var(--ok)}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;min-width:600px;font-size:13px;background:var(--card);border:1px solid var(--line)}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f3f5fa;font-size:12.5px;color:var(--mut)}
td.before{background:#fdf3f2}td.after{background:#f1f9f4}
details{margin:8px 0}summary{cursor:pointer;font-weight:600;font-size:14px}
dl{margin:0;font-size:14px}dt{font-weight:700;margin-top:6px}dd{margin:0}
.box{border-left:4px solid var(--acc);background:#f3f6fe;border-radius:0 10px 10px 0;padding:8px 14px;margin:12px 0}
.box.warn{border-left-color:var(--warn);background:#fff8ec}
.box ul{margin:.3em 0;padding-left:1.2em}
@media(max-width:560px){h1{font-size:1.35rem}body{font-size:14.5px}main{padding:16px 10px 56px}}
"""


def fig(inner_svg, title, caption=""):
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f"<figure><h3>{title}</h3>{inner_svg}{cap}</figure>"


def page(d):
    t3_panels = {(r, g): (fig4_panel(d, r, g), fig5_panel(d, r, g)) for r in T3_RUNS for g in GRIDS}
    files = {
        "fig1a-t1-matrix.svg": fig1_t1(d),
        "fig1b-t2-matrix.svg": fig1_t2(d),
        "fig1c-t3-matrix.svg": fig1_t3(d),
        "fig2-t1-forest.svg": fig2_t1(d),
        "fig3-t2-pairs.svg": fig3_t2(d),
    }
    for (r, g), (panel4, panel5) in t3_panels.items():
        files[f"fig4-t3-ladder-{r.removeprefix('t3-')}-{g}.svg"] = panel4
        files[f"fig5-t3-pairs-{r.removeprefix('t3-')}-{g}.svg"] = panel5

    pin = {}
    for r in T3_RUNS:
        for g in GRIDS:
            sc = d["t3"][r]["by_grid"][g]["scores"]["main"]["actual_one"]
            pin[(r, g)] = [s for s in STEPS if sc[s] >= 0.95 or sc[s] <= 0.05]

    flags = t2_flags(d)
    flip_runs = [r for r in T1_RUNS if flags[r] and flags[r]["summary_range"][1] > 0]
    indist_runs = [r for r in T1_RUNS if flags[r] and flags[r]["summary_range"][2]]

    def f4(r, g):
        return t3_panels[(r, g)][0]

    def f5(r, g):
        return t3_panels[(r, g)][1]

    def cap4(r, g):
        steps = ", ".join(f"<code>{s}</code>" for s in pin[(r, g)]) or "없음"
        return f"기존 ROAD 점수가 0.95 이상이거나 0.05 이하인 단계: {steps}"

    parts = []
    a = parts.append
    a(f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ROAD 누출 우선 실험 T1–T3 결과</title><style>{CSS}</style></head><body><main>
<p class="sub" style="margin-bottom:0">ROAD 채움 누출 실험 · 우선 실험 결과</p>
<h1>T1·T2·T3: 뒤집힘은 좁은 k 구간에서만 확인됐고, 정답 사다리에서는 위반이 없었다</h1>
<p class="sub">숫자는 모두 커밋된 결과 파일(<code>t1.csv</code>, <code>t2.csv</code>, <code>results.json</code> 둘)에서 이 페이지를 만드는 스크립트가 읽었습니다.
파일에서 오지 않은 판단은 <span class="inf">[추론]</span>으로 표시합니다. T4~T10은 아직 없습니다(아래 박스).</p>

<div class="verdict">
<div class="card"><span class="tag exp">탐색</span> <b>T1 coverage 기준과의 일치도</b>
<p>번짐 없는 채움이 기존 ROAD보다 coverage 기준과 더 잘 맞는지. ext-alpha03 평균 범위는 <b>반대</b>(피해 −0.200), ext-checker2 평균 범위는 <b>지지</b>(+0.167), 나머지 10칸은 판정 불가, full-gun은 입력 없음. 논문 눈금에서는 지지·반대 없음.</p></div>
<div class="card"><span class="tag exp">탐색</span> <b>T2 논문 눈금에서 뒤집힘·변별력</b>
<p>평균 범위의 뒤집힘은 {", ".join(f"<code>{r}</code>" for r in flip_runs)}의 GC–IG 한 쌍씩이 재현됨. 논문 눈금은 계산된 6개 run 모두 뒤집힘 0, 가르지 못함 없음.</p></div>
<div class="card"><span class="tag cfm">확인</span> <b>T3 정답이 있는 사다리</b>
<p><b>위반 없음.</b> 논문 눈금(대표): t3-alpha03 보존, t3-checker2 둔감. 평균 범위: t3-alpha03 둔감, t3-checker2 보존. 둔감이 나온 두 곳 모두 점수가 천장이나 바닥에 붙은 단계 사이.</p></div>
</div>

<div class="box"><b>용어</b>
<dl>
<dt>번짐 (leaked part)</dt><dd>남은 watermark가 지운 칸의 채움으로 번진 양.</dd>
<dt>기존 ROAD (actual imputation, scale 1)</dt><dd>번짐이 그대로 든 채움으로 잰 ROAD 점수. 낮을수록 충실.</dd>
<dt>번짐 없는 채움 (counterfactual imputation)</dt><dd>shortcut이 없었다면의 채움으로 잰 점수.</dd>
<dt>채움 없는 기준</dt><dd>지운 칸에 원래 사진의 값을 그대로 넣은 기준. 어떤 채움도 쓰지 않음.</dd>
<dt>사다리 (ladder ranking)</dt><dd>같은 수의 칸을 지우되 위 단계일수록 watermark 칸을 더 지우는 순서 다섯 개(<code>ladder_100</code>…<code>ladder_chance</code>). 위 단계가 지름길을 더 지웠다는 것이 정의상 참인 정답.</dd>
<dt>평균 범위 / 논문 눈금 (k 격자)</dt><dd>평균 범위 = run이 잠근 k 구간(5~20% 등). 논문 눈금 = k 10, 20, 30, 40, 50, 70, 90%.</dd>
<dt>GC, GB, IG, Sal</dt><dd>Grad-CAM, Guided Backprop, Integrated Gradients, Saliency.</dd>
</dl></div>

<h2>1. 한눈에: 판정 행렬</h2>
<div class="grid2">
{fig(files["fig1a-t1-matrix.svg"], "T1 판정 (피해의 95% 구간)", "지지 = 하한 &gt; 0, 반대 = 상한 &lt; 0, 그 밖 = 판정 불가. 두 격자를 따로 판정하고 어느 쪽도 대표로 고르지 않음.")}
{fig(files["fig1b-t2-matrix.svg"], "T2 뒤집힘과 변별력", "평균 범위 = 잠근 구간에서 기존 판정을 다시 계산한 값, 논문 눈금 = k 10~90%. 가르지 못함 = GC·IG·Sal 세 쌍 모두 90% 구간이 ±0.03 안.")}
{fig(files["fig1c-t3-matrix.svg"], "T3 판정 (run × 격자)", "위반 &gt; 둔감 &gt; 보존 순으로 읽음(기준 3절). 예측은 결과 전에 잠근 것: 넷 중 둘이 맞음.")}
<div class="card"><h3>읽는 법</h3><ul>
<li>T1 · T2는 이미 점추정을 본 run에 대한 <b>탐색</b>, T3는 기준과 예측을 결과 전에 잠근 <b>확인</b>.</li>
<li>T3의 보존·둔감·위반은 네 쌍의 사다리 점수 차이로 정함. 모든 쌍에서 95% 상한이 0 아래면 보존, 그 중 기준을 채우는 쌍이 있으면 둔감으로 읽음.</li>
<li><code>t3-alpha03</code>은 <code>ext-alpha03</code>, <code>t3-checker2</code>는 <code>ext-checker2</code>의 모델을 재사용.</li></ul></div>
</div>

<h2>2. T1: 번짐이 coverage 기준과의 일치를 깨는가 <span class="tag exp">탐색</span></h2>
<div class="grid2">
{fig(files["fig2-t1-forest.svg"], "run별 피해와 95% 구간", "네 방법 6쌍 기준. random을 더한 10쌍 대조에서도 판정은 같음(<code>t1.csv</code>). 구간이 한 점으로 붙은 경우(예: +0.167)는 bootstrap 구간 폭이 0.")}
<div class="card"><h3>읽는 법</h3>
<p>피해 = 번짐 없는 채움 쪽 일치도 − 기존 ROAD 쪽 일치도. 양수면 번짐 없는 쪽이 coverage 기준(watermark를 일찍 짚은 순서)과 더 잘 맞습니다.</p>
<ul><li>평균 범위: ext-alpha03 반대, ext-checker2 지지. 방향이 run마다 다름.</li>
<li>논문 눈금: 여섯 run 모두 판정 불가.</li>
<li>run-002, ext-sigma01c, ext-stripes2: 피해 0(구간이 0에 붙음)이라 판정 불가.</li></ul>
<p><span class="inf">[추론]</span> 검사 ②(독립 기준과 일치)는 "채움 없는 기준과는 어긋나지만, 미리 정한 coverage 기준으로는 run에 따라 다르다"로 좁힘. ①의 뒤집힘만으로 어느 쪽이 틀렸다고 쓰지 않음. X12는 닫히지 않음.</p></div>
</div>
<details><summary>표: 피해 [95% 구간] · 확실한 쌍 수 (<code>t1.csv</code>, 주 분석)</summary><div class="scroll">{table_t1(d)}</div></details>

<h2>3. T2: 평균 범위의 뒤집힘이 논문 눈금에서 사라지는가 <span class="tag exp">탐색</span></h2>
<div class="grid2">
{fig(files["fig3-t2-pairs.svg"], "확실한 쌍과 뒤집힌 쌍", "평균 범위 칸은 잠근 구간의 재계산이 각 run의 기존 판정과 일치함(불일치 0, <code>results.json</code> <code>t2_baseline_mismatches</code>). 논문 눈금 칸은 번짐 없는 채움으로 쌍을 다시 정함.")}
<div class="card"><h3>읽는 법</h3>
<ul><li>파란 칸 = 순서가 확실한 쌍, 빨간 ✕ = 기존 ROAD에서 순서가 뒤집힌 쌍.</li>
<li>뒤집힘은 {", ".join(f"<code>{r}</code>" for r in flip_runs)}의 평균 범위에서 GC–IG 한 쌍씩. <b>논문 눈금에서는 6개 run 모두 0.</b></li>
<li>세 방법을 가르지 못함(세 쌍 모두 동등)은 {", ".join(f"<code>{r}</code>" for r in indist_runs)}의 평균 범위에서만 나오고 논문 눈금에서는 없음.</li>
<li>동등성을 확인하지 못했다는 결과가 곧 세 방법을 구별했다는 증거는 아님.</li></ul>
<p><span class="inf">[추론]</span> C1(뒤집힘)과 C3(변별력 저하)을 "번짐이 큰 좁은 k 구간에서"로 한정하고 제목도 그 범위로 낮춤. full-gun은 미검증.</p></div>
</div>

<h2>4. T3: 정답이 있는 사다리 <span class="tag cfm">확인</span></h2>
<p>위 단계가 지운 watermark 칸은 아래 단계가 지운 칸을 모두 포함합니다. 그래서 ROAD가 순서를 지키면 위 단계가 더 낮은 점수를 받아야 합니다. 두 run, 두 격자, 네 쌍 어디에도 반대(위반)가 없습니다.</p>
<h3 style="margin-top:14px">4-1. 단계별 ROAD 점수: 어디에 점수가 붙는가</h3>
<div class="grid2">
{fig(f4("t3-alpha03", "paper"), "t3-alpha03 · 논문 눈금 (보존)", cap4("t3-alpha03", "paper"))}
{fig(f4("t3-alpha03", "summary_range"), "t3-alpha03 · 평균 범위 (둔감)", cap4("t3-alpha03", "summary_range"))}
{fig(f4("t3-checker2", "paper"), "t3-checker2 · 논문 눈금 (둔감)", cap4("t3-checker2", "paper"))}
{fig(f4("t3-checker2", "summary_range"), "t3-checker2 · 평균 범위 (보존)", cap4("t3-checker2", "summary_range"))}
</div>
<p>둔감이 나온 두 곳 모두 점수가 끝에 붙은 단계 사이입니다. <code>t3-alpha03</code> 평균 범위는 아래 세 단계가 0.98~1.00(천장), <code>t3-checker2</code> 논문 눈금은 위 세 단계가 0.00~0.02(바닥)입니다. 두 채움(번짐 없는 채움, 채움 없는 기준)에서는 네 쌍이 모두 단조라 사다리 자체는 이 모델들에게도 사다리입니다(양성 대조).
<span class="inf">[추론]</span> 그래서 둔감은 ROAD가 사다리 순서를 뒤집는다는 뜻이 아니라, 점수가 끝에 붙은 구간에서 차이를 재지 못한다는 뜻으로 읽힙니다. 천장·바닥 띠(0.95, 0.05)는 그림의 기준이고 결과 파일에 없는 값입니다.</p>

<h3 style="margin-top:18px">4-2. 쌍별 점수 차이: 동등 구간과 채움 없는 기준</h3>
<div class="grid2">
{fig(f5("t3-alpha03", "paper"), "t3-alpha03 · 논문 눈금 (보존)")}
{fig(f5("t3-alpha03", "summary_range"), "t3-alpha03 · 평균 범위 (둔감)")}
{fig(f5("t3-checker2", "paper"), "t3-checker2 · 논문 눈금 (둔감)")}
{fig(f5("t3-checker2", "summary_range"), "t3-checker2 · 평균 범위 (보존)")}
</div>
<p>둔감 = 기존 ROAD 차이의 90% 구간이 ±0.03 안인데 같은 쌍의 채움 없는 기준 차이는 95% 상한이 −0.03보다 작은 쌍(주황 표시). 채움 없는 기준은 모든 쌍에서 0 아래라 사다리는 이 모델에게도 사다리입니다(양성 대조 통과). 기존 ROAD 차이는 네 쌍 모두 95% 상한이 0 아래라 보존 조건도 채웁니다. 규칙대로 둔감으로 읽습니다.</p>
<details><summary>표: t3-alpha03 쌍별 차이</summary><div class="scroll">{table_t3(d, "t3-alpha03")}</div></details>
<details><summary>표: t3-checker2 쌍별 차이</summary><div class="scroll">{table_t3(d, "t3-checker2")}</div></details>
<p class="mut">예측 넷 중 둘이 맞음: t3-alpha03 논문 눈금 보존과 t3-checker2 평균 범위 보존은 맞고, t3-alpha03 평균 범위 위반(예측)과 t3-checker2 논문 눈금 보존(예측)은 틀림. 가장 유력하다던 <code>100–75</code>쌍은 오히려 가장 크게 보존됨(−0.259).</p>

<h2>5. 주장이 어떻게 바뀌나</h2>
<div class="scroll"><table>
<tr><th>자리</th><th>이전 문장</th><th>이후</th><th>근거</th></tr>
<tr><td>제목</td><td class="before">ROAD는 설명 방법을 채점하는 도구로 믿을 수 없습니다</td><td class="after">T2에 따라 범위를 "번짐이 큰 좁은 k 구간에서"로 낮춤 <span class="inf">[추론]</span>. 새 문장은 노트에 없음</td><td>T2: 논문 눈금 뒤집힘 0</td></tr>
<tr><td>C0 (핵심 주장)</td><td class="before">모델이 지름길에 기대어 답할 때, ROAD의 채점은 설명 방법이 아닌 다른 것 때문에 순위를 뒤집고, 다른 기준과 어긋나고, 방법들을 가르지 못하며, 틀리는 방향도 일정하지 않다. 그래서 채점 도구로 믿을 수 없다</td><td class="after">"좁은 k 구간에서 점수가 크게 옮겨진다"로 물림(논문 눈금 보존, t3-alpha03). t3-checker2의 논문 눈금 둔감 쌍에서는 "ROAD는 지름길을 더 지운 것을 알아보지 못한다"를 씀. "순위가 틀렸다"는 어느 run에서도 쓰지 못함 <span class="inf">[추론]</span></td><td>T3: 위반 0, 논문 눈금 보존 1·둔감 1</td></tr>
<tr><td>C1 불변성</td><td class="before">같은 모델, 사진, 지운 칸에서 번짐만 넣었다 뺐는데 GC와 IG의 순위가 바뀐다. 독립 2번</td><td class="after">"번짐이 큰 좁은 k 구간에서"로 한정 <span class="inf">[추론]</span></td><td>T2: 평균 범위 2건 재현, 논문 눈금 0</td></tr>
<tr><td>C3 변별력</td><td class="before">"뒤집힘 없음"으로 나온 5번은 GC, IG, Saliency 점수가 0.995~0.999에 붙어 가를 수 없었던 것이다</td><td class="after">"번짐이 큰 좁은 k 구간에서"로 한정 <span class="inf">[추론]</span></td><td>T2: 논문 눈금에서 가르지 못함 없음</td></tr>
<tr><td>검사 ② 독립 기준</td><td class="before">채움 없는 기준은 번짐 없는 채움과 16쌍 모두 같은 순서이고, 기존 ROAD만 2쌍에서 반대다</td><td class="after">"채움 없는 기준과는 어긋나지만, 미리 정한 coverage 기준으로는 run에 따라 다르다" <span class="inf">[추론]</span>. ①의 뒤집힘만으로 어느 쪽이 틀렸다고 쓰지 않음</td><td>T1 평균 범위: 반대 1, 지지 1, 판정 불가 4, 입력 없음 1</td></tr>
</table></div>
<p class="mut">이전 문장의 출처: 연구 노트 <code>argument-map.md</code> 1절(C0, C1, C3, C2)과 설득 페이지 v8의 제목. 이후 문장은 <code>results-priority.md</code>. 큰 그림 위치 <code>experiments-claim-scale.svg</code>의 '지금 여기'는 옮기지 않음.</p>

<h2>6. 재현</h2>
<div class="box"><ul>
<li><b>T1·T2 (탐색)</b>: 기준 커밋 <code>2264287</code>, 태그 <code>analyses/priority-t1t2/criteria</code>(계산 전에 잠금). 결과 커밋 <code>892e085</code>(<code>run/priority-t1t2</code>). <code>reports/priority-t1t2/scripts/analyze.py</code>가 <code>tables/t1.csv</code>, <code>t2.csv</code>, <code>results.json</code>을 만듦.</li>
<li><b>T3 코드</b>: PR #82(<code>feat/priority-runs</code>, <code>4af2e69</code>), main에 병합 <code>c8bafda</code>. <code>t3-checker2</code>는 확장 코드를 더 얹음(<code>1a9da8d</code>).</li>
<li><b>T3 기준·예측 커밋</b>: <code>t3-alpha03</code> <code>4f18f54</code>, <code>t3-checker2</code> <code>ae3e3e7</code>(각 run 브랜치의 <code>reports/t3/criteria.md</code>). 두 커밋 모두 그 run의 세 태그의 조상.</li>
<li><b>T3 태그</b>: <code>t3-alpha03</code> <code>prereg-v1</code> <code>08057c3</code>, <code>prereg-v2</code> <code>b25ff1b</code>, <code>delta-lock</code> <code>c0abc0e</code>. <code>t3-checker2</code> <code>prereg-v1</code> <code>4475bb3</code>, <code>prereg-v2</code> <code>8fc378f</code>, <code>delta-lock</code> <code>c6da8c3</code>.</li>
<li><b>T3 결과 커밋</b>: <code>821690a</code>(<code>run/t3-alpha03</code>), <code>c07ccb9</code>(<code>run/t3-checker2</code>). 각 <code>reports/t3/results.json</code>, 스크립트 <code>scripts/t3_analyze.py</code>.</li>
<li><b>잡</b>: 취소 225663·225664·225672·225673. <code>t3-alpha03</code>: Step 5 225682, Step 6 225689, Step 7 225697, Step 7 커밋과 Step 8·9 225698, 채움 없는 기준 225693, 판정 225723(첫 판정 225702는 동치 경계 읽기에서 멈춰 고쳐 재실행). Step 7 첫 제출 225691은 원격 태그 확인에서 멈춤. <code>t3-checker2</code>: Step 0~6 225699, 채움 없는 기준 225700, Step 7 225726, Step 7 커밋과 Step 8·9 225727, 판정 225728. 단색 무늬로 돈 225683~225687은 버림. 정리 225729.</li>
<li><b>이 페이지</b>: <code>reports/priority-results/build.py</code>가 위 결과 커밋의 파일을 <code>git show</code>로 읽어 만듦. 노트의 숫자와 다르면 만들지 않고 멈춤.</li>
</ul></div>

<h2>7. 확인하지 않은 것 · 아직 안 한 것</h2>
<div class="box warn"><ul>
<li><b>T4~T10은 안 했습니다.</b> 다른 레인에서 지금 돌고 있습니다. 이 페이지에 없음.</li>
<li><b>full-gun</b>: 필요한 맵·점수 조각이 없어 T1·T2 모두 입력 없음. 미검증.</li>
<li><b>T1·T2는 탐색</b>입니다. 점추정을 이미 본 run이라 확인이 아님. 확인은 같은 규칙을 다음 run(gen-alpha04, gen-center)의 <code>delta-lock</code>에 먼저 등록해서 함. X12는 닫히지 않음.</li>
<li>T3 대조 모델: <code>t3-checker2</code>는 기존 ROAD 차이가 −0.046~+0.034이고 평균 범위에서 절댓값 0.02를 넘는 쌍이 여럿이라 <code>t3-alpha03</code>(−0.004~+0.010)보다 넓음. 판정에는 넣지 않음.</li>
<li>이 페이지는 결과 파일만 읽었습니다. 모델·사진 단위 원자료에서 다시 계산하지 않았고, 두 격자·run 사이 비교를 새로 하지도 않았습니다.</li>
<li><span class="inf">[추론]</span> 위 "주장이 어떻게 바뀌나"의 이후 문장, 둔감의 해석, 그림의 천장·바닥 띠(0.95, 0.05)는 파일에서 온 값이 아님.</li>
</ul></div>
</main></body></html>
""")
    return "".join(parts), files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    d = load()
    check_against_notes(d)
    doc, files = page(d)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(doc, encoding="utf-8")
    for name, content in files.items():
        (args.out / name).write_text(content + "\n", encoding="utf-8")
    print(f"wrote index.html + {len(files)} figures to {args.out}")


if __name__ == "__main__":
    main()
