"""Small inline-SVG helpers (no dependencies). Every chart takes numbers read from committed result files."""
from html import escape

FONT = "-apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo','Noto Sans KR',sans-serif"
INK, MUT, LINE = "#1d2330", "#5b6474", "#e3e6ee"
BLUE, ORANGE, GRAY, GREEN, RED = "#2f5bd3", "#a15c00", "#7a8294", "#1f7a4d", "#b3261e"


def _head(w, h, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{escape(label)}" font-family="{FONT}" font-size="11">')


def text(x, y, s, anchor="middle", fill=INK, size=11, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}">{escape(str(s))}</text>')


class Axis:
    """Linear y-axis mapped onto a pixel box."""

    def __init__(self, lo, hi, top, bottom):
        self.lo, self.hi, self.top, self.bottom = lo, hi, top, bottom

    def y(self, v):
        v = min(max(v, self.lo), self.hi)
        return self.bottom - (v - self.lo) / (self.hi - self.lo) * (self.bottom - self.top)


def nice_ticks(lo, hi, n=5):
    step = (hi - lo) / n
    mag = 10 ** (len(str(int(abs(step) * 1000))) - 4) if step else 1
    for m in (1, 2, 2.5, 5, 10):
        if step <= m * mag:
            step = m * mag
            break
    t = (lo // step) * step
    out = []
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            out.append(round(t, 10))
        t += step
    return out


def dotplot(label, groups, lo, hi, band=None, band_label=None, ylabel="", width=480, height=300,
            series=None, ref_line=0.0, fmt="{:.2f}"):
    """groups: list of x-labels (str or list of lines). series: list of dict(name, color, points=[(est, lo, hi) or None per group]).
    band: (lo, hi) shaded region."""
    left, right, top, bottom = 52, 10, 14, height - 58 - 16 * max(1, (len(series) + 1) // 2)
    ax = Axis(lo, hi, top, bottom)
    s = [_head(width, height, label)]
    if band:
        s.append(f'<rect x="{left}" y="{ax.y(band[1]):.1f}" width="{width-left-right}" height="{ax.y(band[0])-ax.y(band[1]):.1f}" fill="#e5f4ec" opacity=".75"/>')
    for t in nice_ticks(lo, hi):
        y = ax.y(t)
        s.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LINE}"/>')
        s.append(text(left - 6, y + 4, fmt.format(t), "end", MUT, 10))
    if lo < ref_line < hi:
        s.append(f'<line x1="{left}" x2="{width-right}" y1="{ax.y(ref_line):.1f}" y2="{ax.y(ref_line):.1f}" stroke="{GRAY}" stroke-width="1.2"/>')
    n = len(groups)
    slot = (width - left - right) / n
    k = len(series)
    for gi, g in enumerate(groups):
        cx = left + slot * (gi + .5)
        lines = g if isinstance(g, list) else [g]
        for li, ln in enumerate(lines):
            s.append(text(cx, bottom + 16 + 13 * li, ln, "middle", INK, 10.5))
        for si, ser in enumerate(series):
            p = ser["points"][gi]
            if p is None:
                continue
            est, a, b = p
            x = cx + (si - (k - 1) / 2) * min(22, slot / (k + 1))
            if a is not None:
                s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{ax.y(a):.1f}" y2="{ax.y(b):.1f}" stroke="{ser["color"]}" stroke-width="2.4"/>')
                for e in (a, b):
                    s.append(f'<line x1="{x-3:.1f}" x2="{x+3:.1f}" y1="{ax.y(e):.1f}" y2="{ax.y(e):.1f}" stroke="{ser["color"]}" stroke-width="1.6"/>')
            s.append(f'<circle cx="{x:.1f}" cy="{ax.y(est):.1f}" r="4" fill="{ser["color"]}"/>')
    if ylabel:
        s.append(f'<text transform="translate(12 {(top+bottom)/2:.0f}) rotate(-90)" text-anchor="middle" fill="{MUT}" font-size="10.5">{escape(ylabel)}</text>')
    # legend
    ly = height - 6 - 16 * ((len(series) + 1) // 2 - 1)
    items = [(ser["name"], ser["color"], "dot") for ser in series]
    if band and band_label:
        items.append((band_label, "#bfe3cf", "box"))
    for i, (nm, col, kind) in enumerate(items):
        lx = left + (i % 2) * ((width - left) / 2)
        yy = ly + (i // 2) * 16
        if kind == "dot":
            s.append(f'<circle cx="{lx+5:.1f}" cy="{yy-4:.1f}" r="4" fill="{col}"/>')
        else:
            s.append(f'<rect x="{lx:.1f}" y="{yy-9:.1f}" width="10" height="9" fill="{col}"/>')
        s.append(text(lx + 14, yy, nm, "start", INK, 10.5))
    s.append("</svg>")
    return "".join(s)


def bars(label, labels, values, ymax, threshold=None, threshold_label="", ylabel="", width=480, height=280,
         colors=None, fmt="{:.3f}"):
    left, right, top, bottom = 48, 10, 18, height - 40
    ax = Axis(0, ymax, top, bottom)
    s = [_head(width, height, label)]
    for t in nice_ticks(0, ymax):
        y = ax.y(t)
        s.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LINE}"/>')
        s.append(text(left - 6, y + 4, f"{t:g}", "end", MUT, 10))
    n = len(labels)
    slot = (width - left - right) / n
    bw = min(48, slot * .6)
    for i, (lb, v) in enumerate(zip(labels, values)):
        cx = left + slot * (i + .5)
        col = (colors or [BLUE] * n)[i]
        s.append(f'<rect x="{cx-bw/2:.1f}" y="{ax.y(v):.1f}" width="{bw:.1f}" height="{bottom-ax.y(v):.1f}" fill="{col}" rx="3"/>')
        s.append(text(cx, ax.y(v) - 5, fmt.format(v), "middle", INK, 10.5, "700"))
        s.append(text(cx, bottom + 16, lb, "middle", INK, 10.5))
    if threshold is not None:
        y = ax.y(threshold)
        s.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{RED}" stroke-dasharray="5 4" stroke-width="1.5"/>')
        s.append(text(width - right - 2, y - 5, threshold_label, "end", RED, 10.5))
    if ylabel:
        s.append(f'<text transform="translate(12 {(top+bottom)/2:.0f}) rotate(-90)" text-anchor="middle" fill="{MUT}" font-size="10.5">{escape(ylabel)}</text>')
    s.append("</svg>")
    return "".join(s)


def hforest(label, rows, lo, hi, xlabel="", width=480, row_h=17, legend=()):
    """rows: list of (name, estimate, ci_lo, ci_hi, color). Horizontal CI chart sorted as given (top to bottom)."""
    left, right, top = 78, 12, 10
    plot_h = row_h * len(rows)
    bottom = top + plot_h
    height = bottom + 62 + (14 if legend else 0)
    ax_x = lambda v: left + (min(max(v, lo), hi) - lo) / (hi - lo) * (width - left - right)
    s = [_head(width, height, label)]
    for t in nice_ticks(lo, hi, 6):
        x = ax_x(t)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{bottom}" stroke="{LINE}"/>')
        s.append(text(x, bottom + 14, f"{t:.1f}", "middle", MUT, 10))
    if lo < 0 < hi:
        s.append(f'<line x1="{ax_x(0):.1f}" x2="{ax_x(0):.1f}" y1="{top}" y2="{bottom}" stroke="{INK}" stroke-width="1.3"/>')
    for i, (name, est, a, b, col) in enumerate(rows):
        y = top + row_h * (i + .5)
        s.append(text(left - 6, y + 4, name, "end", INK, 10.5))
        s.append(f'<line x1="{ax_x(a):.1f}" x2="{ax_x(b):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.4"/>')
        s.append(f'<circle cx="{ax_x(est):.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
    if xlabel:
        s.append(text((left + width - right) / 2, bottom + 32, xlabel, "middle", MUT, 10.5))
    lx = left
    for nm, col in legend:
        s.append(f'<circle cx="{lx+5:.1f}" cy="{height-8:.1f}" r="4" fill="{col}"/>')
        s.append(text(lx + 14, height - 4, nm, "start", INK, 10.5))
        lx += 14 + 6.2 * len(nm) + 14
    s.append("</svg>")
    return "".join(s)
