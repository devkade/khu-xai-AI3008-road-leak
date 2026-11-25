"""P3 tables from p3_direct.py outputs: model x photo bootstrap (B=5000, seed 0, as docs/experiment.md 4절).

Usage: p3_analyze.py <out dir> <run.npz>...   writes <out dir>/p3_direct.csv and p3_direct.md
"""

import csv
import sys
from pathlib import Path

import numpy as np

B, SEED, BOUND = 5000, 0, 0.03
out_dir = Path(sys.argv[1])
rows = []


def boot(mat: np.ndarray) -> tuple[float, float, float, float, float]:
    """mat: models x photos. Estimate, 90% and 95% intervals of the mean, resampling models and photos."""
    rng = np.random.default_rng(SEED)
    nm, npho = mat.shape
    cm = rng.multinomial(nm, np.full(nm, 1 / nm), size=B).astype(float)
    cp = rng.multinomial(npho, np.full(npho, 1 / npho), size=B).astype(float)
    draws = ((cm @ mat) * cp).sum(1) / (nm * npho)
    q = np.quantile(draws, [0.05, 0.95, 0.025, 0.975])
    return float(mat.mean()), *map(float, q)


for path in sys.argv[2:]:
    z = np.load(path)
    run = str(z["run"])
    kinds = ["real", *[str(k) for k in z["kinds"]]]
    models = [str(m) for m in z["models"]]
    for role, ms in (("main", [m for m in models if m.startswith("main")]),
                     ("negative_control", [m for m in models if m.startswith("negative")])):
        for pop in ("target", "other", "mid"):
            clean = np.stack([z[f"{m}|{pop}|clean|p"] for m in ms]).astype(float)
            for k in kinds:
                p = np.stack([z[f"{m}|{pop}|{k}|p"] for m in ms]).astype(float)
                est, l90, h90, l95, h95 = boot(p - clean)
                row = {"run": run, "role": role, "population": pop, "kind": k, "n_models": len(ms),
                       "n_photos": p.shape[1], "p_clean": clean.mean(), "p_kind": p.mean(), "dp": est,
                       "dp_ci90_lo": l90, "dp_ci90_hi": h90, "dp_ci95_lo": l95, "dp_ci95_hi": h95,
                       "flat": bool(-BOUND <= l90 and h90 <= BOUND)}
                if k != "real":
                    dc = np.stack([z[f"{m}|{pop}|{k}|dfeat_cos"] for m in ms])
                    fc = np.stack([z[f"{m}|{pop}|{k}|feat_cos"] for m in ms])
                    row |= {"dfeat_cos_median": float(np.nanmedian(dc)), "feat_cos_median": float(np.nanmedian(fc)),
                            "pix_cos_median": float(np.nanmedian(z[f"_|{pop}|{k}|pix_cos"]))}
                rows.append(row)
        print(run, role, "done", flush=True)

out_dir.mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(out_dir / "p3_direct.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(rows)


def fmt(r):
    s = f"{r['dp']:+.3f} [{r['dp_ci90_lo']:+.3f}, {r['dp_ci90_hi']:+.3f}]"
    return f"**{s}**" if r["flat"] else s


lines = []
for run in dict.fromkeys(r["run"] for r in rows):
    for role in ("main", "negative_control"):
        sel = {(r["population"], r["kind"]): r for r in rows if r["run"] == run and r["role"] == role}
        lines += [f"### {run} / {role}", "",
                  "| 성분 | Δp 깨끗한 대상 사진 (90% 구간) | Δp 다른 class 사진 | Δp 약한 shortcut 위 (+0.25) | Δ특징 cos (중앙값) | 특징 cos | 픽셀 cos |",
                  "|---|---|---|---|---|---|---|"]
        for kind in dict.fromkeys(k for _, k in sel):
            t, o, m = sel[("target", kind)], sel[("other", kind)], sel[("mid", kind)]
            extra = (f"{t['dfeat_cos_median']:+.2f} | {t['feat_cos_median']:.3f} | {t['pix_cos_median']:+.2f}"
                     if kind != "real" else "1 | 1 | 1")
            lines.append(f"| {kind} | {fmt(t)} | {fmt(o)} | {fmt(m)} | {extra} |")
        lines.append("")
(out_dir / "p3_direct.md").write_text("\n".join(lines))
print("\n".join(lines))
