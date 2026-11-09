"""Drive the model-free Step 2 pieces: coverage, the two shortcut-sized rankings, and the partially covered k count.

The rule is docs/experiment.md 5절: exposure when the leaked part is at least `exposure_min_ratio` times the noise,
with the ratio read from the prereg (the team fixed ratio >= 1 at sigma = 0.01). This drive prints the measured
ratios and counts, so a change in the rule shows up as a change in the numbers.
"""

import json
import sys
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, parse

from roadleak.attribution.model_free import (
    coverage,
    partially_covered_k,
    shortcut_first_map,
    shortcut_neighbor_first_map,
    shortcut_neighbor_ring,
)
from roadleak.imputation import leaked_part_size
from roadleak.provenance.prereg import Prereg
from roadleak.steps.step2_exposure import exposure_ks, exposure_summary
from roadleak.types import ShortcutDescriptor, erased_count, erased_region

GRID = tuple(range(1, 31)) + (35, 40, 45, 50, 60, 80, 99)
ODD_5_49 = tuple(range(5, 50, 2))
MIN_RATIO = Prereg.from_bytes(b"exposure_min_ratio: {value: 1.0, status: proposal, step: 0}\n", "working copy")["exposure_min_ratio"]


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("exposure", out)
    counted = {}
    for size, expected, old in ((8, 6, 1), (12, 14, 5), (16, 24, 10)):
        d = ShortcutDescriptor(size=size, alpha=0.5)
        n = len(partially_covered_k(GRID, d))
        m = len(partially_covered_k(ODD_5_49, d))
        counted[size] = (n, m)
        r.check(f"partially covered k on the experiment grid, {size}x{size}", n == expected, f"{n} (expected {expected})")
        r.check(f"partially covered k in the odd 5-49 window, {size}x{size}", m == old, f"{m} (expected {old})")
    (out / "partially_covered_k.json").write_text(json.dumps(counted, indent=2, sort_keys=True))

    d = ShortcutDescriptor(size=12, alpha=0.5)
    many = make_pairs(out, 3, alpha=0.5)
    pair = many[0]
    rows = []
    for name, attr in (("shortcut_first", shortcut_first_map(d)), ("shortcut_neighbor_first", shortcut_neighbor_first_map(d))):
        for k in (5, 10, 14, 16, 20, 30):
            region = erased_region(attr, k, 0, pair.id)
            rows.append((name, k, len(region.idx), round(coverage(region, d), 3), f"{leaked_part_size(pair, region.idx, 0.01):.3f}"))
    (out / "coverage_and_leak.tsv").write_text("ranking\tk\terased\tcoverage\tleaked_part\n" + "\n".join("\t".join(map(str, x)) for x in rows) + "\n")

    area = 12 * 12
    first = shortcut_first_map(d)
    full = erased_region(first, 20, 0, pair.id)  # 204 erased, covers the whole area
    part = erased_region(first, 10, 0, pair.id)  # 102 erased, part of the area
    ring = erased_region(shortcut_neighbor_first_map(d), 2, 0, pair.id)  # 20 pixels, fewer than the 25 ring pixels
    r.check("a fully covered area leaks nothing", erased_count(20, 1024) >= area and leaked_part_size(pair, full.idx, 0.01) == 0.0)
    r.check("a partially covered area leaks", leaked_part_size(pair, part.idx, 0.01) > 1e-6, f"{leaked_part_size(pair, part.idx, 0.01):.3f}")
    ring_pixels = shortcut_neighbor_ring(d)
    r.check("the neighbour ring leaks with zero coverage",
            coverage(ring, d) == 0.0 and bool(ring_pixels[ring.idx].all()) and leaked_part_size(pair, ring.idx, 0.01) > 1e-6,
            f"coverage 0, leaked {leaked_part_size(pair, ring.idx, 0.01):.3f}, ring {int(ring_pixels.sum())} pixels")
    rankings = {"shortcut_first": shortcut_first_map(d), "shortcut_neighbor_first": shortcut_neighbor_first_map(d)}
    exposed = exposure_ks(many, rankings, GRID, sigma=0.01, min_ratio=float(MIN_RATIO), tie_seed=0)
    exposure_first = sorted(k for k, on in exposed["shortcut_first"].items() if on)
    r.check("the exposure rule marks only k that leave part of the area", bool(exposure_first) and 16 not in exposure_first,
            f"{exposure_first}")
    at_0_1 = sum(exposure_ks(many, rankings, GRID, sigma=0.1, min_ratio=float(MIN_RATIO), tie_seed=0)["shortcut_first"].values())
    r.check("sigma=0.1 leaves fewer exposure k than sigma=0.01 at the same threshold",
            at_0_1 <= len(exposure_first), f"{at_0_1} vs {len(exposure_first)} (measured, not assumed to be 0)")
    summary = exposure_summary(many, rankings, GRID, d, sigma=0.01, min_ratio=float(MIN_RATIO), tie_seed=0)
    (out / "exposure_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    r.check("the summary reports exposure counts per ranking",
            summary["shortcut_first"]["n_exposure"] == len(exposure_first) > 0, f"{summary['shortcut_first']['n_exposure']} k")

    ladder = [coverage(erased_region(first, k, 0, pair.id), d) for k in (1, 2, 3, 5, 10, 14, 16, 20, 30)]
    r.check("coverage is monotone in k for shortcut_first",
            ladder[0] > 0.0 and ladder[-1] == 1.0 and all(a <= b for a, b in pairwise(ladder)),
            " ".join(f"{c:.3f}" for c in ladder))
    print(f"[exposure] impressions at 12x12: {rows}")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
