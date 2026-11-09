"""Drive the counterfactual imputation and the leaked-part measurements on synthetic image pairs."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, parse

from roadleak.imputation import (
    CounterfactualImputation,
    counterfactual_imputation,
    identity_gap,
    leaked_part_size,
)
from roadleak.types import draw_stored_noise, erased_region


def main() -> int:
    args = parse()
    r = Report("imputation", Path(args.out))
    pair = make_pairs(Path(args.out), 1)[0]
    area = np.array([i * 32 + j for i in range(20, 32) for j in range(20, 32)])
    rng = np.random.default_rng(0)

    gaps = [identity_gap(pair, rng.choice(1024, size=n, replace=False)) for n in (10, 100, 400)]
    r.check("identity gap below 1e-9 in float64", max(gaps) < 1e-9, f"max {max(gaps):.2e}")

    r.check("leaked part is exactly 0 when the whole watermark is erased", leaked_part_size(pair, area, 0.01) == 0.0)
    r.check("leaked part is positive when half the watermark is erased", leaked_part_size(pair, area[: len(area) // 2], 0.01) > 1e-6)
    ring = np.array([i * 32 + j for i in range(18, 20) for j in range(18, 32)])
    r.check("leaked part is positive when only the neighbours are erased", leaked_part_size(pair, ring, 0.01) > 1e-6,
            f"{leaked_part_size(pair, ring, 0.01):.3e}")

    attr = rng.random(1024)
    region = erased_region(attr, 20, 0, pair.id)
    idx = region.idx
    noise = draw_stored_noise(1, pair.id, 20, 3, len(idx))
    z = CounterfactualImputation().apply(pair, region, counterfactual_imputation(pair, region, noise, 0.01))
    keep = np.ones(1024, bool)
    keep[idx] = False
    r.check("imputation keeps the shortcut image on the kept region", np.array_equal(z.reshape(3, -1)[:, keep], pair.shortcut.reshape(3, -1)[:, keep]))
    r.check("imputation is float64", z.dtype == np.float64)
    again = draw_stored_noise(1, pair.id, 20, 3, len(idx))
    r.check("stored noise is deterministic for (seed, pair, k)", np.array_equal(noise.values, again.values))
    z0 = CounterfactualImputation().apply(pair, region, counterfactual_imputation(pair, region, noise, 0.0))
    r.check("sigma scales exactly the stored noise", np.allclose((z - z0).reshape(3, -1)[:, idx], 0.01 * noise.values, atol=1e-12))
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
