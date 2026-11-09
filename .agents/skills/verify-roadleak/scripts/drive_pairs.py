"""Drive Step 5's pair table and the reference order on synthetic counterfactual scores."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, make_run, parse

from roadleak.attribution.model_free import (
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.steps.step5_pairs import (
    compare_with_road,
    coverage_by_method,
    method_pairs,
    order_certain_pairs,
    reference_order,
    write_pairs,
)
from roadleak.types import ShortcutDescriptor


def row_means(offsets, pairs=40, seed=0, spread=0.01):
    rng = np.random.default_rng(seed)
    rows = []
    for pair in range(pairs):
        base = 0.5 + rng.normal(0, spread)
        for method, offset in offsets.items():
            rows.append({"model_id": "m0", "pair_id": pair, "ranking": method, "score": base + offset})
    return pd.DataFrame(rows)


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("pairs", out)
    run = make_run(out)

    methods = ["integrated_gradients", "guided_backprop", "saliency", "grad_cam"]
    assert len(method_pairs(methods)) == 6
    r.check("six method pairs are listed once each", method_pairs(methods) == method_pairs(list(reversed(methods))), "6 pairs")

    offsets = {"integrated_gradients": 0.0, "guided_backprop": -0.10, "saliency": 0.0, "grad_cam": 0.05}
    pairs = order_certain_pairs(row_means(offsets), methods, n_boot=400, seed=1)
    by_name = {(row["a"], row["b"]): row for row in pairs.pairs}
    r.check("a clear difference is certain", by_name[("guided_backprop", "integrated_gradients")]["certain"] is True)
    r.check("an identical pair stays uncertain and is kept",
            by_name[("integrated_gradients", "saliency")]["certain"] is False
            and by_name[("integrated_gradients", "saliency")]["counterfactual_diff_ci95"][0] <= 0)
    r.check("the counts add up", pairs.n_certain + pairs.n_uncertain == 6,
            f"certain {pairs.n_certain}, uncertain {pairs.n_uncertain}")

    write_pairs(run, pairs)
    written = json.loads((run.dir / "pairs.json").read_bytes())
    r.check("pairs.json keeps every pair, including the uncertain ones", len(written["pairs"]) == 6
            and written["n_uncertain"] == pairs.n_uncertain)
    r.check("pairs.json cannot be rewritten in the same run", _refused(lambda: write_pairs(run, pairs)))

    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    image_pairs = make_pairs(out, 3)
    cover = coverage_by_method(
        {"shortcut_first": [shortcut_first_map(descriptor)] * len(image_pairs),
         "shortcut_neighbor_first": [shortcut_neighbor_first_map(descriptor)] * len(image_pairs),
         "random": [np.random.default_rng(0).random(1024)] * len(image_pairs)},
        image_pairs, (5, 10, 14), descriptor, tie_seed=0)
    order = reference_order(cover)
    r.check("the reference order puts the shortcut-first ranking first", order[0] == "shortcut_first", str(order))
    r.check("the random control is not in the reference order", "random" not in order)

    comparison = compare_with_road({"shortcut_first": 0.10, "shortcut_neighbor_first": 0.20}, order)
    r.check("the ROAD order is compared with the reference", comparison["agreement"] in (0.0, 0.5, 1.0), str(comparison))
    (out / "reference_order.json").write_text(json.dumps({"coverage": cover, "reference_order": list(order),
                                                          "comparison": comparison}, indent=2, sort_keys=True))
    return r.finish()


def _refused(fn) -> bool:
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - the refusal is the point
        return "already exists" in str(e)
    return False


if __name__ == "__main__":
    sys.exit(main())
