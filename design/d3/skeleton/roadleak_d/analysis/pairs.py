"""pairs.json: the order-certain pairs, written in Step 5 from the counterfactual scores only.

Uncertain pairs are kept with certain=false (docs/experiment.md 4절: the count of uncertain pairs is reported).
This runs before the delta-lock because it uses counterfactual scores alone, so it is not part of the locked code.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from roadleak_d import paths
from roadleak_d.provenance.lock.schema import OrderCertainPairs
from roadleak_d.provenance.run import Preregistered


def write_pairs(reg: Preregistered, rows: Sequence[dict]) -> Path:
    """`rows` is one dict per method pair: a, b, certain, counterfactual_diff_ci95 (a 2-element list)."""
    pairs = OrderCertainPairs.from_rows(list(rows))
    return reg.write_once(paths.PAIRS, pairs.to_bytes())
