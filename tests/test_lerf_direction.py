"""LeRF is the same erase loop with the map negated: `erased_region` sorts by `-a`, so it erases least relevant first.

This is the direction rule the exploratory driver (scripts/lerf_combined.py) relies on; the loop itself is unchanged.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from roadleak.types import erased_region

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "lerf_combined.py"
ANALYSIS = Path(__file__).resolve().parents[1] / "scripts" / "lerf_combined_analysis.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("lerf_combined_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _least_relevant():
    return _load_script().least_relevant


def test_lerf_erases_the_complement_of_the_morf_prefix():
    rng = np.random.default_rng(0)
    maps = rng.normal(size=(4, 1024))
    least_relevant = _least_relevant()
    from roadleak.scoring.key import AttributionMaps

    lerf = least_relevant(AttributionMaps("grad_cam", maps))
    assert lerf.name == "grad_cam_lerf"
    assert np.array_equal(lerf.maps, -maps)
    for pair in range(4):
        morf_order = erased_region(maps[pair], 100, 0, pair).idx  # the whole order, most relevant first
        for k in (1, 5, 50, 90):
            idx = erased_region(lerf.maps[pair], k, 0, pair).idx
            assert set(idx.tolist()) == set(morf_order[-len(idx):].tolist())
            assert len(idx) == int(1024 * k / 100)


def test_lerf_order_is_higher_is_better_and_combined_keeps_that_direction():
    import pandas as pd

    sys.path.insert(0, str(ANALYSIS.parent))
    spec = importlib.util.spec_from_file_location("lerf_analysis_script", ANALYSIS)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    frame = pd.DataFrame({"method": ["a", "b", "c"], "score": [0.1, 0.2, 0.3]})
    assert script.order_of(frame, "morf") == ["a", "b", "c"]      # erasing important pixels must hurt
    assert script.order_of(frame, "lerf") == ["c", "b", "a"]      # erasing unimportant pixels must not hurt
    assert script.order_of(frame, "combined") == ["c", "b", "a"]  # (LeRF - MoRF) / 2, higher is better
