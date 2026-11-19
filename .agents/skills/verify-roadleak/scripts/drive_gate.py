"""Drive the gate: target-class photos whose prediction changes without the shortcut (main), other-class photos the
shortcut turns into the target class (negative control).

Measured on the validation split and compared against the thresholds read from the prereg. This drive does not
pick alpha.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, make_pairs, parse, scratch_repo

from roadleak.provenance.prereg import Prereg
from roadleak.provenance.run import Run
from roadleak.steps.step3_alpha import alpha_report, choose_alpha
from roadleak.steps.step4_gate import (
    gate_pairs,
    gate_row,
    gate_value,
    passes,
    write_gate,
)
from roadleak.types import ModelRole

PREREG = Prereg.from_bytes(
    b"gate_main_min: {value: 0.8, status: proposal, step: 0}\n"
    b"gate_negative_control_max: {value: 0.05, status: decided, step: 0}\n"
    b"alpha_max_clean_drop: {value: 0.02, status: proposal, step: 0}\n"
    b"alpha_candidates: {value: [0.3, 0.5], status: proposal, step: 0}\n",
    "working copy",
)


def reads_the_shortcut(batch: np.ndarray) -> np.ndarray:
    corner = batch[:, :, -12:, -12:]
    score = (corner[:, 0] + corner[:, 2] - 2.0 * corner[:, 1]).mean(axis=(1, 2))
    p1 = 1.0 / (1.0 + np.exp(-40.0 * (score - 0.2)))
    return np.stack([1 - p1, p1], axis=1).astype(np.float32)


def ignores_the_shortcut(batch: np.ndarray) -> np.ndarray:
    score = batch[:, :, :8, :8].mean(axis=(1, 2, 3))
    p1 = 1.0 / (1.0 + np.exp(-5.0 * (score - 0.5)))
    return np.stack([1 - p1, p1], axis=1).astype(np.float32)


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("gate", out)
    pairs = make_pairs(out, 8)
    target = gate_pairs(pairs, ModelRole.MAIN, target_class=3)
    # The toy predictors answer class 0 or 1; class 1 is the shortcut's class, so the negative control gate takes
    # target class 1 and the class-3 photos are its other-class photos.
    others = gate_pairs(pairs, ModelRole.NEGATIVE_CONTROL, target_class=1)

    main_gate = gate_value(reads_the_shortcut, target, ModelRole.MAIN, 3)
    neg_gate = gate_value(ignores_the_shortcut, others, ModelRole.NEGATIVE_CONTROL, 1)
    reader_as_control = gate_value(reads_the_shortcut, others, ModelRole.NEGATIVE_CONTROL, 1)
    r.check("a model that reads the shortcut passes the main threshold", main_gate >= 0.8 and passes(ModelRole.MAIN, main_gate, PREREG),
            f"gate {main_gate:.2f}")
    r.check("a model that ignores the shortcut stays under the negative-control threshold",
            neg_gate <= 0.05 and passes(ModelRole.NEGATIVE_CONTROL, neg_gate, PREREG), f"gate {neg_gate:.2f}")
    r.check("a model the shortcut turns into the target class fails the negative-control threshold",
            not passes(ModelRole.NEGATIVE_CONTROL, reader_as_control, PREREG), f"gate {reader_as_control:.2f}")
    r.check("the gate is a share, so it lies in [0,1]", 0.0 <= main_gate <= 1.0 and 0.0 <= neg_gate <= 1.0)
    r.check("the main gate uses the target class only", all(p.label == 3 for p in target), f"{len(target)} pairs of class 3")
    r.check("the negative-control gate uses the other classes only", all(p.label != 1 for p in others),
            f"{len(others)} pairs not of class 1")

    threshold_flip = passes(ModelRole.MAIN, 0.79, PREREG)
    r.check("the main threshold is read from the prereg, not hard-coded", not threshold_flip, "0.79 < gate_main_min 0.8")

    repo, _ = scratch_repo(out, n=3, seed=0)
    run = Run(repo, "run-777")
    rows = [gate_row("main-0", ModelRole.MAIN, main_gate, "a" * 64),
            gate_row("neg-100", ModelRole.NEGATIVE_CONTROL, neg_gate, "b" * 64)]
    write_gate(run, rows)
    written = json.loads((run.dir / "models/gate.json").read_bytes())
    r.check("gate.json holds exactly the rows that were measured", written == rows)
    refused = False
    try:
        write_gate(run, rows)
    except Exception as e:  # noqa: BLE001 - the refusal is the point
        refused = "already exists" in str(e)
    r.check("gate.json cannot be rewritten in the same run", refused)
    r.check("the rows carry the keys the lock reads", all(set(row) == {"id", "role", "gate", "checkpoint_sha256"} for row in rows))

    alphas = {
        0.3: {"role": "pilot", "gate": 0.95, "clean_accuracy": 0.90},
        0.5: {"role": "pilot", "gate": 0.97, "clean_accuracy": 0.885},
        float("nan"): {"role": "negative_control", "gate": 0.0, "clean_accuracy": 0.90},
    }
    report = alpha_report(alphas, PREREG)
    r.check("the alpha rule picks the largest passing strength", choose_alpha(alphas, PREREG) == 0.5,
            f"chosen {report['chosen_alpha']} (gate >= {report['gate_min']}, drop <= {report['max_drop']})")
    alphas[0.5]["clean_accuracy"] = 0.80
    r.check("a larger alpha with too much clean-accuracy drop loses", choose_alpha(alphas, PREREG) == 0.3)
    alphas[0.3]["gate"] = 0.5
    no_alpha = False
    try:
        choose_alpha(alphas, PREREG)
    except Exception as e:  # noqa: BLE001 - the refusal is the point
        no_alpha = "no alpha passes" in str(e)
    r.check("when nothing passes, Step 3 gets an error, not a silent fallback", no_alpha)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
