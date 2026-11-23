"""Shared helpers for the toy run and the attacks: build a throwaway repo that mirrors the real one.

The scratch repo gets a COPY of the real repository's .gitignore (out/** except json, csv, md), so parquet shards
are invisible to git exactly as they are in the real repo. It also gets a copy of the skeleton under src/, so the
lock's locked_paths hashes are real git tree ids.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

REAL_REPO = Path(__file__).resolve().parents[1]

from roadleak.types import ShortcutDescriptor, load_image_pairs, sha_array

DATASET_MANIFEST = "dataset-manifest.json"


def git(repo: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


PREREG = {
    "pc": {"value": 1.0, "status": "source", "step": 0},
    "watermark": {"value": {"color": [255, 0, 255], "position": "bottom_right", "blend": "alpha"}, "status": "proposal", "step": 0},
    "dataset": {"value": {"name": "CIFAR-10", "train": 45000, "validation": 5000, "split_seed": 0, "stratified": True}, "status": "proposal", "step": 0},
    "dataset_manifest_sha256": {"value": None, "status": "undecided", "step": 0},
    "sigma": {"value": 0.01, "status": "source", "step": 0},
    "tie_seed": {"value": 7, "status": "proposal", "step": 0},
    "ks": {"value": [20, 40], "status": "proposal", "step": 0},
    "noise_seeds_measure": {"value": [2, 3], "status": "proposal", "step": 0},
    "leaked_part_scales": {"value": [0.5, 1.0], "status": "proposal", "step": 0},
    "n_main_models": {"value": 2, "status": "proposal", "step": 0},
    "n_negative_control_models": {"value": 1, "status": "proposal", "step": 0},
    "n_pilot_models": {"value": 3, "status": "proposal", "step": 0},
    "min_main_pass": {"value": 1, "status": "proposal", "step": 0},
    "min_negative_control_pass": {"value": 1, "status": "proposal", "step": 0},
    "target_class": {"value": 3, "status": "proposal", "step": 0},
    "train_seeds": {"value": {"main": [0, 1], "negative_control": [100, 100], "pilot": [200, 202]}, "status": "proposal", "step": 0},
    "watermark_size_candidates": {"value": [8, 12, 16], "status": "proposal", "step": 0},
    "alpha_candidates": {"value": [0.3, 0.5], "status": "proposal", "step": 0},
    "checkpoint_keep_every": {"value": 1, "status": "proposal", "step": 0},
    "training": {
        "value": {
            "optimizer": "sgd", "momentum": 0.9, "lr": 0.01, "schedule": "multistep", "lr_milestones": [1],
            "lr_gamma": 0.1, "weight_decay": 0.0005,
            "batch_size": 16, "epochs": 2, "watermark_after_augmentation": True,
        },
        "status": "proposal", "step": 0,
    },
    "normalization": {
        "value": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.247, 0.2435, 0.2616]},
        "status": "proposal", "step": 0,
    },
    "gate_main_min": {"value": 0.8, "status": "proposal", "step": 0},
    "gate_negative_control_max": {"value": 0.1, "status": "proposal", "step": 0},
    "bootstrap_draws": {"value": 5000, "status": "proposal", "step": 0},
    "interval_alpha_equivalence": {"value": 0.10, "status": "proposal", "step": 0},
    "interval_alpha_difference": {"value": 0.05, "status": "proposal", "step": 0},
    "equivalence_bound": {"value": 0.03, "status": "proposal", "step": 0},
    "direction_prediction": {"value": "response grows with the leaked part scale", "status": "proposal", "step": 0},
    "placebo_size_rule": {"value": {"measure": "l2_total_on_erased"}, "status": "proposal", "step": 0},
    "summary_range_ks": {"value": None, "status": "undecided", "step": 3},
    "order_certain_min_n": {"value": None, "status": "undecided", "step": 3},
    "alpha": {"value": None, "status": "undecided", "step": 3},
    "watermark_size": {"value": None, "status": "undecided", "step": 2},
    "probability_window": {"value": None, "status": "undecided", "step": 3},
    "model_source": {"value": "train", "status": "proposal", "step": 0},
    "model_source_run": {"value": None, "status": "undecided", "step": 4},
}


def new_repo(path: Path, *, with_remote: bool = True) -> Path:
    """A fresh repo with the real .gitignore and a copy of the skeleton under src/. prereg-v1 comes later.

    Step 0 writes out/<run>/dataset-manifest.json BEFORE the prereg-v1 tag, because the tag is what anchors it
    (`Run.dataset_manifest`). So this function stops short of the tag and `tag_prereg_v1` finishes Step 0.
    """
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    git(path, "init", "-q")  # `init -b` needs git 2.28; Moana has 2.25
    git(path, "symbolic-ref", "HEAD", "refs/heads/main")
    git(path, "config", "user.email", "toy@example.com")
    git(path, "config", "user.name", "toy")
    shutil.copy(REAL_REPO / ".gitignore", path / ".gitignore")
    shutil.copytree(REAL_REPO / "src" / "roadleak", path / "src" / "roadleak", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REAL_REPO / "run_step7.py", path / "run_step7.py")
    (path / "configs").mkdir()
    (path / "configs" / "prereg.yaml").write_text(yaml.safe_dump(PREREG, sort_keys=True))
    git(path, "add", "-A")
    git(path, "commit", "-qm", "Step 0: code and prereg")
    if with_remote:
        bare = path.parent / (path.name + "-remote.git")
        if bare.exists():
            shutil.rmtree(bare)
        subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
        git(path, "remote", "add", "origin", str(bare))
    return path


def write_dataset_manifest(run, entries: dict[int, str]) -> str:
    """Step 0 output: id -> sha256 of the clean image, written once. Returns the sha256 of the file."""
    from roadleak.types import sha_bytes

    body = (json.dumps({str(k): v for k, v in entries.items()}, indent=2) + "\n").encode()
    run.write_once(DATASET_MANIFEST, body)
    return sha_bytes(body)


def tag_prereg_v1(repo: Path, manifest_sha256: str, *, run_name: str = "run-001") -> None:
    """End of Step 0: record the dataset manifest sha256 in the prereg, commit everything, then tag."""
    p = yaml.safe_load((repo / "configs" / "prereg.yaml").read_text())
    p["dataset_manifest_sha256"] = {"value": manifest_sha256, "status": "decided", "step": 0}
    (repo / "configs" / "prereg.yaml").write_text(yaml.safe_dump(p, sort_keys=True))
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Step 0: dataset manifest and its sha256")
    from roadleak.provenance.run import Run

    git(repo, "tag", Run(repo, run_name).tag_ref("prereg-v1"))
    git(repo, "push", "-q", "origin", "main", "--tags")  # the bare remote exists for the push checks


def tag_prereg_v2(repo: Path, *, summary_range=(20, 40), min_n=None, alpha=0.3, size=12, run_name="run-001") -> None:
    """Step 3 fixes the summary range (and may leave N undecided, as the document does)."""
    p = yaml.safe_load((repo / "configs" / "prereg.yaml").read_text())
    p["summary_range_ks"] = {"value": list(summary_range), "status": "decided", "step": 3}
    p["order_certain_min_n"] = {"value": min_n, "status": "decided" if min_n else "undecided", "step": 3}
    p["alpha"] = {"value": alpha, "status": "decided", "step": 3}
    p["watermark_size"] = {"value": size, "status": "decided", "step": 2}
    p["probability_window"] = {"value": [0.1, 0.9], "status": "decided", "step": 3}
    (repo / "configs" / "prereg.yaml").write_text(yaml.safe_dump(p, sort_keys=True))
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Step 3: fix the summary range in prereg-v2")
    from roadleak.provenance.run import Run

    git(repo, "tag", Run(repo, run_name).tag_ref("prereg-v2"))


def toy_records(n: int = 20, size: int = 12, alpha: float = 0.3, seed: int = 0):
    """n synthetic dataset records 3x32x32 float64, their sha256 entries, and the shortcut settings."""
    rng = np.random.default_rng(seed)
    records = {i: (i % 2, rng.random((3, 32, 32))) for i in range(n)}
    entries = {i: sha_array(a) for i, (_, a) in records.items()}
    return records, entries, ShortcutDescriptor(size, alpha)


def fake_predictor(weight: float):
    """Deterministic 2-class predictor that reacts to the magenta corner. No torch, no training."""

    def predict(x: np.ndarray) -> np.ndarray:
        corner = x[:, :, -12:, -12:]
        score = weight * (corner[:, 0] + corner[:, 2] - 2 * corner[:, 1]).mean(axis=(1, 2))
        p1 = 1.0 / (1.0 + np.exp(-8.0 * (score - 0.1)))
        return np.stack([1 - p1, p1], axis=1).astype(np.float64)

    return predict


def write_gate(reg, rows) -> None:
    from roadleak import paths

    reg.write_once(paths.GATE, (json.dumps(rows, indent=2, sort_keys=True) + "\n").encode())


class World:
    """A repo that has been taken through Steps 0-7 once, small enough for tests and attacks."""

    def __init__(self, repo, reg, pairs, records, entries, descriptor, rankings, models, spec, seeds, clearance):
        self.repo, self.reg, self.pairs, self.records = repo, reg, pairs, records
        self.entries, self.descriptor = entries, descriptor
        self.rankings, self.models, self.spec, self.seeds = rankings, models, spec, seeds
        self.clearance = clearance

    def git(self, *args: str) -> str:
        return git(self.repo, *args)

    def score_kwargs(self, what: str) -> dict:
        """The Step 5 call again, with exactly one input changed."""
        from dataclasses import replace

        from roadleak.scoring.key import AttributionMaps

        kw = {"run": self.reg, "model": self.models[0], "pairs": self.pairs, "rankings": self.rankings,
              "noise_seeds": self.seeds, "spec": self.spec}
        if what == "checkpoint":
            kw["model"] = build_model(self.models[0].id, self.models[0].role, b"\x99other")
        elif what == "maps":
            maps = self.rankings[0].maps.copy()
            maps[0, 0] += 1.0
            kw["rankings"] = [AttributionMaps(self.rankings[0].name, maps)]
        elif what == "pixels":
            recs = {i: (lab, arr.copy()) for i, (lab, arr) in self.records.items()}
            recs[0][1][0, 0, 0] += 1e-6
            kw["pairs"] = load_image_pairs(recs, self.reg.dataset_manifest(), self.descriptor)
        elif what == "sigma":
            kw["spec"] = replace(self.spec, sigma=0.02)
        elif what == "tie_seed":
            kw["spec"] = replace(self.spec, tie_seed=8)
        elif what == "ks":
            kw["spec"] = replace(self.spec, ks=(20, 30))
        else:
            raise ValueError(what)
        return kw


def build_model(mid, role, blob: bytes):
    from roadleak.scoring.key import Model

    return Model.from_checkpoint(mid, role, blob, lambda b: fake_predictor(1.0 + b[0] / 255.0))


def toy_rankings(n: int):
    from roadleak.scoring.key import AttributionMaps

    corner = np.zeros((32, 32))
    corner[-12:, -12:] = 1.0
    return [
        AttributionMaps("shortcut_first", np.repeat(corner.reshape(1, -1), n, axis=0)),
        AttributionMaps("random", np.random.default_rng(5).random((n, 32 * 32))),
    ]


def write_pairs(reg, rows) -> None:
    """Step 5 output. Uncertain pairs are kept with certain=false, so the file cannot hide them."""
    from roadleak import paths
    from roadleak.provenance.lock.schema import OrderCertainPairs

    reg.write_once(paths.PAIRS, OrderCertainPairs.from_rows(rows).to_bytes())


def build_lock_ready_repo(path: Path, *, n_pairs: int = 4, step7: bool = True,
                          ks: tuple[int, ...] = (20, 40), scoped_tags: bool = False,
                          per_model_maps: bool = False) -> World:
    """Steps 0-7 in one call. Returns a World holding the live objects."""
    from roadleak.imputation import CounterfactualImputation
    from roadleak.provenance.lock.verify import verify_delta_lock
    from roadleak.provenance.lock.write import write_lock
    from roadleak.provenance.run import Run
    from roadleak.scoring.cells import score_cells
    from roadleak.scoring.collect import write_manifest
    from roadleak.types import ModelRole, RoadSpec

    repo = new_repo(path)
    run = Run.new(repo, scoped_tags=scoped_tags)
    records, entries, descriptor = toy_records(n_pairs)
    tag_prereg_v1(repo, write_dataset_manifest(run, entries))
    pairs = load_image_pairs(records, run.dataset_manifest(), descriptor)
    tag_prereg_v2(repo)
    reg = run.preregistered()
    spec, seeds = RoadSpec(ks=ks, sigma=0.01, tie_seed=7), (2, 3)
    models = [build_model("main-0", ModelRole.MAIN, b"\x10a"), build_model("main-1", ModelRole.MAIN, b"\x40b"),
              build_model("neg-100", ModelRole.NEGATIVE_CONTROL, b"\x01c")]
    write_gate(reg, [{"id": "main-0", "role": "main", "gate": 0.9, "checkpoint_sha256": models[0].checkpoint_sha256},
                     {"id": "main-1", "role": "main", "gate": 0.85, "checkpoint_sha256": models[1].checkpoint_sha256},
                     {"id": "neg-100", "role": "negative_control", "gate": 0.02, "checkpoint_sha256": models[2].checkpoint_sha256}])
    rankings = toy_rankings(n_pairs)
    if per_model_maps:
        from roadleak.scoring.key import AttributionMaps

        rankings = {m.id: [AttributionMaps(r.name, np.roll(r.maps, i, axis=1)) for r in rankings]
                    for i, m in enumerate(models)}
    for m in models:
        model_rankings = rankings[m.id] if per_model_maps else rankings
        score_cells(reg, model=m, pairs=pairs, rankings=model_rankings, imputation=CounterfactualImputation(),
                    noise_seeds=seeds, spec=spec)
    write_manifest(reg, "counterfactual")
    write_pairs(reg, [{"a": "shortcut_first", "b": "random", "certain": True, "counterfactual_diff_ci95": [0.04, 0.12]},
                      {"a": "shortcut_first", "b": "saliency", "certain": False, "counterfactual_diff_ci95": [-0.02, 0.05]}])
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Step 5")
    write_lock(reg)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "Step 6: lock")
    git(repo, "tag", reg.tag_ref("delta-lock"))
    git(repo, "push", "-q", "origin", "main", "--tags")  # Step 6's pass condition: the tag is pushed
    clearance = verify_delta_lock(reg, require_push=False)
    if step7:
        import sys
        sys.path.insert(0, str(repo))
        sys.path.insert(0, str(repo / "src"))
        from run_step7 import run_step7

        run_step7(reg, models=models, pairs=pairs, rankings=rankings, noise_seeds=seeds, spec=spec,
                  scales=(0.5, 1.0), require_push=False, selfcheck_rows=5)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "Step 7 manifest")
        sys.path.remove(str(repo))
        sys.path.remove(str(repo / "src"))
    return World(repo, reg, pairs, records, entries, descriptor, rankings, models, spec, seeds, clearance)
