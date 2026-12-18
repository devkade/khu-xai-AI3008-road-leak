"""Command for the feedback runs (docs/feedback-runs.md): fill methods x erasure units, and ROAR retraining.

Every command verifies the source run's delta-lock first and only then loads the root `run_feedback.py`, the file
that may build fills of the shortcut image. Results go to `--out` (node storage), never to the source run's `out/`.

  fills      experiment A on the source run's locked main models
  roar-maps  attribution maps of the source model on every train and test image (no fill)
  roar       every ROAR retraining of the registered grid for one source run, skipping finished ones
  examples   pictures of every fill on the first few test photos at one k (reports/feedback/figures)
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from roadleak import data, paths
from roadleak.attribution.methods import attribution_maps
from roadleak.attribution.units import unit_labels
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.scoring.key import Model
from roadleak.steps import step4_models
from roadleak.steps.step5_run import ig_steps_from_pilot, load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.training import (
    TrainConfig,
    TrainJob,
    _Deterministic,
    _normalize,
    network,
    predictor,
    train,
    trained_weights,
)
from roadleak.types import ModelRole, apply_shortcut, load_image_pairs, sha_bytes

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "feedback.yaml"
ATTR_BATCH = 256


class FeedbackError(RuntimeError):
    pass


def config(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def runner(code_root: Path):
    """Load the root run_feedback.py under its own name, the only name step7/ lets through besides run_step7."""
    spec = spec_from_file_location("run_feedback", code_root / "run_feedback.py")
    if spec is None or spec.loader is None:
        raise FeedbackError(f"cannot load {code_root / 'run_feedback.py'}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locked_main_models(run, clearance, cfg, checkpoints, device) -> list[Model]:
    jobs = {job.model_id: job for job in step4_models.plan(run, ModelRole.MAIN)}
    models = []
    for locked in clearance.lock.gate_passed_models:
        if locked.role != ModelRole.MAIN.value:
            continue
        blob = trained_weights(jobs[locked.id], cfg, checkpoints)
        if sha_bytes(blob) != locked.checkpoint_sha256:
            raise FeedbackError(f"{locked.id}: checkpoint bytes differ from the delta-lock")
        models.append(Model.from_checkpoint(locked.id, ModelRole.MAIN, blob, lambda w: predictor(w, cfg, device)))
    return models


def _source(args):
    run = registered_run(args.repo, args.run)
    t = time.perf_counter()
    clearance = verify_delta_lock(run, require_push=True)
    print(f"delta-lock verified for {run.name} at {clearance.lock_commit[:12]} ({time.perf_counter() - t:.0f}s)", flush=True)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    cfg = TrainConfig.from_prereg(v1)
    device = step4_models._resolve_device(args.device)
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    run_args = step4_models.RunArgs(str(run.repo), run.name, str(args.checkpoints), str(args.data_dir), device)
    splits = step4_models._load_splits(run_args, run, v1)
    return run, clearance, v1, v2, cfg, device, descriptor, splits


def cmd_fills(args) -> int:
    conf = config()["fills"]
    run, clearance, v1, v2, cfg, device, descriptor, splits = _source(args)
    pairs = load_image_pairs(splits["test"].records(), run.dataset_manifest(), descriptor)
    ks = sorted({int(k) for k in v2["summary_range_ks"]} | set(conf["paper_grid_ks"]))
    if not set(ks) <= {int(k) for k in v1["ks"]}:
        raise FeedbackError(f"ks {ks} are not all in the prereg grid; the self check needs Step 5/7 rows")
    models = locked_main_models(run, clearance, cfg, args.checkpoints, device)
    if args.models:
        models = [m for m in models if m.id in args.models]
    methods = set(v1["methods"])
    rankings = {m.id: [r for r in load_rankings(run, m.id) if r.name in methods] for m in models}
    seed = int(conf["noise_seed"])

    def reference(model_id: str, ranking: str):
        cf = pd.read_parquet(run.dir / paths.shard("counterfactual", model_id, seed, ranking, "counterfactual"))
        ac = pd.read_parquet(run.dir / paths.shard("actual", model_id, seed, ranking, "actual-s1"))
        return cf[cf["k"].isin(ks)], ac[ac["k"].isin(ks)]

    print(f"fills: {len(models)} models, {len(pairs)} photos, ks {ks}", flush=True)
    rf = runner(Path(args.code))
    with _Deterministic():
        n = rf.score_fills(clearance, models=models, rankings=rankings, pairs=pairs, units=args.units or conf["units"],
                           fills=conf["fills"], ks=ks, sigma=float(v1["sigma"]), tie_seed=int(v1["tie_seed"]),
                           noise_seed=seed, dataset_mean=np.asarray(cfg.norm_mean), batch=cfg.batch_size,
                           out_dir=Path(args.out) / run.name, reference_shards=reference)
    print(f"fills done: {n} new files for {run.name} (ks {ks})")
    return 0


def cmd_examples(args) -> int:
    conf = config()["fills"]
    run, clearance, v1, _v2, cfg, device, descriptor, splits = _source(args)
    pairs = load_image_pairs(splits["test"].records(), run.dataset_manifest(), descriptor)[: args.photos]
    model = next(m for m in locked_main_models(run, clearance, cfg, args.checkpoints, device) if m.id == args.model)
    maps = next(r for r in load_rankings(run, model.id) if r.name == args.ranking).maps[: args.photos]
    rf = runner(Path(args.code))
    out = Path(args.out) / run.name / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for unit in args.units or ["pixel"]:
        labels = [unit_labels(unit, p.shortcut) for p in pairs]
        with _Deterministic():
            got = rf.example_fills(clearance, model=model, pairs=pairs, attr=maps, labels=labels, fills=conf["fills"],
                                   k=args.k, sigma=float(v1["sigma"]), tie_seed=int(v1["tie_seed"]),
                                   noise_seed=int(conf["noise_seed"]), dataset_mean=np.asarray(cfg.norm_mean),
                                   batch=cfg.batch_size)
        path = out / f"{model.id}-{args.ranking}-{unit}-k{args.k}.npz"
        np.savez_compressed(path, unit=unit, ranking=args.ranking, **got)
        print(f"examples {path}: {len(pairs)} photos, {len(got['variants'])} fills", flush=True)
    return 0


def _full_test(args, v1):
    _, _, test_images, test_labels = data.load_cifar10(str(args.data_dir))
    return data.to_float64(test_images), np.asarray(test_labels, dtype=np.int64)


def _shortcut_rows(clean: np.ndarray, labels: np.ndarray, target: int, descriptor) -> np.ndarray:
    out = clean.copy()
    for i in np.flatnonzero(labels == target):
        out[i] = apply_shortcut(clean[i], descriptor)
    return out


def cmd_roar_maps(args) -> int:
    conf = config()["roar"]
    run, clearance, v1, _v2, cfg, device, descriptor, splits = _source(args)
    out = Path(args.out) / run.name / "roar" / "maps.npz"
    if out.exists():
        print(f"{out} exists")
        return 0
    target = int(v1["target_class"])
    source = next(m for m in locked_main_models(run, clearance, cfg, args.checkpoints, device)
                  if m.id == conf["source_model"])
    jobs = {job.model_id: job for job in step4_models.plan(run, ModelRole.MAIN)}
    model = network(trained_weights(jobs[source.id], cfg, args.checkpoints), device)
    layer = model.get_submodule(str(v1["grad_cam_layer"]))
    steps = ig_steps_from_pilot(run, v1)
    signed = v1["channel_sum"]["main"] == "signed"
    test_clean, test_labels = _full_test(args, v1)
    sets = {"train": (splits["train"].images, splits["train"].labels), "test": (test_clean, test_labels)}
    arrays: dict[str, np.ndarray] = {}
    for split, (clean, labels) in sets.items():
        shortcut = _shortcut_rows(clean, labels, target, descriptor)
        for method in (r for r in conf["rankings"] if r != "random"):
            chunks = []
            for start in range(0, len(shortcut), ATTR_BATCH):
                x = _normalize(torch.as_tensor(shortcut[start:start + ATTR_BATCH], dtype=torch.float32,
                                               device=device), cfg)
                t = torch.as_tensor(labels[start:start + ATTR_BATCH], device=device)
                chunks.append(attribution_maps(model, x, t, method, layer=layer if method == "grad_cam" else None,
                                               ig_steps=steps, signed=signed, internal_batch_size=ATTR_BATCH))
            arrays[f"{split}_{method}"] = np.concatenate(chunks).astype(np.float32)
            print(f"roar maps {split} {method}: {arrays[f'{split}_{method}'].shape}", flush=True)
    meta = {"source_model": source.id, "checkpoint_sha256": source.checkpoint_sha256, "ig_steps": steps,
            "signed": signed, "target_class": target}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("maps.tmp.npz")
    np.savez(tmp, metadata=np.array(json.dumps(meta)), **arrays)
    tmp.replace(out)
    return 0


def roar_grid(conf: dict, run_name: str) -> list[tuple[int, str, str, int]]:
    """(seed, fill, ranking, k) in the registered order: seed first, so one seed finishes before the next."""
    return [(s, f, r, k) for s in conf["seeds"][run_name] for f in conf["fills"] for r in conf["rankings"]
            for k in conf["ks"]]


def cmd_roar(args) -> int:
    conf = config()["roar"]
    run, clearance, v1, _v2, cfg, device, descriptor, splits = _source(args)
    base = Path(args.out) / run.name / "roar"
    with np.load(base / "maps.npz", allow_pickle=False) as archive:
        maps = {name: archive[name] for name in archive.files if name != "metadata"}
    target = int(v1["target_class"])
    test_clean, test_labels = _full_test(args, v1)
    train_clean, train_labels = splits["train"].images, splits["train"].labels

    def ranking_maps(split: str, n: int, name: str) -> np.ndarray:
        if name == "random":
            code = 0 if split == "train" else 1
            return np.random.default_rng([int(conf["random_ranking_seed"]), code]).random((n, 1024))
        return maps[f"{split}_{name}"]

    train_set = {"clean": train_clean, "shortcut": _shortcut_rows(train_clean, train_labels, target, descriptor),
                 "labels": train_labels, "ids": np.arange(len(train_labels))}
    test_set = {"clean": test_clean, "shortcut": _shortcut_rows(test_clean, test_labels, target, descriptor),
                "labels": test_labels, "ids": np.arange(len(test_labels))}
    rf = runner(Path(args.code))
    grid = roar_grid(conf, run.name)
    if args.seed is not None:
        grid = [g for g in grid if g[0] == args.seed]
    for seed, fill, ranking, k in grid:
        model_id = f"roar-{fill}-{ranking}-k{k}-s{seed}"
        result_path = base / "results" / f"{model_id}.json"
        if result_path.exists():
            continue
        print(f"roar {model_id}", flush=True)
        job = TrainJob(model_id, ModelRole.MAIN, int(seed), None)
        with _Deterministic():
            result = rf.roar_train(
                clearance, job=job, cfg=cfg,
                train={**train_set, "maps": ranking_maps("train", len(train_labels), ranking)},
                test={**test_set, "maps": ranking_maps("test", len(test_labels), ranking)},
                k=int(k), fill=fill, sigma=float(v1["sigma"]), dataset_mean=np.asarray(cfg.norm_mean),
                tie_seed=int(v1["tie_seed"]), noise_seed=int(conf["noise_seed"]), target=target,
                checkpoint_dir=base / "checkpoints", log_dir=base / "logs", device=device,
                train_fn=train, predictor_fn=predictor,
            )
        result.update({"run": run.name, "model_id": model_id, "seed": seed, "fill": fill, "ranking": ranking, "k": k})
        result_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(result_path)
        print(f"roar {model_id}: accuracy {result['accuracy']:.4f}, cat {result['target_accuracy']:.4f}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roadleak.steps.feedback_run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("fills", cmd_fills), ("roar-maps", cmd_roar_maps), ("roar", cmd_roar),
                     ("examples", cmd_examples)):
        s = sub.add_parser(name)
        s.add_argument("--repo", type=Path, required=True, help="the source run's checkout (its out/ and tags)")
        s.add_argument("--code", type=Path, default=CONFIG.parents[1], help="checkout holding run_feedback.py")
        s.add_argument("--run", required=True)
        s.add_argument("--checkpoints", type=Path, required=True)
        s.add_argument("--data-dir", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
        if name == "fills":
            s.add_argument("--units", nargs="*", default=None)
            s.add_argument("--models", nargs="*", default=None)
        if name == "roar":
            s.add_argument("--seed", type=int, default=None)
        if name == "examples":
            s.add_argument("--model", default="main-000")
            s.add_argument("--ranking", default="guided_backprop")
            s.add_argument("--k", type=int, default=20)
            s.add_argument("--photos", type=int, default=4)
            s.add_argument("--units", nargs="*", default=None)
        s.set_defaults(func=fn)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # where a long job is: every N seconds (ROADLEAK_TRACEBACK_EVERY) and on SIGUSR1, all threads' stacks to stderr
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    every = int(os.environ.get("ROADLEAK_TRACEBACK_EVERY", "0"))
    if every > 0:
        faulthandler.dump_traceback_later(every, repeat=True, file=sys.stderr)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
