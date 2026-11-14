"""Engineering pilot for retained checkpoints, metrics and image artifacts.

Run: uv run python scripts/pilot_observability.py --out data/pilot-audit-001
Uses existing CIFAR validation previews and synthetic training by default. With
--cifar, uses a stratified CIFAR train subset and separate validation images.
Never chooses experimental settings, creates real prereg tags, or scores actual
imputations. The separate verify-roadleak drives cover the sealed synthetic flow.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from roadleak.attribution.methods import (
    METHODS,
    attribution_maps,
    ig_completeness_gap,
    random_ranking,
)
from roadleak.attribution.model_free import coverage
from roadleak.data import Split
from roadleak.imputation import CounterfactualImputation, counterfactual_imputation
from roadleak.provenance.run import Run
from roadleak.scoring.cells import score_cells
from roadleak.scoring.collect import collect, write_manifest
from roadleak.scoring.key import AttributionMaps, Model
from roadleak.steps.step1_checks import load_reference, run_checks
from roadleak.steps.step2_exposure import leaked_part_ratio
from roadleak.steps.step4_models import training_evaluator
from roadleak.training import (
    TrainConfig,
    TrainJob,
    network,
    predictor,
    train,
    trained_weights,
)
from roadleak.types import (
    ModelRole,
    RoadSpec,
    ShortcutDescriptor,
    draw_stored_noise,
    erased_region,
    load_image_pairs,
    sha_array,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from lockworld import new_repo, tag_prereg_v1, write_dataset_manifest

# This is an acceptance checklist, not a claim that these outputs exist today.
REQUIRED = {
    0: ["config/code/environment/data hashes", "split IDs", "seeds", "artifact locations"],
    1: ["float64 identity error", "erased count", "zero-leak bit equality", "official reference comparison"],
    2: ["candidate size/ranking/k coverage and exposure", "leaked part size", "input/erased-region images"],
    3: ["three pilot checkpoints", "alpha rule", "validation accuracy/gate", "IG error", "summary range", "map hashes"],
    4: ["model/optimizer/scheduler/config checkpoint", "epoch loss/train+validation accuracy/lr/time",
        "gate per model", "restart equivalence", "training/input figures"],
    5: ["map arrays and previews", "coverage/exposure/reference order", "counterfactual shards and manifest",
        "expected rows/duplicates/missing/nonfinite checks", "pairs and confidence intervals"],
    6: ["lock blob/code/model/input hashes", "pushed tag", "clean tree", "role separation"],
    7: ["actual/half/placebo and negative control shards", "row counts", "Quantus self check",
        "restart equivalence", "post-lock image export inside sealed Step 7"],
    8: ["scale/leaked part/response/ROAD plot with intervals", "order margins", "control curves", "noise floor"],
    9: ["verdict from saved inputs", "design deviations", "artifact inventory", "explicit incomplete checks"],
}


PACKAGES = ["torch", "torchvision", "quantus", "captum", "numpy", "pyarrow"]


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cifar", action="store_true", help="download/use CIFAR and train on 20 images/class")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--road-reference", type=Path, help="checkout of tleemann/road_evaluation for Step 1")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT or out.is_relative_to(ROOT / "out"):
        parser.error("use a fresh verification directory outside the experiment out/")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    raw = yaml.safe_load((ROOT / "configs/prereg.yaml").read_text())
    cfg_values = {k: v["value"] for k, v in raw.items()}
    cfg = replace(TrainConfig.from_prereg(cfg_values), epochs=2, batch_size=16)
    descriptor = ShortcutDescriptor(size=cfg_values["watermark_size_candidates"][1], alpha=cfg_values["alpha_candidates"][0])
    job = TrainJob("pilot_audit_200", ModelRole.PILOT, cfg_values["train_seeds"]["pilot"][0], descriptor)
    events = out / "events.jsonl"

    @contextmanager
    def phase(name):
        started = time.monotonic()
        info = {"phase": name, "started_at": datetime.now(UTC).isoformat(), "status": "running"}
        with events.open("a") as f:
            f.write(json.dumps(info) + "\n")
        write_json(out / f"{name}.json", info)
        print(f"START {name}", flush=True)
        try:
            yield info
            # A recorded issue must never read as a pass.
            info["status"] = "needs_attention" if info.get("issues") else "smoke_pass"
        except BaseException as exc:
            info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            info.update(seconds=time.monotonic() - started, finished_at=datetime.now(UTC).isoformat())
            write_json(out / f"{name}.json", info)
            with events.open("a") as f:
                f.write(json.dumps(info, allow_nan=False) + "\n")
            print(f"{info['status'].upper()} {name} {info['seconds']:.1f}s", flush=True)

    with phase("step0_inputs") as info:
        if args.cifar:
            from roadleak.data import load_cifar10, stratified_split

            images, labels, _, _ = load_cifar10(str(ROOT / "data"))
            ti, vi = stratified_split(labels, seed=cfg_values["dataset"]["split_seed"])
            selected = np.concatenate([ti[labels[ti] == c][:20] for c in range(10)])
            train_images, train_labels = images[selected].astype(np.float32) / 255, labels[selected]
            val = vi[labels[vi] == cfg.target_class][:4]
            records = {int(i): (int(labels[i]), images[i].astype(np.float64) / 255) for i in val}
            val_all = np.concatenate([vi[labels[vi] == c][:4] for c in range(10)])
            val_split = Split("validation", images[val_all].astype(np.float64) / 255, labels[val_all])
            source = {"training": "CIFAR train subset", "train_source_indices": selected.tolist(),
                      "validation_source_indices": val.tolist()}
        else:
            rng = np.random.default_rng(job.seed)
            train_images = rng.random((32, 3, 32, 32)).astype(np.float32)
            train_labels = np.arange(32, dtype=np.int64) % 10
            preview = ROOT / "data/previews/watermark-12-alpha03"
            records = {}
            source = {"training": "synthetic; no convergence claim", "validation": "local CIFAR previews",
                      "preview_manifest": json.loads((preview / "manifest.json").read_text()), "preview_sha256": {}}
            for path in sorted(preview.glob("*.pt")):
                row = torch.load(path, map_location="cpu", weights_only=True)
                records[int(row["index"])] = (int(row["label"]), row["clean"].numpy())
                source["preview_sha256"][path.name] = digest(path)
            # Training-time evaluation needs non-target photos too; there is no local CIFAR, so 8 synthetic ones.
            extra = np.random.default_rng(job.seed + 1).random((8, 3, 32, 32))
            extra_labels = np.array([c for c in range(10) if c != cfg.target_class][:8])
            val_split = Split("validation", np.concatenate([np.stack([a for _, a in records.values()]), extra]),
                              np.concatenate([[lab for lab, _ in records.values()], extra_labels]))
        if not records:
            raise ValueError("no validation images")
        info.update(source=source, config=cfg.as_dict(), job=job.as_dict(), device=args.device,
                    platform=platform.platform(), python=sys.version,
                    packages={name: importlib.metadata.version(name) for name in PACKAGES},
                    cuda_available=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available(),
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                    source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*sorted((ROOT / "src").rglob("*.py")),
                                                                               ROOT / "configs/prereg.yaml", Path(__file__)]},
                    verification_only=True, deviations=["2 epochs", "16 batch", "small train subset", "4 validation images", "training-time evaluation adds 8 synthetic non-target images without --cifar",
                                                        "candidate size/alpha used, not selected", "snapshots every epoch, not every 5", "no scientific preregistration"])
        (out / "prereg-source.yaml").write_bytes((ROOT / "configs/prereg.yaml").read_bytes())
        (out / "uv.lock").write_bytes((ROOT / "uv.lock").read_bytes())
        write_json(out / "requirements.json", REQUIRED)
        repo = new_repo(out / "scratch-repo")
        run = Run.new(repo)
        tag_prereg_v1(repo, write_dataset_manifest(run, {i: sha_array(a) for i, (_, a) in records.items()}))
        reg = run.preregistered()
        pairs = load_image_pairs(records, reg.dataset_manifest(), descriptor)

    def save_figure(name, fig):
        path = out / name
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        with Image.open(path) as image:
            image.verify()
        # Decode again; verify() alone does not decode all image pixels.
        with Image.open(path) as image:
            image.load()
            if image.width == 0 or image.height == 0:
                raise ValueError(f"empty image: {path}")

    with phase("step1_2_images") as info:
        fig, axes = plt.subplots(len(pairs), 2, figsize=(5, 2 * len(pairs)), squeeze=False)
        for pair, ax in zip(pairs, axes, strict=True):
            for a, image, title in zip(ax, [pair.clean, pair.shortcut], [f"clean {pair.id}", "shortcut"], strict=True):
                a.imshow(image.transpose(1, 2, 0)); a.set_title(title); a.axis("off")
        save_figure("inputs.png", fig)
        # The production Step 1 checks: identity, bitwise zero leak, and the reference comparison when given.
        reference = load_reference(str(args.road_reference)) if args.road_reference else None
        report = run_checks(run, pairs, [np.arange(102)] * len(pairs), reference=reference)
        info.update(step1=report, reference_commit=reference.commit if reference else None)
        if reference is None:
            info.setdefault("issues", []).append("official reference comparison skipped; pass --road-reference")

    with phase("step3_4_training") as info:
        # Three trees, as Step 4 writes them: checkpoints, logs, snapshots.
        storage, log_root, snap_root = out / "checkpoints", out / "logs", out / "snapshots"
        # The audit trains 2 epochs, so keep every epoch to exercise snapshots (prereg value: checkpoint_keep_every).
        keep_every = 1
        # The production training-time evaluator of Step 4: validation accuracy by class and the gate.
        evaluate = training_evaluator(val_split, cfg.target_class, pairs)
        kw = {"keep_every": keep_every, "log_dir": log_root, "snapshot_dir": snap_root, "evaluate": evaluate}
        train(job, cfg, train_images, train_labels, storage, args.device, stop_after=1, **kw)
        epoch0 = storage / job.model_id / "epoch-000.pt"
        first = torch.load(epoch0, map_location="cpu", weights_only=False)
        if set(first) != {"epoch", "model", "optimizer", "scheduler", "job", "config"}:
            raise ValueError("incomplete resume state")
        # Retain evidence of the intermediate state; train() itself only keeps the latest epoch.
        (out / "epoch-000-evidence.pt").write_bytes(epoch0.read_bytes())
        sha = train(job, cfg, train_images, train_labels, storage, args.device, **kw)
        weights = storage / job.model_id / "weights.pt"
        trees = {name: sorted(p.name for p in (root / job.model_id).iterdir())
                 for name, root in [("checkpoints", storage), ("logs", log_root), ("snapshots", snap_root)]}
        if trees != {"checkpoints": ["epoch-001.pt", "weights.pt"], "logs": ["eval.jsonl", "log.jsonl"],
                     "snapshots": ["epoch-000.pt"]}:
            raise ValueError(f"unexpected files {trees}; the last epoch must be weights.pt only")
        snapshot_dir = snap_root / job.model_id
        kept = torch.load(snapshot_dir / "epoch-000.pt", map_location="cpu", weights_only=True)
        if kept.keys() != first["model"].keys() or any(not torch.equal(kept[k], first["model"][k]) for k in kept):
            raise ValueError("snapshot differs from the epoch-0 model")
        before = weights.stat().st_mtime_ns
        if train(job, cfg, train_images, train_labels, storage, args.device, **kw) != sha or weights.stat().st_mtime_ns != before:
            raise ValueError("finished training was rewritten")
        # Restart equivalence: the interrupted-and-resumed run must equal one run without interruption or evaluation.
        straight = out / "checkpoints-uninterrupted"
        train(job, cfg, train_images, train_labels, straight, args.device)
        resumed_state = torch.load(weights, map_location="cpu", weights_only=True)
        straight_state = torch.load(straight / job.model_id / "weights.pt", map_location="cpu", weights_only=True)
        restart_equal = resumed_state.keys() == straight_state.keys() and all(
            torch.equal(resumed_state[k], straight_state[k]) for k in resumed_state)
        if not restart_equal:
            raise ValueError("resumed training differs from uninterrupted training")
        blob = trained_weights(job, cfg, storage)
        predict = predictor(blob, cfg, args.device)
        probabilities = predict(np.stack([p.shortcut for p in pairs]).astype(np.float32))
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
            raise ValueError("invalid probabilities")
        logs = pd.read_json(log_root / job.model_id / "log.jsonl", lines=True, precise_float=True)
        if logs.epoch.tolist() != [0, 1] or not np.isfinite(logs.to_numpy()).all() or not {"lr", "eta_seconds"} <= set(logs):
            raise ValueError("missing, duplicate, or nonfinite epoch logs")
        evals = pd.read_json(log_root / job.model_id / "eval.jsonl", lines=True, precise_float=True)
        eval_fields = {"val_accuracy", "val_accuracy_target", "val_accuracy_non_target", "gate"}
        if evals.epoch.tolist() != [0, 1] or not eval_fields <= set(evals) or not np.isfinite(evals.to_numpy()).all():
            raise ValueError("missing, duplicate, or nonfinite evaluation logs")
        # The last evaluation is of the final model: it must match a fresh measurement from weights.pt.
        final = evaluate(predict)
        if any(final[k] != evals.iloc[-1][k] for k in eval_fields):
            raise ValueError(f"last eval.jsonl row {evals.iloc[-1].to_dict()} differs from weights.pt {final}")
        logs.to_csv(out / "training.csv", index=False)
        evals.to_csv(out / "evaluation.csv", index=False)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
        a1.plot(logs.epoch, logs.loss, marker="o"); a1.set(xlabel="epoch", ylabel="train loss")
        for k in sorted(eval_fields):
            a2.plot(evals.epoch, evals[k], marker="o", label=k)
        a2.set(xlabel="epoch", ylim=(-0.05, 1.05)); a2.legend(fontsize=7)
        save_figure("training.png", fig)
        info.update(checkpoint_sha256=sha, restart_equivalent=restart_equal, trees=trees,
                    checkpoint_bytes={"resume_epoch": (storage / job.model_id / "epoch-001.pt").stat().st_size,
                                      "weights": weights.stat().st_size,
                                      "snapshot": (snapshot_dir / "epoch-000.pt").stat().st_size},
                    snapshot_keep_every=keep_every, prereg_keep_every=cfg_values["checkpoint_keep_every"],
                    epoch_log_fields=logs.columns.tolist(), eval_log_fields=evals.columns.tolist(),
                    final_evaluation=final, n_validation=len(val_split.labels), n_gate_pairs=len(pairs),
                    scientific_gate_accepted=False)

    with phase("step3_5_maps") as info:
        net = network(blob, args.device)
        x = torch.tensor(np.stack([p.shortcut for p in pairs]).astype(np.float32), device=args.device)
        mean = torch.tensor(cfg.norm_mean, device=args.device)[None, :, None, None]
        std = torch.tensor(cfg.norm_std, device=args.device)[None, :, None, None]
        x = (x - mean) / std
        targets = torch.tensor([p.label for p in pairs], device=args.device)
        rankings = []
        ig = cfg_values["integrated_gradients"]
        # docs/experiment.md 5절: 64 steps unless the completeness median exceeds the limit, then 128.
        ig_attempts = []
        for steps in (ig["steps"], ig["fallback_steps"]):
            gaps = ig_completeness_gap(net, x, targets, steps=steps, internal_batch_size=4)
            ig_attempts.append({"steps": steps, "relative_errors": [float(g) if np.isfinite(g) else None for g in gaps]})
            ig_pass = bool(np.isfinite(gaps).any() and np.nanmedian(gaps) <= ig["completeness_median_max"])
            if ig_pass:
                break
        ig_steps = ig_attempts[-1]["steps"]
        if not ig_pass:
            info.setdefault("issues", []).append(
                "IG completeness exceeds the configured limit after fallback; no scientific acceptance")
        fig, axes = plt.subplots(len(pairs), len(METHODS), figsize=(12, 3 * len(pairs)), squeeze=False)
        for j, method in enumerate(METHODS):
            kw = {"layer": net.layer4, "ig_steps": ig_steps, "internal_batch_size": 4}
            a = attribution_maps(net, x, targets, method, **kw)
            again = attribution_maps(net, x, targets, method, **kw)
            if a.shape != (len(pairs), 1024) or not np.isfinite(a).all() or not np.array_equal(a, again):
                raise ValueError(f"bad or non-reproducible attribution map: {method}")
            np.save(out / f"{method}.npy", a)
            rankings.append(AttributionMaps(method, a))
            for i in range(len(pairs)):
                axes[i, j].imshow(a[i].reshape(32, 32), cmap="magma"); axes[i, j].set_title(method); axes[i, j].axis("off")
        rankings.append(AttributionMaps("random", random_ranking(len(pairs), 1024, cfg_values["tie_seed"])))
        np.save(out / "random.npy", rankings[-1].maps)
        save_figure("attribution.png", fig)
        info.update(map_hashes={r.name: r.sha256 for r in rankings},
                    ig_attempts=ig_attempts, ig_steps=ig_steps, ig_pass=ig_pass)

    with phase("step5_counterfactual") as info:
        ks = tuple(k for k in (5, 10, 20) if k in cfg_values["ks"])
        spec = RoadSpec(ks=ks, sigma=cfg_values["sigma"], tie_seed=cfg_values["tie_seed"])
        model = Model.from_checkpoint(job.model_id, job.role, blob, lambda b: predictor(b, cfg, args.device))
        seeds = [cfg_values["noise_seed_selection"], *cfg_values["noise_seeds_measure"]]
        kw = {"model": model, "pairs": pairs, "rankings": rankings, "imputation": CounterfactualImputation(), "noise_seeds": seeds, "spec": spec}
        cells = score_cells(reg, **kw)
        if score_cells(reg, **kw) != 0:
            raise ValueError("score resume recomputed finished cells")
        write_manifest(reg, "counterfactual")
        frame = collect(reg, models=[model], pairs=pairs, rankings=rankings, imputations=[CounterfactualImputation()], noise_seeds=seeds, spec=spec)
        expected = len(pairs) * len(ks) * len(seeds) * len(rankings)
        if len(frame) != expected or frame.isna().any().any() or frame.duplicated(["model_id", "noise_seed", "ranking", "k", "pair_id"]).any():
            raise ValueError("bad score row coverage")
        frame.to_csv(out / "counterfactual.csv", index=False)
        geometry = []
        fig, axes = plt.subplots(len(rankings), 2, figsize=(6, 3 * len(rankings)), squeeze=False)
        for ranking, ax in zip(rankings, axes, strict=True):
            pair, k = pairs[0], ks[1]
            region = erased_region(ranking.maps[0], k, spec.tie_seed, pair.id)
            noise = draw_stored_noise(seeds[0], pair.id, k, 3, len(region.idx))
            fill = counterfactual_imputation(pair, region, noise, spec.sigma)
            np.save(out / f"counterfactual-{ranking.name}.npy", fill)
            mask = np.zeros(1024); mask[region.idx] = 1
            ax[0].imshow(mask.reshape(32, 32), cmap="gray"); ax[0].set_title(ranking.name)
            ax[1].imshow(np.clip(fill.transpose(1, 2, 0), 0, 1)); ax[1].set_title("counterfactual; display clipped")
            for a in ax: a.axis("off")
            for p, attr in zip(pairs, ranking.maps, strict=True):
                for kk in ks:
                    rr = erased_region(attr, kk, spec.tie_seed, p.id)
                    geometry.append({"pair_id": p.id, "ranking": ranking.name, "k": kk, "erased": len(rr.idx),
                                         "coverage": coverage(rr, descriptor),
                                         "leaked_part_ratio": leaked_part_ratio(p, attr, kk, spec.tie_seed, spec.sigma)})
        pd.DataFrame(geometry).to_csv(out / "geometry.csv", index=False)
        save_figure("counterfactual.png", fig)
        info.update(cells=cells, rows=len(frame), expected_rows=expected, rerun_computed_cells=0)

    with phase("step8_9_audit") as info:
        fig, ax = plt.subplots()
        for name, rows in frame.groupby("ranking"):
            curve = rows.groupby("k").p_correct.mean()
            ax.plot(curve.index, curve.values, marker="o", label=name)
        ax.set(xlabel="erased %", ylabel="correct-class probability", title="Engineering smoke only")
        ax.legend(); save_figure("probabilities.png", fig)
        info.update(scientific_verdict=None, experiment_ready=False,
                    issues=["Production observability is incomplete; smoke artifacts are written by this audit script"],
                    missing=["Step 0-9 CLI flow", "full pilot alpha/summary-range selection", "all-model gate",
                             "production image export", "per-stage production event logs",
                             "real-data Step 6-7 lock and actual images", "Step 8 core figure and complete intervals",
                             "Step 9 saved scientific report"])
    statuses = {}
    for line in events.read_text().splitlines():
        row = json.loads(line)
        statuses[row["phase"]] = row["status"]  # the last event of a phase is its final status
    write_json(out / "summary.json", {
        "purpose": "engineering verification only",
        "experiment_ready": False,
        "training_source": source["training"],
        "ig_pass": ig_pass,
        "restart_equivalent": restart_equal,
        "snapshots_verified": True,
        "training_evaluation_verified": True,
        "phases": statuses,
        "actual_image_export_verified": False,
        "production_logging_complete": False,
        "note": "Audit artifacts do not establish that the production Step CLIs save these artifacts.",
    })
    inventory = {str(p.relative_to(out)): {"sha256": digest(p), "bytes": p.stat().st_size}
                 for p in sorted(out.rglob("*")) if p.is_file() and ".git" not in p.parts}
    write_json(out / "artifacts.json", inventory)
    print(f"EVIDENCE {out}", flush=True)


if __name__ == "__main__":
    main()
