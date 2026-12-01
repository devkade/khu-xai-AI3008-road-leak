"""Drive the Step 0–9 command entry points in a throwaway repository.

The offline fixture supplies images, the reference adapter, model weights, predictors and attribution maps.
The entry points still write the real artifacts, compute the scores and analysis, and enforce the real Git lock.
"""

import io
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse
from drive_checks import definition_nli

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests"))

from entrypoint_world import (
    RUN,
    early_args,
    early_repo,
    synthetic_inputs,
    tag_early_run,
)
from lockworld import git

from roadleak import paths
from roadleak.attribution.methods import random_ranking
from roadleak.attribution.model_free import LADDER, shortcut_first_map
from roadleak.provenance.run import Preregistered, Run
from roadleak.scoring.key import AttributionMaps
from roadleak.steps import (
    step0_prepare,
    step1_run,
    step2_run,
    step3_run,
    step4_models,
    step5_run,
    step6_run,
    step7_run,
    step8_run,
    step8_shapes,
    step9_run,
)
from roadleak.types import sha_bytes


def invoke(entry, args, *, fails=False):
    try:
        status = entry.main(args)
    except SystemExit as error:
        status = error.code
    except RuntimeError:
        if not fails:
            raise
        status = 1
    if (status != 0) != fails:
        raise RuntimeError(f"{entry.__name__} returned {status}; expected {'failure' if fails else 'success'}")


def commit(repo, message, *files):
    git(repo, "add", "--", *files)
    git(repo, "commit", "-qm", message)


def fixture_train(job, cfg, _images, _labels, checkpoints, _device, **_records):
    folder = Path(checkpoints) / job.model_id
    folder.mkdir(parents=True, exist_ok=True)
    state = {"seed": torch.tensor(job.seed)}
    epoch = cfg.epochs - 1
    weights = folder / "weights.pt"
    if not weights.exists():
        torch.save(state, weights)
        torch.save({"model": state, "epoch": epoch, "job": job.as_dict(), "config": cfg.as_dict()},
                   folder / f"epoch-{epoch:03d}.pt")
    return sha_bytes(weights.read_bytes())


def fixture_predictor(weights, _cfg, _device):
    seed = int(torch.load(io.BytesIO(weights), weights_only=True)["seed"])
    uses_watermark = seed < 100 or seed in (200, 201)

    def predict(pixels):
        green = pixels[:, 1, -12:, -12:].mean(axis=(1, 2))
        cat = np.clip(0.46 + 2.0 * (0.38 - green), 0.12, 0.85) if uses_watermark else np.full(len(pixels), 0.2)
        result = np.full((len(pixels), 10), 0.01)
        result[:, 3], result[:, 4] = cat, 0.92 - cat
        return result

    return predict


def fixture_rankings(pairs, names):
    descriptor = pairs[0].descriptor
    model_free = shortcut_first_map(descriptor)
    corner = np.broadcast_to(model_free, (len(pairs), model_free.size))
    rankings = []
    for i, name in enumerate(names):
        if name in ("integrated_gradients", "saliency"):
            maps = corner
        else:
            maps = random_ranking(len(pairs), model_free.size, seed=i + 8)
        rankings.append(AttributionMaps(name, maps))
    return rankings


def fixture_pilot_maps(_weights, _cfg, _device, pairs, names, v1):
    return fixture_rankings(pairs, names), {"steps": int(v1["integrated_gradients"]["steps"]), "median_gap": 0.0}


def fixture_main_maps(_weights, _cfg, _device, pairs, names, _ig_steps, _v1):
    return fixture_rankings(pairs, names)


def interrupt_after_first(function):
    first = True

    def wrapped(*args, **kwargs):
        nonlocal first
        if not first:
            raise RuntimeError("synthetic interruption after the first score call")
        first = False
        return function(*args, **kwargs)

    return wrapped


def resume_scoring(entry, args, target, folder, report):
    with patch.object(entry, target, interrupt_after_first(getattr(entry, target))):
        invoke(entry, args, fails=True)
    saved = {p: p.read_bytes() for p in folder.rglob("*.parquet")}
    if not saved:
        raise RuntimeError(f"No score file was written before interrupting {entry.__name__}")
    invoke(entry, args)
    report.check(f"{entry.__name__} resumes and preserves existing score files",
                 all(path.read_bytes() == body for path, body in saved.items()), f"{len(saved)} reused")


def configured_repo(root):
    repo = early_repo(root, with_remote=True)
    config = repo / paths.PREREG_FILE
    entries = yaml.safe_load(config.read_bytes())
    settings = {"n_main_models": 2, "n_negative_control_models": 2,
                "min_main_pass": 2, "min_negative_control_pass": 2, "bootstrap_draws": 32,
                "train_seeds": {"main": [0, 1], "negative_control": [100, 101], "pilot": [200, 202]},
                # The world trains its own models, whatever the checked-out run branch registers (#69 cites run-002).
                "model_source": "train", "model_source_run": "",
                "watermark_shapes": ["wm_guided_backprop", "wm_grad_cam", "wm_integrated_gradients", "wm_saliency",
                                     "wm_lattice", "wm_rows", "wm_border_first", "wm_interior_first", "wm_random"],
                "ladder_rankings": list(LADDER),
                "negative_control_methods": True}
    for name, value in settings.items():
        entries[name]["value"] = value
    config.write_text(yaml.safe_dump(entries), encoding="utf-8")
    commit(repo, "Configure smoke experiment", paths.PREREG_FILE)
    return repo


def drive(root, report):
    repo = configured_repo(root)
    reg = Run(repo, RUN)
    base = ["--repo", str(repo), "--run", RUN]
    args = early_args(repo)
    model_args = [*base, "--data-root", str(root), "--checkpoints", str(root / "checkpoints"), "--device", "cpu"]
    with ExitStack() as context:
        reference = context.enter_context(synthetic_inputs(root, definition_nli))
        context.enter_context(patch.object(step4_models, "train", fixture_train))
        for entry in (step3_run, step4_models, step5_run, step7_run):
            context.enter_context(patch.object(entry, "predictor", fixture_predictor))
        context.enter_context(patch.object(step3_run, "pilot_maps", fixture_pilot_maps))
        context.enter_context(patch.object(step5_run, "generate_rankings", fixture_main_maps))
        torch.set_num_threads(1)

        invoke(step0_prepare, args)
        invoke(step1_run, [*args, "--reference", str(reference)])
        invoke(step2_run, args)
        invoke(step3_run, ["train", *model_args], fails=True)
        tag_early_run(repo)
        invoke(step0_prepare, args)
        report.check("Step 0–2 produced and registered the prepared inputs", reg.exists(paths.EXPOSURE))

        invoke(step3_run, ["train", *model_args])
        resume_scoring(step3_run, ["evaluate", *model_args], "_score_cell", reg.dir / "pilot/scores", report)
        invoke(step4_models, ["train", "--role", "main", *model_args], fails=True)
        pilot_draft = reg.read("pilot/prereg-v2.yaml")
        (repo / paths.PREREG_FILE).write_bytes(pilot_draft)
        commit(repo, "Register Step 3 pilot results", paths.PREREG_FILE, reg.rel("pilot"), reg.rel("provenance"))
        git(repo, "tag", reg.tag_ref(paths.PREREG_V2_TAG))
        report.check("Step 3 registered the derived pilot settings", bool(pilot_draft))

        for role in ("main", "negative_control"):
            invoke(step4_models, ["train", "--role", role, *model_args])
        invoke(step4_models, ["finish", *model_args])
        commit(repo, "Record Step 4 gates", reg.rel(paths.GATE), reg.rel("provenance"))
        invoke(step5_run, model_args, fails=True)
        commit(repo, "Record Step 4 checkpoints", reg.rel(paths.CHECKPOINTS))
        report.check("Step 4 gated its trained checkpoints", reg.exists(paths.GATE) and reg.exists(paths.CHECKPOINTS))

        invoke(step6_run, base, fails=True)
        resume_scoring(step5_run, model_args, "score_cells", reg.dir / paths.COUNTERFACTUAL_DIR, report)
        commit(repo, "Record Step 5 score manifest", reg.rel("maps"), reg.rel(paths.PAIRS), reg.rel(paths.COUNTERFACTUAL_MANIFEST),
               reg.rel("provenance"))
        invoke(step7_run, model_args, fails=True)
        invoke(step6_run, base)
        commit(repo, "Record Step 6 lock", reg.rel(paths.LOCK), reg.rel("provenance"))
        tag = reg.tag_ref(paths.DELTA_LOCK_TAG)
        git(repo, "tag", tag)
        invoke(step7_run, model_args, fails=True)
        git(repo, "push", "-q", "origin", f"refs/tags/{tag}")
        invoke(step6_run, [*base, "--verify"])
        report.check("Step 6 verified the pushed tag", reg.exists(paths.LOCK))

        invoke(step8_run, args, fails=True)
        invoke(step7_run, model_args)
        commit(repo, "Record Step 7 score manifest", reg.rel(paths.ACTUAL_MANIFEST), reg.rel("provenance"))
        report.check("Step 7 sealed scoring produced the actual manifest", reg.exists(paths.ACTUAL_MANIFEST))
        ladder_shards = {name: len(list((reg.dir / paths.ACTUAL_DIR).rglob(f"*-{name}-*.parquet"))) for name in LADDER}
        step5_facts = json.loads(reg.read("provenance/step5.json"))["facts"]["ladder"]
        control_method_shards = {
            kind: len(list((reg.dir / base_dir).rglob("negative_control-*/*-integrated_gradients-*.parquet")))
            for kind, base_dir in (("counterfactual", paths.COUNTERFACTUAL_DIR), ("actual", paths.ACTUAL_DIR))}
        report.check("with negative_control_methods, control models score the explanation methods with both fills",
                     all(count > 0 for count in control_method_shards.values()), f"{control_method_shards}")
        report.check("Steps 5 and 7 score every ladder step for every model, and the steps nest at every count",
                     step5_facts["not_nested"] == 0 and len(set(ladder_shards.values())) == 1
                     and min(ladder_shards.values()) > 0, f"{ladder_shards}")

        invoke(step9_run, base, fails=True)
        write = Preregistered.write_once

        def stop_before_summary(run, name, body):
            if name == step8_run.SUMMARY:
                raise RuntimeError("synthetic interruption after the Step 8 figure")
            return write(run, name, body)

        with patch.object(Preregistered, "write_once", stop_before_summary):
            invoke(step8_run, args, fails=True)
        figure = reg.read(step8_run.FIGURE)
        invoke(step8_run, args)
        report.check("Step 8 resumes with the same figure and generates the analysis",
                     reg.read(step8_run.FIGURE) == figure and reg.exists(step8_run.SUMMARY))
        shapes = json.loads(reg.read(step8_run.SUMMARY))[step8_shapes.SUMMARY_KEY]
        checks = shapes["checks"]
        report.check("Step 8 analyses the watermark shapes and their control checks hold",
                     checks["outside_erased"] == 0 and checks["equal_inside_counts"]
                     and checks["recomputed_matches_scored"] and shapes["ks"] == list(range(1, 15))
                     and reg.exists(step8_shapes.FIGURE) and reg.exists(step8_shapes.CELLS),
                     f"{shapes['interpretation']['label']}, H1 rejected {shapes['main']['H1']['rejected']}")
        invoke(step9_run, base, fails=True)
        commit(repo, "Record Step 8 summary", reg.rel(step8_run.SUMMARY), reg.rel("provenance"))
        invoke(step9_run, base)
        verdict = json.loads(reg.read(step9_run.VERDICT))
        report.check("Step 9 applies the verdict table to this run's analysis",
                     verdict["run"] == RUN and verdict["status"] == "judged" and verdict["row"] in range(6),
                     f"row {verdict['row']}")
        commit(repo, "Record Step 9 verdict", reg.rel(step9_run.VERDICT), reg.rel("provenance"))
        expected = {"step0", "step1", "step2", "step3-train", "step3-evaluate", "step4-train-main",
                    "step4-train-negative_control", "step4-finish", "step5", "step6", "step7", "step8", "step9"}
        written = {path.stem for path in (reg.dir / "provenance").glob("*.json")}
        report.check("Every successful entry point wrote one provenance file", written == expected,
                     f"missing={sorted(expected - written)} extra={sorted(written - expected)}")
        report.check("Run logs stay out of the clean-tree checks after the last commit",
                     git(repo, "status", "--porcelain") == "" and any((reg.dir / "logs").glob("*.jsonl")))


def main():
    out = Path(parse().out).resolve()
    report = Report("end-to-end", out)
    drive(out / "scratch" / "cli", report)
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
