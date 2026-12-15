"""Step 5's provenance facts: the registered plan, the maps it reused, and the N it reports but never enforces.

Each case runs the real `step5_run.main` on the synthetic Step 0-4 world the end-to-end drive builds. The facts are
therefore checked against the files the step itself wrote (maps/*.npz, scores/counterfactual/manifest.json,
maps/report.json) rather than against a fact builder in isolation.
"""

from __future__ import annotations

import json
import shutil
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/verify-roadleak/scripts"
sys.path.insert(0, str(SCRIPTS))

from drive_checks import definition_nli
from drive_end_to_end import (
    configured_repo,
    fixture_main_maps,
    fixture_pilot_maps,
    fixture_predictor,
    fixture_train,
    invoke,
)
from entrypoint_world import RUN, early_args, synthetic_inputs, tag_early_run
from lockworld import git

from roadleak import paths
from roadleak.attribution.model_free import LADDER
from roadleak.provenance.run import Run
from roadleak.steps import (
    step0_prepare,
    step1_run,
    step2_run,
    step3_run,
    step4_models,
    step5_run,
)

CHECKED = "checked"
SKIPPED_EXISTING_NPZ = "skipped_existing_npz"
LARGE_REGISTERED_MINIMUM = 10**6


def commit(repo, message, *files):
    git(repo, "add", "--", *files)
    git(repo, "commit", "-qm", message)


def model_args(root: Path, repo: Path) -> list[str]:
    return ["--repo", str(repo), "--run", RUN, "--data-root", str(root),
            "--checkpoints", str(root / "checkpoints"), "--device", "cpu"]


def build_step_four(root: Path, reference, *, registered_minimum: int | None = None) -> Path:
    """Steps 0-4 of the synthetic run, committed up to Step 5's inputs. Returns the repository."""
    repo = configured_repo(root)
    reg = Run(repo, RUN)
    args = early_args(repo)
    invoke(step0_prepare, args)
    invoke(step1_run, [*args, "--reference", str(reference)])
    invoke(step2_run, args)
    invoke(step3_run, ["train", *model_args(root, repo)], fails=True)
    tag_early_run(repo)
    invoke(step0_prepare, args)
    invoke(step3_run, ["train", *model_args(root, repo)])
    invoke(step3_run, ["evaluate", *model_args(root, repo)])
    draft = yaml.safe_load(reg.read("pilot/prereg-v2.yaml"))
    if registered_minimum is not None:
        draft["order_certain_min_n"]["value"] = registered_minimum
    (repo / paths.PREREG_FILE).write_bytes(yaml.safe_dump(draft).encode())
    commit(repo, "Register the Step 3 pilot results", paths.PREREG_FILE, reg.rel("pilot"), reg.rel("provenance"))
    git(repo, "tag", reg.tag_ref(paths.PREREG_V2_TAG))
    for role in ("main", "negative_control"):
        invoke(step4_models, ["train", "--role", role, *model_args(root, repo)])
    invoke(step4_models, ["finish", *model_args(root, repo)])
    commit(repo, "Record the Step 4 gates", reg.rel(paths.GATE), reg.rel("provenance"))
    commit(repo, "Record the Step 4 checkpoints", reg.rel(paths.CHECKPOINTS))
    return repo


@contextmanager
def step_five_world(root: Path, *, registered_minimum: int | None = None):
    """The synthetic inputs and stubs stay active, so Step 5 runs against the same world Step 4 trained in."""
    with ExitStack() as stack:
        reference = stack.enter_context(synthetic_inputs(root, definition_nli))
        stack.enter_context(patch.object(step4_models, "train", fixture_train))
        for entry in (step3_run, step4_models, step5_run):
            stack.enter_context(patch.object(entry, "predictor", fixture_predictor))
        stack.enter_context(patch.object(step3_run, "pilot_maps", fixture_pilot_maps))
        stack.enter_context(patch.object(step5_run, "generate_rankings", fixture_main_maps))
        torch.set_num_threads(1)
        yield build_step_four(root, reference, registered_minimum=registered_minimum)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One Step 0-4 world, plus a pristine copy each test can score in without touching the other's outputs."""
    root = tmp_path_factory.mktemp("step5-world")
    with step_five_world(root) as repo:
        pristine = tmp_path_factory.mktemp("step5-pristine") / "repo"
        shutil.copytree(repo, pristine, symlinks=True)
        yield root, pristine


@pytest.fixture(scope="module")
def shortfall_world(tmp_path_factory):
    """A world that registered a minimum N larger than any number of photos it has."""
    root = tmp_path_factory.mktemp("step5-shortfall-world")
    with step_five_world(root, registered_minimum=LARGE_REGISTERED_MINIMUM) as repo:
        pristine = tmp_path_factory.mktemp("step5-shortfall-pristine") / "repo"
        shutil.copytree(repo, pristine, symlinks=True)
        yield root, pristine


def fresh(root: Path, pristine: Path, tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(pristine, repo, symlinks=True)
    return repo


def facts_of(repo: Path) -> dict:
    return json.loads((repo / "out" / RUN / "provenance/step5.json").read_text())["facts"]


def read_archive(repo: Path, model_id: str) -> dict:
    with np.load(repo / "out" / RUN / "maps" / f"{model_id}.npz", allow_pickle=False) as archive:
        return json.loads(archive["metadata"].item())


def test_facts_count_the_registered_plan_against_the_scored_manifest(world, tmp_path):
    root, pristine = world
    repo = fresh(root, pristine, tmp_path)
    invoke(step5_run, model_args(root, repo))

    facts = facts_of(repo)
    manifest = json.loads((repo / "out" / RUN / paths.COUNTERFACTUAL_MANIFEST).read_text())
    # configured_repo registers 2 main and 2 negative-control models with 4 methods, 9 watermark shapes, 5 ladder steps,
    # 2 measurement seeds and the selection seed. A main model scores 2x(6+9+5) + 1x5 = 45 cells, a control model
    # 2x(2+9+5) = 32; the shapes and the ladder never spend the selection seed. One cell is one shard.
    assert facts["cells"]["expected"] == 2 * 45 + 2 * 32 == len(manifest["shards"]) == facts["cells"]["scored"]
    assert facts["cells"]["photos"] == 3
    assert facts["cells"]["by_model"] == {
        row["id"]: {"expected": 45 if row["role"] == "main" else 32, "scored": 45 if row["role"] == "main" else 32}
        for row in json.loads(git(repo, "show", f"HEAD:{Run(repo, RUN).rel(paths.GATE)}"))
    }
    shapes = facts["watermark_shapes"]
    assert len(shapes["rankings"]) == 9 and shapes["ks"] == list(range(1, 15))
    assert shapes["checks"]["outside_erased"] == 0 and shapes["checks"]["equal_inside_counts"]
    assert facts["ladder"]["rankings"] == list(LADDER) and facts["ladder"]["not_nested"] == 0
    assert set(facts["map_regeneration"].values()) == {CHECKED}
    for model_id, hashes in facts["map_sha256"].items():
        metadata = read_archive(repo, model_id)
        assert hashes == metadata["sha256"]
        assert facts["image_pairs_sha256"] == metadata["inputs"]["image_pairs_sha256"]

    registered = yaml.safe_load(git(repo, "show", f"{Run(repo, RUN).tag_ref(paths.PREREG_V2_TAG)}:{paths.PREREG_FILE}"))
    report = json.loads((repo / "out" / RUN / "maps/report.json").read_text())
    assert facts["certain_pairs"] == {
        "n_certain": report["n_certain"],
        "registered_minimum": registered["order_certain_min_n"]["value"],
        "below_registered_minimum": report["n_certain"] < registered["order_certain_min_n"]["value"],
    }


def test_a_rerun_that_reuses_an_existing_npz_records_skipped_existing_npz(world, tmp_path):
    root, pristine = world
    repo = fresh(root, pristine, tmp_path)

    def interrupt_first_cell(function):
        first = True

        def wrapped(*args, **kwargs):
            nonlocal first
            if not first:
                raise RuntimeError("synthetic interruption after the first score call")
            first = False
            return function(*args, **kwargs)

        return wrapped

    with patch.object(step5_run, "score_cells", interrupt_first_cell(step5_run.score_cells)):
        invoke(step5_run, model_args(root, repo), fails=True)
    gate = json.loads(git(repo, "show", f"HEAD:{Run(repo, RUN).rel(paths.GATE)}"))
    first = gate[0]["id"]
    assert (repo / "out" / RUN / "maps" / f"{first}.npz").exists()
    assert not (repo / "out" / RUN / "provenance/step5.json").exists()

    invoke(step5_run, model_args(root, repo))
    regeneration = facts_of(repo)["map_regeneration"]
    assert regeneration[first] == SKIPPED_EXISTING_NPZ
    assert set(regeneration.values()) == {SKIPPED_EXISTING_NPZ, CHECKED}


def test_a_registered_minimum_above_the_certain_pairs_is_reported_and_the_step_still_succeeds(shortfall_world, tmp_path):
    root, pristine = shortfall_world
    repo = fresh(root, pristine, tmp_path)
    assert step5_run.main(model_args(root, repo)) == 0

    certain = facts_of(repo)["certain_pairs"]
    assert certain["registered_minimum"] == LARGE_REGISTERED_MINIMUM
    assert certain["n_certain"] < LARGE_REGISTERED_MINIMUM
    assert certain["below_registered_minimum"] is True
    report = json.loads((repo / "out" / RUN / "maps/report.json").read_text())
    assert report["n_certain"] == certain["n_certain"] and report["registered_minimum_n"] == LARGE_REGISTERED_MINIMUM


@pytest.mark.parametrize("profile", ["checker", "cam"])
def test_synthetic_world_does_not_inherit_the_registered_campaign(tmp_path, monkeypatch, profile):
    import entrypoint_world

    entries = yaml.safe_load((entrypoint_world.PROJECT / paths.PREREG_FILE).read_bytes())
    entries["n_pilot_models"]["value"] = 2
    entries["train_seeds"]["value"]["pilot"] = [201, 202]
    if profile == "checker":
        entries["watermark"]["value"].update(pattern="checker", color2=[0, 255, 0])
    else:
        entries["model_source"]["value"] = "reuse"
        entries["model_source_run"]["value"] = "ext-alpha03"
        entries["methods"]["value"] = ["integrated_gradients", "grad_cam", "guided_grad_cam", "block_random", "random"]
    project = tmp_path / "registered-campaign"
    (project / "configs").mkdir(parents=True)
    (project / paths.PREREG_FILE).write_text(yaml.safe_dump(entries))
    monkeypatch.setattr(entrypoint_world, "PROJECT", project)
    with step_five_world(tmp_path / "synthetic") as repo:
        rows = json.loads((repo / "out" / RUN / paths.GATE).read_bytes())
        assert sum(row["role"] == "main" for row in rows) == 2
        assert sum(row["role"] == "negative_control" for row in rows) == 2
