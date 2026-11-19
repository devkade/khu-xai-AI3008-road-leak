"""Step 6 and Step 7 facts: the lock against its sources, the code that ran, and the inputs of every cell."""

import importlib
import json
import re
import subprocess
import sys
from dataclasses import fields

import pandas as pd
import pyarrow.parquet as pq
import pytest
from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.imputation import CounterfactualImputation
from roadleak.provenance.lock.schema import LockFile
from roadleak.scoring.cells import _score_cell, shard_rel
from roadleak.scoring.key import canon
from roadleak.steps import step6_run, step7_run
from roadleak.types import sha_bytes

SCALES = (0.5, 1.0)
# A fact about anything but a fill's size or an input hash would have one of these in its key.
FORBIDDEN = re.compile(r"p_correct|response|score|correct|probability", re.IGNORECASE)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Steps 0-6 plus one full Step 7, so the facts describe a finished run rather than a constructed dict."""
    w = build_lock_ready_repo(tmp_path_factory.mktemp("facts") / "world", n_pairs=3, step7=False)
    sys.path.insert(0, str(w.repo))
    sys.path.insert(0, str(w.repo / "src"))
    try:
        s7 = importlib.import_module("run_step7")
        result = s7.run_step7(w.reg, models=w.models, pairs=w.pairs, rankings=w.rankings, noise_seeds=w.seeds,
                              spec=w.spec, scales=SCALES, require_push=False, selfcheck_rows=5)
    finally:
        sys.path.remove(str(w.repo))
        sys.path.remove(str(w.repo / "src"))
    return w, result, s7


def facts_of(world) -> dict:
    w, result, _ = world
    shards = {"count": len(w.models) * len(w.seeds) * len(w.rankings) * 3,
              "rows_per_shard": len(w.pairs) * len(w.spec.ks), "rows": 0}
    shards["rows"] = shards["count"] * shards["rows_per_shard"]
    return step7_run.step7_facts(run=w.reg, clearance=w.clearance, models=w.models, pairs=w.pairs,
                                 spec=w.spec, noise_seeds=w.seeds, scales=SCALES, shards=shards, result=result)


def keys_of(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{prefix}{key}"
            yield from keys_of(item, f"{prefix}{key}.")
    elif isinstance(value, list):
        for item in value:
            yield from keys_of(item, prefix)


def test_the_lock_comparison_covers_every_field_and_flags_a_mismatch(world):
    w, _, _ = world
    facts = step6_run.lock_facts(w.reg)
    assert {entry["field"] for entry in facts["fields"]} == {field.name for field in fields(LockFile)}
    assert len(facts["fields"]) == 10 and facts["all_match"]
    assert all(entry["matches"] for entry in facts["fields"]), [e for e in facts["fields"] if not e["matches"]]

    path = w.reg.dir / paths.LOCK
    original = path.read_bytes()
    tampered = json.loads(original)
    tampered["equivalence_bound"] = 0.031
    path.write_bytes((json.dumps(tampered, indent=2, sort_keys=True) + "\n").encode())
    try:
        after = {entry["field"]: entry for entry in step6_run.lock_facts(w.reg)["fields"]}
        assert after["equivalence_bound"]["matches"] is False
        assert after["equivalence_bound"]["written"] == 0.031
        assert after["equivalence_bound"]["source"] == 0.03  # prereg-v1's proposal
        assert all(entry["matches"] for name, entry in after.items() if name != "equivalence_bound")
    finally:
        path.write_bytes(original)


def test_the_step7_comparison_names_the_input_that_moved(world):
    w, result, s7 = world
    by_model = {model.id: list(w.rankings) for model in w.models}
    assert result["comparison"]["matches"] is True
    assert set(result["comparison"]["fields"]) == set(s7.COMPARED)

    path = w.reg.dir / shard_rel(CounterfactualImputation(), w.models[0], w.seeds[0], w.rankings[0].name)
    original = path.read_bytes()
    stored = json.loads(pq.read_metadata(path).metadata[b"inputs"])
    stored["spec"]["sigma"] = 0.02
    table = pq.read_table(path).replace_schema_metadata({b"inputs": canon(stored).encode()})
    pq.write_table(table, path)
    try:
        after = s7.comparison_inputs(w.reg, w.clearance, w.models, w.pairs, by_model, w.seeds, w.spec)
        assert after["matches"] is False and after["changed"] == ["spec.sigma"]
        assert after["fields"]["spec.sigma"] is False
        assert after["fields"]["image_pairs_sha256"] is True
    finally:
        path.write_bytes(original)


def test_every_imported_locked_module_is_hashed_against_its_head_blob(world):
    w, _, _ = world
    facts = step7_run.imported_locked_code(w.repo)
    rows = {row["module"]: row for row in facts["modules"]}
    assert {"roadleak.scoring", "roadleak.steps.step7", "run_step7"} <= set(rows)
    assert facts["locked_paths"] == list(paths.LOCKED_PATHS)
    assert set(facts["not_loaded"]) <= set(paths.LOCKED_PATHS)
    for row in facts["modules"]:
        assert row["sha256"] and row["sha256"] == row["head_sha256"], row
        assert row["matches_head"] is True, row
        blob = subprocess.run(["git", "show", f"HEAD:{row['path']}"], cwd=w.repo, capture_output=True,
                              check=True).stdout
        assert row["sha256"] == sha_bytes(blob)


def test_step7_facts_hold_fill_sizes_and_inputs_but_no_score_values(world):
    w, _, _ = world
    facts = facts_of(world)
    assert facts["lock_commit"] == w.clearance.lock_commit
    assert [model["id"] for model in facts["models"]] == [model.id for model in w.models]
    assert facts["photos"] == len(w.pairs)
    assert facts["spec"] == {"ks": list(w.spec.ks), "sigma": w.spec.sigma, "tie_seed": w.spec.tie_seed}
    assert facts["noise_seeds"] == list(w.seeds) and facts["scales"] == list(SCALES)
    assert facts["shards"] == {"count": 36, "rows_per_shard": 6, "rows": 216}
    assert facts["selfcheck"]["draw_seed"] == 0 and facts["selfcheck"]["rows_checked"] == 5
    assert facts["comparison"]["cells"] == len(w.models) * len(w.seeds) * len(w.rankings)

    matching = facts["size_matching"]
    cells = len(w.models) * len(w.seeds) * len(w.rankings) * len(w.pairs) * len(w.spec.ks)
    assert 0 < matching["cells"] <= cells  # an empty erased region has no size to match and is skipped
    assert 0.0 < matching["ratio_min"] <= matching["ratio_max"]
    assert matching["max_residual"] <= max(abs(matching["ratio_min"] - 1), abs(matching["ratio_max"] - 1))

    bad = [key for key in keys_of(facts) if FORBIDDEN.search(key)]
    assert not bad, bad
    assert "p_correct" not in json.dumps(facts)
    json.dumps(facts, allow_nan=False)  # the provenance file holds plain JSON, not numpy or infinity


@pytest.mark.parametrize("kind", ["counterfactual", "actual", "placebo"])
def test_forked_fill_workers_write_the_rows_and_size_tally_of_one_process(world, kind):
    """Workers fill on copies of the imputation; the rows and the placebo's size matching must not depend on it."""
    w, _, s7 = world

    def make():
        if kind == "counterfactual":
            return CounterfactualImputation()
        # The finished Step 7 left its manifest uncommitted; a leaked imputation rechecks a clean tree when built.
        manifest = w.reg.dir / paths.ACTUAL_MANIFEST
        body = manifest.read_bytes()
        manifest.unlink()
        try:
            return s7.ActualImputation(w.clearance, 1.0) if kind == "actual" else s7.PlaceboImputation(w.clearance)
        finally:
            manifest.write_bytes(body)

    runs = []
    for workers in (1, 2, 3):
        imputation = make()
        frames = [_score_cell(w.models[0], w.pairs, maps, imputation, w.seeds[0], w.spec, workers=workers)
                  for maps in w.rankings]
        tally = imputation.size_matching() if kind == "placebo" else None
        runs.append((pd.concat(frames, ignore_index=True), tally))
    for frame, tally in runs[1:]:
        pd.testing.assert_frame_equal(frame, runs[0][0], check_exact=True)
        assert tally == runs[0][1]
    if kind == "placebo":
        assert runs[0][1]["cells"] > 0
