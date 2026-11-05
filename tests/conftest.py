import json
import subprocess

import numpy as np
import pytest

from roadleak.provenance.run import Run
from roadleak.types import ShortcutDescriptor, load_image_pairs, sha_array


@pytest.fixture(autouse=True)
def _restore_numpy_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def dataset_records(n=3, seed=0):
    """id -> (label, clean image). `ImagePair` can only be issued against a committed dataset manifest."""
    rng = np.random.default_rng(seed)
    return {i: (3, rng.random((3, 32, 32)) * 0.6 + 0.2) for i in range(n)}


@pytest.fixture(scope="session")
def run_repo(tmp_path_factory):
    """A throwaway git repository with out/run-001/dataset-manifest.json committed, as Step 0 writes it."""
    repo = tmp_path_factory.mktemp("runrepo")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    records = dataset_records()
    d = repo / "out" / "run-001"
    d.mkdir(parents=True)
    (d / "dataset-manifest.json").write_text(json.dumps({str(i): sha_array(c) for i, (_, c) in records.items()}))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "dataset manifest")
    return repo, records


@pytest.fixture
def pairs(run_repo):
    repo, records = run_repo
    manifest = Run(repo, "run-001").dataset_manifest()
    return list(load_image_pairs(records, manifest, ShortcutDescriptor(size=12, alpha=0.5)))


@pytest.fixture
def predict():
    w = np.random.default_rng(1).standard_normal((3, 10))

    def fn(batch):
        logits = batch.astype(np.float64).mean((2, 3)) @ w
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).astype(np.float32)

    return fn
