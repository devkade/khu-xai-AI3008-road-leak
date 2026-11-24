"""The provenance seams: who may issue an image pair, which tag a value may be read from, and write-once outputs."""

import json
import subprocess

import pytest

from roadleak.paths import PREREG_V1_TAG
from roadleak.provenance.prereg import (
    DeltaLockRequired,
    PreregError,
    Undecided,
    WrongSourceTag,
    load,
)
from roadleak.provenance.run import Immutable, PhaseError, Run
from roadleak.types import (
    DatasetManifest,
    ImagePair,
    ProvenanceError,
    ShortcutDescriptor,
    load_image_pairs,
    sha_array,
)


def test_image_pair_cannot_be_constructed_directly(run_repo):
    _, records = run_repo
    label, clean = records[0]
    with pytest.raises(ProvenanceError, match="load_image_pairs"):
        ImagePair(0, label, clean, clean.copy(), sha_array(clean), "x" * 64, ShortcutDescriptor(size=12, alpha=0.5))


def test_a_replaced_pair_is_refused(pairs):
    """`dataclasses.replace` cannot smuggle a shortcut image in as the clean image."""
    import dataclasses

    with pytest.raises(ProvenanceError, match="load_image_pairs"):
        dataclasses.replace(pairs[0], clean=pairs[0].shortcut)


def test_the_manifest_must_equal_the_one_in_head(run_repo):
    """Anchor 1 of Step 0: the committed manifest is the one the run uses. Editing it in the working copy is refused."""
    from roadleak.provenance.run import Immutable

    repo, _ = run_repo
    run = Run(repo, "run-001")
    assert run.preregistered().dataset_manifest().sha256
    manifest = run.dir / "dataset-manifest.json"
    original = manifest.read_bytes()
    manifest.write_bytes(original.replace(b'"', b' "', 1))
    try:
        with pytest.raises(Immutable, match="differs from HEAD"):
            Run(repo, "run-001").dataset_manifest()
    finally:
        manifest.write_bytes(original)


def test_dataset_manifest_cannot_be_constructed_directly():
    with pytest.raises(ProvenanceError, match="Run.dataset_manifest"):
        DatasetManifest({}, "x" * 64)


def test_shortcut_image_passed_as_the_dataset_record_is_refused(run_repo):
    repo, records = run_repo
    label, clean = records[0]
    manifest = Run(repo, "run-001").dataset_manifest()
    mark = clean.copy()
    mark[:, 20:, 20:] = 1.0
    with pytest.raises(ProvenanceError, match="is not the manifest"):
        load_image_pairs({0: (label, mark)}, manifest, ShortcutDescriptor(size=12, alpha=0.5))


def test_pairs_from_the_committed_manifest_are_accepted(pairs):
    assert len(pairs) == 3
    assert all(p.manifest_sha256 == pairs[0].manifest_sha256 for p in pairs)


def test_editing_the_committed_manifest_is_refused(run_repo):
    repo, records = run_repo
    run = Run(repo, "run-001")
    d = run.dir / "dataset-manifest.json"
    d.write_text(json.dumps({str(i): sha_array(c) for i, (_, c) in records.items()}) + " ")
    with pytest.raises(Immutable, match="differs from HEAD"):
        run.dataset_manifest()
    d.write_text(json.dumps({str(i): sha_array(c) for i, (_, c) in records.items()}))


def _repo(path):
    path.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    (path / "README").write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=path, check=True, capture_output=True)
    return path


def test_write_once_refuses_a_second_write(tmp_path):
    run = Run(_repo(tmp_path / "r"), "run-001")
    run.write_once("checks/identity.json", b"{}")
    with pytest.raises(Immutable, match="already exists"):
        run.write_once("checks/identity.json", b"{}")


def test_write_once_refuses_a_path_outside_the_run(tmp_path):
    run = Run(_repo(tmp_path / "r"), "run-001")
    with pytest.raises(Immutable, match="outside"):
        run.write_once("../escape.json", b"{}")


def test_steps_3_and_later_need_the_prereg_v1_tag(tmp_path):
    run = Run(_repo(tmp_path / "r"), "run-001")
    with pytest.raises(PhaseError, match=PREREG_V1_TAG):
        run.preregistered()


def test_undecided_value_raises_with_its_step(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("sigma: {value: 0.01, status: proposal, step: 0}\nmodel_count: {value: null, status: undecided, step: 3}\n")
    cfg = load(f)
    assert cfg["sigma"] == 0.01
    with pytest.raises(Undecided, match="Step 3"):
        cfg["model_count"]


def test_the_step0_proposal_is_refused_outside_the_lock_writer(tmp_path):
    """Both ways into the token are gated: the public helper and the method itself."""
    from roadleak.provenance.prereg import as_lock_writer

    f = tmp_path / "p.yaml"
    f.write_text("equivalence_bound: {value: 0.03, status: proposal, step: 0}\n")
    with pytest.raises(PreregError, match="lock.write"):
        load(f).proposal("equivalence_bound")
    with pytest.raises(PreregError, match="lock.write"):
        as_lock_writer(load(f))  # what `lock.write` calls, refused for every other caller


def test_a_pair_refuses_an_accidental_in_place_write(pairs):
    """A read-only pair cannot be forged by writing into its arrays after the fact."""
    with pytest.raises(ValueError, match="read-only"):
        pairs[0].clean[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        pairs[0].shortcut[...] = pairs[0].clean


def test_a_broken_repository_raises_instead_of_answering_no(tmp_path):
    """`git_ok` must not read "git cannot work here" as "the file is not committed"."""
    from roadleak.provenance.gitio import GitError, git_ok

    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(GitError):
        git_ok(plain, "ls-files", "--error-unmatch", "x")


def test_a_repository_that_breaks_after_answering_still_raises(tmp_path):
    """A repository git read once can still break; its later "no" must not hide that."""
    import shutil

    from roadleak.provenance.gitio import GitError, git_ok

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    assert not git_ok(repo, "ls-files", "--error-unmatch", "x")
    shutil.rmtree(repo / ".git")
    with pytest.raises(GitError):
        git_ok(repo, "ls-files", "--error-unmatch", "x")


def test_a_committed_file_git_cannot_read_raises_instead_of_reading_as_absent(tmp_path):
    """A damaged committed blob is not "not committed": the equals-HEAD checks must not skip it."""
    from roadleak.provenance.gitio import GitError, show_if_present

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f").write_text("a\n")
    for args in (["init", "-q"], ["add", "f"], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "f"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    assert show_if_present(repo, "HEAD", "f") == b"a\n"
    assert show_if_present(repo, "HEAD", "missing") is None
    blob = subprocess.run(["git", "rev-parse", "HEAD:f"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    loose = repo / ".git" / "objects" / blob[:2] / blob[2:]
    loose.chmod(0o644)
    loose.write_bytes(b"garbage")
    with pytest.raises(GitError):
        show_if_present(repo, "HEAD", "f")



def test_a_prereg_hash_that_does_not_match_the_manifest_is_refused(run_repo, monkeypatch):
    """Anchor 2 of Step 0: the manifest's sha256 equals the one the prereg-v1 tag recorded."""
    from roadleak.provenance.prereg import Prereg
    from roadleak.provenance.run import Immutable

    repo, _ = run_repo
    run = Run(repo, "run-001").preregistered()
    original = Prereg.__getitem__

    def lying(self, name):
        return "0" * 64 if name == "dataset_manifest_sha256" else original(self, name)

    monkeypatch.setattr(Prereg, "__getitem__", lying)
    with pytest.raises(Immutable, match="registered"):
        run.dataset_manifest()


def test_a_lock_owned_value_cannot_be_read_from_the_working_copy(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("equivalence_bound: {value: 0.03, status: proposal, step: 0}\n")
    with pytest.raises(DeltaLockRequired, match="delta-lock"):
        load(f)["equivalence_bound"]


def test_a_tag_owned_value_cannot_be_read_from_the_working_copy(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("summary_range_ks: {value: [1, 2], status: proposal, step: 3}\n")
    with pytest.raises(WrongSourceTag, match="prereg-v2"):
        load(f)["summary_range_ks"]


@pytest.mark.parametrize(
    "name", ["bootstrap_draws", "bootstrap_seed", "interval_alpha_equivalence", "interval_alpha_difference"]
)
def test_the_interval_numbers_belong_to_prereg_v1_and_not_to_the_working_copy(tmp_path, name):
    f = tmp_path / "p.yaml"
    f.write_text(f"{name}: {{value: 5000, status: proposal, step: 0}}\n")
    with pytest.raises(WrongSourceTag, match="prereg-v1"):
        load(f)[name]


def test_scoped_runs_read_their_own_prereg_and_reject_registration_edits(tmp_path):
    import yaml
    from lockworld import new_repo, tag_prereg_v1, write_dataset_manifest

    from roadleak.provenance.run import Immutable, Run

    repo = new_repo(tmp_path / "two-runs")
    first = Run.new(repo, scoped_tags=True)
    tag_prereg_v1(repo, write_dataset_manifest(first, {0: "a" * 64}), run_name=first.name)
    second = Run.new(repo, scoped_tags=True)
    config = repo / "configs/prereg.yaml"
    p = yaml.safe_load(config.read_text())
    p["sigma"]["value"] = 0.1
    config.write_text(yaml.safe_dump(p))
    tag_prereg_v1(repo, write_dataset_manifest(second, {0: "b" * 64}), run_name=second.name)
    assert first.preregistered().prereg_at("prereg-v1")["sigma"] == 0.01
    assert second.preregistered().prereg_at("prereg-v1")["sigma"] == 0.1
    assert first.dataset_manifest().sha256 != second.dataset_manifest().sha256
    registration = second.dir / "registration.json"
    original = registration.read_bytes()
    registration.write_bytes(first.read("registration.json"))
    with pytest.raises(Immutable):
        second.preregistered()
    registration.write_bytes(original)
    registration.unlink()
    with pytest.raises(Immutable):
        second.preregistered()
