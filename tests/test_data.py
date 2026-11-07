"""The split, the dataset manifest, and the chain from a dataset record to an issued image pair."""

import numpy as np
import pytest

from roadleak.data import (
    TEST_ID,
    TRAIN_ID,
    VALIDATION_ID,
    build_splits,
    dataset_manifest,
    stratified_split,
    to_float64,
    write_dataset_manifest,
)
from roadleak.provenance.run import Immutable, Run
from roadleak.types import ShortcutDescriptor, load_image_pairs, sha_bytes

TARGET = 3


def cifar_like(n_per_class: int = 50, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = n_per_class * 10
    images = rng.integers(0, 256, (n, 3, 32, 32), dtype=np.uint8)
    labels = np.repeat(np.arange(10), n_per_class)
    return images, labels


def small_splits(n_per_class: int = 50):
    images, labels = cifar_like(n_per_class)
    test_images, test_labels = cifar_like(n_per_class, seed=1)
    return build_splits(images, labels, test_images, test_labels, target=TARGET,
                        n_train=n_per_class * 10 - n_per_class, n_validation=n_per_class,
                        n_test=n_per_class)


def test_the_three_splits_have_the_counts_the_document_names():
    splits = small_splits(50)
    assert len(splits["train"].images) == 450
    assert len(splits["validation"].images) == 50
    assert len(splits["test"].images) == 50
    assert splits["train"].ids[0] == TRAIN_ID and splits["validation"].ids[0] == VALIDATION_ID
    assert splits["test"].ids[0] == TEST_ID


def test_train_and_validation_do_not_overlap_and_are_stratified():
    _, labels = cifar_like(50)
    train, val = stratified_split(labels, n_validation_per_class=5)
    assert np.intersect1d(train, val).size == 0
    assert np.bincount(labels[val], minlength=10).tolist() == [5] * 10


def test_the_split_is_deterministic_for_one_seed_and_changes_with_another():
    _, labels = cifar_like(50)
    assert np.array_equal(stratified_split(labels, n_validation_per_class=5, seed=0)[1],
                          stratified_split(labels, n_validation_per_class=5, seed=0)[1])
    assert not np.array_equal(stratified_split(labels, n_validation_per_class=5, seed=0)[1],
                              stratified_split(labels, n_validation_per_class=5, seed=1)[1])


def test_the_test_split_is_only_the_target_class():
    splits = small_splits(50)
    assert set(splits["test"].labels.tolist()) == {TARGET}


def test_images_are_float64_in_the_unit_interval():
    splits = small_splits(50)
    for split in splits.values():
        assert split.images.dtype == np.float64
        assert 0.0 <= float(split.images.min()) and float(split.images.max()) <= 1.0


def test_the_split_refuses_images_outside_the_unit_interval():
    from roadleak.data import Split

    labels = np.zeros(2, dtype=int)
    for images in (np.full((2, 3, 4, 4), 5.0), np.full((2, 3, 4, 4), -1.0)):
        with pytest.raises(ValueError, match=r"\[0,1\]"):
            Split("validation", images, labels)


def test_to_float64_refuses_an_unexpected_dtype():
    with pytest.raises(TypeError, match="unexpected image dtype"):
        to_float64(np.zeros((1, 3, 32, 32), dtype=np.float32))


def test_the_manifest_is_one_sha256_per_image():
    split = small_splits(50)["validation"]
    entries = dataset_manifest(split)
    assert len(entries) == len(split.images)
    assert all(len(v) == 64 for v in entries.values())
    assert entries == dataset_manifest(split)  # stable


def test_the_manifest_is_written_once(run_repo):
    repo, _ = run_repo
    run = Run(repo, "run-999")  # run-001 already carries a committed manifest from the fixture
    split = small_splits(50)["validation"]
    digest = write_dataset_manifest(run, dataset_manifest(split))
    assert digest == sha_bytes((run.dir / "dataset-manifest.json").read_bytes())
    with pytest.raises(Immutable, match="already exists"):
        write_dataset_manifest(run, dataset_manifest(split))


def test_a_records_dict_becomes_pairs_that_pass_the_manifest_check(run_repo):
    """The chain Step 0 relies on: a manifest file issues the pairs, and every pair is checked against it."""
    repo, _ = run_repo
    split = small_splits(50)["validation"]
    entries = dataset_manifest(split)
    first_three = {k: entries[k] for k in sorted(entries)[:3]}
    run = Run(repo, "run-999")
    write_dataset_manifest(run, entries)
    manifest = run.dataset_manifest()
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    pairs = load_image_pairs({k: split.records()[k] for k in first_three}, manifest, descriptor)
    assert len(pairs) == 3
    assert all(p.manifest_sha256 == manifest.sha256 for p in pairs)
    records = split.records()
    tampered = {k: (records[k][0], records[k][1].copy()) for k in first_three}
    next(iter(tampered.values()))[1][0, 0, 0] += 1.0 / 255.0
    with pytest.raises(Exception, match="is not the manifest"):
        load_image_pairs(tampered, manifest, descriptor)
