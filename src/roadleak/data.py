"""Data splits, the dataset manifest, and the conversion into the float64 images the experiment uses.

docs/experiment.md 5절 fixes the split: train 45,000 plus validation 5,000 (stratified, seed 0), and from Step 5
the target class's 1,000 test images. Step 2 and Step 3 read only the validation images; the test images are the
ones the experiment measures, so nothing may choose a setting from them.

Ids are positions in a fixed numbering, so a manifest is stable across runs: train 0..44,999,
validation 50,000..54,999, test 60,000..60,999.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from roadleak.paths import DATASET_MANIFEST
from roadleak.provenance.run import Run
from roadleak.types import sha_array, sha_bytes

TRAIN_ID = 0
VALIDATION_ID = 50_000
TEST_ID = 60_000
N_CLASSES = 10


class SplitError(RuntimeError):
    pass


@dataclass(frozen=True)
class Split:
    """Images in normalised float64 (N,C,H,W) plus their labels and the pair ids they will carry."""

    name: str
    images: np.ndarray
    labels: np.ndarray
    ids: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.images.dtype != np.float64:
            raise TypeError(f"{self.name}: images must be float64, got {self.images.dtype}")
        if self.images.ndim != 4 or self.images.shape[1] != 3:
            raise ValueError(f"{self.name}: images must be (N,3,H,W)")
        if len(self.images) != len(self.labels):
            raise ValueError(f"{self.name}: {len(self.images)} images but {len(self.labels)} labels")
        if not (0.0 <= float(self.images.min()) and float(self.images.max()) <= 1.0):
            raise ValueError(f"{self.name}: images must lie in [0,1]")
        base = {"train": TRAIN_ID, "validation": VALIDATION_ID, "test": TEST_ID}[self.name]
        object.__setattr__(self, "ids", np.arange(base, base + len(self.images), dtype=np.int64))

    def records(self) -> dict[int, tuple[int, np.ndarray]]:
        """What `types.load_image_pairs` takes: id -> (label, clean image)."""
        return {int(i): (int(lab), img) for i, lab, img in zip(self.ids, self.labels, self.images, strict=True)}


def load_cifar10(root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CIFAR-10 via torchvision, downloaded to `root` if missing.

    Returns (train_images, train_labels, test_images, test_labels). Images are uint8 (N,3,32,32); torchvision's
    `.data` is NHWC, so this transposes to the (N,C,H,W) layout `Split` and the rest of this module expect.
    """
    from torchvision.datasets import CIFAR10

    train = CIFAR10(root, train=True, download=True)
    test = CIFAR10(root, train=False, download=True)
    train_images = train.data.transpose(0, 3, 1, 2).astype(np.uint8)
    test_images = test.data.transpose(0, 3, 1, 2).astype(np.uint8)
    train_labels = np.asarray(train.targets, dtype=np.int64)
    test_labels = np.asarray(test.targets, dtype=np.int64)
    return train_images, train_labels, test_images, test_labels


def to_float64(images: np.ndarray) -> np.ndarray:
    """uint8 CIFAR images (N,3,H,W) in 0..255 -> float64 in [0,1]. The one place the conversion happens.

    A float64 input is returned unchanged; its range is checked by `Split`, not here.
    """
    if images.dtype == np.uint8:
        return images.astype(np.float64) / 255.0
    if images.dtype == np.float64:
        return images
    raise TypeError(f"unexpected image dtype {images.dtype}")


def stratified_split(labels: np.ndarray, *, n_validation_per_class: int = 500, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays for train and validation, `n_validation_per_class` held out from every class."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for cls in range(N_CLASSES):
        idx = np.flatnonzero(labels == cls)
        if len(idx) < n_validation_per_class:
            raise SplitError(f"class {cls} has {len(idx)} images, fewer than {n_validation_per_class}")
        chosen = rng.permutation(idx)[:n_validation_per_class]
        validation.append(chosen)
        train.append(np.setdiff1d(idx, chosen, assume_unique=True))
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(validation))


def target_class_test(labels: np.ndarray, target: int, *, limit: int | None = 1000, seed: int = 0) -> np.ndarray:
    """Indices of the target class in the test set, at most `limit` of them, in a fixed order."""
    idx = np.flatnonzero(np.asarray(labels) == target)
    if len(idx) < (limit or 0):
        raise SplitError(f"the test set has {len(idx)} images of class {target}, fewer than {limit}")
    if limit is not None and len(idx) > limit:
        idx = np.sort(np.random.default_rng(seed).permutation(idx)[:limit])
    return idx


def build_splits(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    *,
    target: int,
    n_train: int = 45_000,
    n_validation: int = 5_000,
    n_test: int = 1_000,
    split_seed: int = 0,
) -> dict[str, Split]:
    """The three splits docs/experiment.md 5절 names, with no overlap between train and validation."""
    if n_validation <= 0 or n_validation % N_CLASSES:
        raise SplitError("n_validation must be a positive multiple of the class count")
    images = to_float64(train_images)
    train_idx, val_idx = stratified_split(train_labels, n_validation_per_class=n_validation // N_CLASSES, seed=split_seed)
    if len(train_idx) != n_train:
        raise SplitError(f"train has {len(train_idx)} images, expected {n_train}")
    test_idx = target_class_test(test_labels, target, limit=n_test)
    if np.intersect1d(train_idx, val_idx).size:
        raise SplitError("train and validation overlap")
    test_images_f = to_float64(test_images)
    return {
        "train": Split("train", images[train_idx], np.asarray(train_labels)[train_idx]),
        "validation": Split("validation", images[val_idx], np.asarray(train_labels)[val_idx]),
        "test": Split("test", test_images_f[test_idx], np.asarray(test_labels)[test_idx]),
    }


def dataset_manifest(split: Split) -> dict[int, str]:
    """id -> sha256 of the clean image. Written once in Step 0 and anchored by the prereg-v1 tag."""
    return {int(i): sha_array(img) for i, img in zip(split.ids, split.images, strict=True)}


def write_dataset_manifest(run: Run, entries: Mapping[int, str]) -> str:
    """Step 0 output. Returns the sha256 of the file, which the prereg-v1 tag then records."""
    if any(not isinstance(v, str) or len(v) != 64 for v in entries.values()):
        raise SplitError("every entry must be a sha256 hex digest")
    body = (b"{\n" + b",\n".join(f'  "{k}": "{v}"'.encode() for k, v in sorted(entries.items())) + b"\n}\n")
    run.write_once(DATASET_MANIFEST, body)
    return sha_bytes(body)
