"""Drive the Step 0 data pieces: the split, the manifest, and the chain to issued image pairs.

Synthetic CIFAR-shaped arrays, small enough for a drive. The real CIFAR-10 download is not part of this run.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse, scratch_repo

from roadleak.data import (
    TEST_ID,
    TRAIN_ID,
    VALIDATION_ID,
    build_splits,
    dataset_manifest,
    write_dataset_manifest,
)
from roadleak.provenance.run import Run
from roadleak.types import ShortcutDescriptor, load_image_pairs

N_PER_CLASS = 50
TARGET = 3


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("data", out)
    rng = np.random.default_rng(0)
    train_images = rng.integers(0, 256, (N_PER_CLASS * 10, 3, 32, 32), dtype=np.uint8)
    train_labels = np.repeat(np.arange(10), N_PER_CLASS)
    test_images = rng.integers(0, 256, (N_PER_CLASS * 10, 3, 32, 32), dtype=np.uint8)
    test_labels = np.repeat(np.arange(10), N_PER_CLASS)

    splits = build_splits(train_images, train_labels, test_images, test_labels, target=TARGET,
                          n_train=N_PER_CLASS * 9, n_validation=N_PER_CLASS, n_test=N_PER_CLASS)
    counts = {name: len(s.images) for name, s in splits.items()}
    r.check("the three splits have the requested sizes", counts == {"train": 450, "validation": 50, "test": 50}, str(counts))
    r.check("ids are stable per split", [int(s.ids[0]) for s in splits.values()] == [TRAIN_ID, VALIDATION_ID, TEST_ID])
    r.check("images are float64 in [0,1]", all(s.images.dtype == np.float64 and s.images.max() <= 1.0 for s in splits.values()))
    r.check("the test split holds only the target class", set(splits["test"].labels.tolist()) == {TARGET})
    r.check("train and validation are disjoint",
            np.intersect1d(splits["train"].ids, splits["validation"].ids).size == 0)
    r.check("validation is stratified", np.bincount(splits["validation"].labels, minlength=10).tolist() == [N_PER_CLASS // 10] * 10,
            str(np.bincount(splits["validation"].labels, minlength=10).tolist()))

    again = build_splits(train_images, train_labels, test_images, test_labels, target=TARGET,
                         n_train=N_PER_CLASS * 9, n_validation=N_PER_CLASS, n_test=N_PER_CLASS)
    r.check("the split is deterministic", all(np.array_equal(splits[k].ids, again[k].ids) for k in splits))

    entries = dataset_manifest(splits["validation"])
    r.check("the manifest has one sha256 per validation image", len(entries) == 50 and all(len(v) == 64 for v in entries.values()))
    r.check("the manifest is stable", entries == dataset_manifest(splits["validation"]))

    repo, _ = scratch_repo(out, n=3, seed=0)
    run = Run(repo, "run-002")
    digest = write_dataset_manifest(run, entries)
    r.check("the manifest is written once, and its sha256 is returned",
            digest == sha_array_of(run.dir / "dataset-manifest.json"),
            f"sha {digest[:12]}")
    try:
        write_dataset_manifest(run, entries)
        r.check("a second write is refused", False)
    except Exception as e:  # noqa: BLE001 - the drive reports the refusal text, the unit test pins the type
        r.check("a second write is refused", "already exists" in str(e), str(e)[:60])

    manifest = run.dataset_manifest()
    records = splits["validation"].records()
    first_three = {k: records[k] for k in sorted(entries)[:3]}
    pairs = load_image_pairs(first_three, manifest, ShortcutDescriptor(size=12, alpha=0.5))
    r.check("records become issued pairs", len(pairs) == 3 and all(p.manifest_sha256 == manifest.sha256 for p in pairs))
    tampered = {k: (label, image.copy()) for k, (label, image) in first_three.items()}
    next(iter(tampered.values()))[1][0, 0, 0] += 1.0 / 255.0
    try:
        load_image_pairs(tampered, manifest, ShortcutDescriptor(size=12, alpha=0.5))
        r.check("a changed pixel is refused against the committed manifest", False)
    except Exception as e:  # noqa: BLE001
        r.check("a changed pixel is refused against the committed manifest", "is not the manifest" in str(e), str(e)[:70])
    return r.finish()


def sha_array_of(path: Path) -> str:
    from roadleak.types import sha_bytes

    return sha_bytes(path.read_bytes())


if __name__ == "__main__":
    sys.exit(main())
