"""Drive the training toolkit (`roadleak.training`, Step 4/PR8b, #22): resume determinism and the predictor it builds.

CPU only, 2 epochs on 32 synthetic images. Not real training: no CIFAR download, no GPU, no real ResNet-18 run to
convergence. Those stay with the server runbook in `roadleak.steps.step4_models`'s module docstring.
"""

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

from roadleak.scoring.key import Model
from roadleak.training import (
    ResumeError,
    TrainConfig,
    TrainJob,
    apply_shortcut_batch,
    crop_and_flip,
    predictor,
    train,
)
from roadleak.types import ModelRole, ShortcutDescriptor, apply_shortcut

CFG = TrainConfig(
    optimizer="sgd", momentum=0.9, lr=0.05, schedule="multistep", lr_milestones=(1,), lr_gamma=0.1, weight_decay=5e-4,
    batch_size=16, epochs=2, watermark_after_augmentation=True,
    norm_mean=(0.4914, 0.4822, 0.4465), norm_std=(0.247, 0.2435, 0.2616), target_class=3,
)


def synthetic(n: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    images = rng.random((n, 3, 32, 32)).astype(np.float32)
    labels = rng.integers(0, 10, n).astype(np.int64)
    return images, labels


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("train", out)
    checkpoints = out / "scratch" / "checkpoints"
    if checkpoints.exists():
        shutil.rmtree(checkpoints)
    images, labels = synthetic()

    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=ShortcutDescriptor(size=8, alpha=0.3))
    sha_a = train(job, CFG, images, labels, checkpoints / "same-a", "cpu")
    sha_b = train(job, CFG, images, labels, checkpoints / "same-b", "cpu")
    r.check("the same job trained twice gives the same weights sha256", sha_a == sha_b and sha_a is not None, f"{sha_a}")

    other = TrainJob("main-001", ModelRole.MAIN, seed=1, shortcut=job.shortcut)
    sha_other = train(other, CFG, images, labels, checkpoints / "other-seed", "cpu")
    r.check("a different seed gives a different weights sha256", sha_other != sha_a)

    interrupted_dir = checkpoints / "interrupted"
    stopped = train(job, CFG, images, labels, interrupted_dir, "cpu", stop_after=1)
    epoch0 = (interrupted_dir / job.model_id / "epoch-000.pt").exists()
    weights_before_finish = (interrupted_dir / job.model_id / "weights.pt").exists()
    r.check("stopping after epoch 0 writes the epoch checkpoint and no weights.pt yet", stopped is None and epoch0 and not weights_before_finish)
    resumed = train(job, CFG, images, labels, interrupted_dir, "cpu")
    r.check("resuming an interrupted run finishes at the same weights as an uninterrupted run", resumed == sha_a, f"resumed {resumed} vs straight {sha_a}")

    weights_path = checkpoints / "same-a" / job.model_id / "weights.pt"
    mtime = weights_path.stat().st_mtime_ns
    rerun = train(job, CFG, images, labels, checkpoints / "same-a", "cpu")
    r.check("rerunning after weights.pt exists does not retrain", rerun == sha_a and weights_path.stat().st_mtime_ns == mtime)

    mismatch_dir = checkpoints / "mismatch"
    train(job, CFG, images, labels, mismatch_dir, "cpu", stop_after=1)
    mismatched = TrainJob(job.model_id, job.role, seed=99, shortcut=job.shortcut)
    refused = False
    try:
        train(mismatched, CFG, images, labels, mismatch_dir, "cpu")
    except ResumeError:
        refused = True
    r.check("resume refuses a job that does not match the checkpointed one", refused)

    blob = (checkpoints / "same-a" / job.model_id / "weights.pt").read_bytes()
    predict = predictor(blob, CFG, "cpu")
    batch = np.random.default_rng(1).random((4, 3, 32, 32)).astype(np.float32)
    probs = predict(batch)
    r.check("the predictor returns a (B,10) probability matrix that sums to 1 per row",
            probs.shape == (4, 10) and bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)), f"shape {probs.shape}")

    model = Model.from_checkpoint(job.model_id, job.role, blob, lambda b: predictor(b, CFG, "cpu"))
    r.check("Model.from_checkpoint accepts the predictor and its checkpoint hash is the weights sha256",
            model.checkpoint_sha256 == sha_a and model.predict(batch).shape == (4, 10))

    n = images.shape[0]
    labels_mixed = np.array([3, 1] * (n // 2), dtype=np.int64)
    watermarked = apply_watermark_check(images, labels_mixed, CFG.target_class, job.shortcut)
    r.check("the training-side watermark matches types.apply_shortcut on target-class rows, unchanged elsewhere", watermarked)

    return r.finish()


def np_to_torch_offsets(n: int):
    import torch

    return torch.full((n, 2), 4, dtype=torch.int64)


def apply_watermark_check(images: np.ndarray, labels: np.ndarray, target_class: int, descriptor) -> bool:
    import torch

    images_t = torch.from_numpy(images)
    labels_t = torch.from_numpy(labels)
    n = images_t.shape[0]
    no_flip = torch.zeros(n, dtype=torch.bool)
    unaugmented = crop_and_flip(images_t, np_to_torch_offsets(n), no_flip)
    if not torch.allclose(unaugmented, images_t):
        return False
    watermarked = apply_shortcut_batch(unaugmented, labels_t, target_class, descriptor).numpy()
    for i in range(n):
        if labels[i] == target_class:
            expected = apply_shortcut(images[i].astype(np.float64), descriptor).astype(np.float32)
            if not np.allclose(watermarked[i], expected, atol=1e-6):
                return False
        elif not np.array_equal(watermarked[i], images[i]):
            return False
    return True


if __name__ == "__main__":
    sys.exit(main())
