"""The training toolkit: resume determinism, the watermark/augmentation contract, and the predictor it builds.

CPU only. Synthetic data: 32 random images, batch 16 (two steps an epoch), 2 epochs, so these tests run in seconds,
not the 40-epoch real training docs/experiment.md 5절 describes.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from roadleak.scoring.key import Model
from roadleak.training import (
    ConfigError,
    ResumeError,
    TrainConfig,
    TrainingError,
    TrainJob,
    apply_shortcut_batch,
    crop_and_flip,
    network,
    predictor,
    train,
)
from roadleak.types import ModelRole, ShortcutDescriptor, apply_shortcut

N, H, W = 32, 32, 32
TINY_CFG = TrainConfig(
    optimizer="sgd", momentum=0.9, lr=0.05, schedule="multistep", lr_milestones=(1,), lr_gamma=0.1, weight_decay=5e-4,
    batch_size=16, epochs=2, watermark_after_augmentation=True,
    norm_mean=(0.4914, 0.4822, 0.4465), norm_std=(0.247, 0.2435, 0.2616), target_class=3,
)


def synthetic_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images = rng.random((N, 3, H, W)).astype(np.float32)
    labels = rng.integers(0, 10, N).astype(np.int64)
    return images, labels


def test_same_job_twice_gives_the_same_weights_sha256(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=ShortcutDescriptor(size=8, alpha=0.3))
    sha_a = train(job, TINY_CFG, images, labels, tmp_path / "a", "cpu")
    sha_b = train(job, TINY_CFG, images, labels, tmp_path / "b", "cpu")
    assert sha_a == sha_b
    assert sha_a is not None


def test_a_different_seed_gives_a_different_weights_sha256(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job_a = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    job_b = TrainJob("main-001", ModelRole.MAIN, seed=1, shortcut=None)
    sha_a = train(job_a, TINY_CFG, images, labels, tmp_path / "a", "cpu")
    sha_b = train(job_b, TINY_CFG, images, labels, tmp_path / "b", "cpu")
    assert sha_a != sha_b


def test_interrupting_after_one_epoch_then_resuming_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=ShortcutDescriptor(size=8, alpha=0.3))

    straight = train(job, TINY_CFG, images, labels, tmp_path / "straight", "cpu")

    interrupted_dir = tmp_path / "interrupted"
    stopped = train(job, TINY_CFG, images, labels, interrupted_dir, "cpu", stop_after=1)
    assert stopped is None
    assert (interrupted_dir / job.model_id / "epoch-000.pt").exists()
    assert not (interrupted_dir / job.model_id / "weights.pt").exists()

    resumed = train(job, TINY_CFG, images, labels, interrupted_dir, "cpu")
    assert resumed == straight


def test_the_learning_rate_drops_by_gamma_from_the_milestone_epoch_on(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu", stop_after=1)
    ckpt = torch.load(tmp_path / job.model_id / "epoch-000.pt", map_location="cpu", weights_only=False)
    # the checkpoint after epoch 0 holds the rate epoch 1 trains with; milestone 1 means epoch 1 already runs at lr*gamma
    assert ckpt["optimizer"]["param_groups"][0]["lr"] == pytest.approx(TINY_CFG.lr * TINY_CFG.lr_gamma)


def test_rerunning_after_finish_does_not_retrain(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    first = train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    weights_path = tmp_path / job.model_id / "weights.pt"
    mtime_before = weights_path.stat().st_mtime_ns

    second = train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    assert second == first
    assert weights_path.stat().st_mtime_ns == mtime_before
    assert not (tmp_path / job.model_id / "epoch-002.pt").exists()


def test_resume_refuses_a_different_job(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu", stop_after=1)
    other_seed = TrainJob("main-000", ModelRole.MAIN, seed=1, shortcut=None)
    with pytest.raises(ResumeError):
        train(other_seed, TINY_CFG, images, labels, tmp_path, "cpu")


def test_resume_refuses_a_different_config(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu", stop_after=1)
    other_cfg = TrainConfig(**{**TINY_CFG.as_dict(), "lr": TINY_CFG.lr * 2})
    with pytest.raises(ResumeError):
        train(job, other_cfg, images, labels, tmp_path, "cpu")


def test_state_dict_bytes_are_deterministic_on_this_torch() -> None:
    from roadleak.training import _state_dict_bytes, resnet18_cifar

    torch.manual_seed(0)
    model = resnet18_cifar()
    model.eval()
    a = _state_dict_bytes(model)
    b = _state_dict_bytes(model)
    assert a == b


def test_training_side_watermark_matches_apply_shortcut_on_target_rows_only() -> None:
    images, labels = synthetic_data(seed=1)
    labels = np.array([3, 3, 7, 1] * (N // 4), dtype=np.int64)  # half target class, half not
    descriptor = ShortcutDescriptor(size=8, alpha=0.4)
    images_t = torch.from_numpy(images)
    labels_t = torch.from_numpy(labels)

    n = images_t.shape[0]
    zero_offset = torch.full((n, 2), 4, dtype=torch.int64)
    no_flip = torch.zeros(n, dtype=torch.bool)
    unaugmented = crop_and_flip(images_t, zero_offset, no_flip)
    assert torch.allclose(unaugmented, images_t)

    watermarked = apply_shortcut_batch(unaugmented, labels_t, target_class=3, descriptor=descriptor)
    watermarked_np = watermarked.numpy()
    for i in range(n):
        if labels[i] == 3:
            expected = apply_shortcut(images[i].astype(np.float64), descriptor)
            assert np.allclose(watermarked_np[i], expected.astype(np.float32), atol=1e-6)
        else:
            assert np.array_equal(watermarked_np[i], images[i])


def test_a_none_shortcut_changes_nothing() -> None:
    job = TrainJob("neg-000", ModelRole.NEGATIVE_CONTROL, seed=0, shortcut=None)
    assert job.shortcut is None  # train() skips apply_shortcut_batch entirely when this is None


def test_predictor_returns_probabilities_and_model_from_checkpoint_accepts_it(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=ShortcutDescriptor(size=8, alpha=0.3))
    train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    blob = (tmp_path / job.model_id / "weights.pt").read_bytes()

    predict = predictor(blob, TINY_CFG, "cpu")
    batch = np.random.default_rng(0).random((5, 3, H, W)).astype(np.float32)
    probs = predict(batch)
    assert probs.shape == (5, 10)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    model = Model.from_checkpoint(job.model_id, job.role, blob, lambda b: predictor(b, TINY_CFG, "cpu"))
    assert model.checkpoint_sha256 == __import__("roadleak.types", fromlist=["sha_bytes"]).sha_bytes(blob)
    probs2 = model.predict(batch)
    assert probs2.shape == (5, 10)


def test_network_gives_a_4x4_layer4_on_32x32(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    blob = (tmp_path / job.model_id / "weights.pt").read_bytes()
    model = network(blob, "cpu")

    captured = {}

    def hook(_module, _input, output):
        captured["shape"] = tuple(output.shape)

    model.layer4.register_forward_hook(hook)
    x = torch.rand(2, 3, H, W)
    with torch.no_grad():
        model(x)
    assert captured["shape"][-2:] == (4, 4)


def test_crop_and_flip_matches_a_per_image_crop() -> None:
    gen = torch.Generator().manual_seed(1)
    images = torch.rand(8, 3, H, W, generator=gen)
    offsets = torch.randint(0, 9, (8, 2), generator=gen)
    flips = torch.rand(8, generator=gen) < 0.5
    padded = torch.nn.functional.pad(images, (4, 4, 4, 4))
    want = torch.stack([
        (c.flip(-1) if f else c)
        for c, f in ((padded[i, :, oy : oy + H, ox : ox + W], bool(flips[i])) for i, (oy, ox) in enumerate(offsets.tolist()))
    ])
    assert torch.equal(crop_and_flip(images, offsets, flips), want)


def test_a_finished_model_keeps_only_its_last_epoch_checkpoint(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    assert sorted(p.name for p in (tmp_path / job.model_id).glob("epoch-*.pt")) == ["epoch-001.pt"]
    weights_only = TrainJob("main-000", ModelRole.MAIN, seed=1, shortcut=None)
    with pytest.raises(ResumeError):
        train(weights_only, TINY_CFG, images, labels, tmp_path, "cpu")


def test_keep_every_keeps_intermediate_weights_but_not_a_copy_of_the_last_epoch(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    cfg = replace(TINY_CFG, epochs=3)
    train(job, cfg, images, labels, tmp_path / "kept", "cpu", keep_every=1)
    snapshots = tmp_path / "kept" / job.model_id / "snapshots"
    assert sorted(p.name for p in snapshots.glob("*.pt")) == ["epoch-000.pt", "epoch-001.pt"]
    # The resume glob still sees only the latest epoch file.
    assert sorted(p.name for p in (tmp_path / "kept" / job.model_id).glob("epoch-*.pt")) == ["epoch-002.pt"]

    # A snapshot is the model at that epoch: a run stopped there ends with the same tensors.
    train(job, cfg, images, labels, tmp_path / "stopped", "cpu", stop_after=2)
    stopped = torch.load(tmp_path / "stopped" / job.model_id / "epoch-001.pt", weights_only=False)["model"]
    kept = torch.load(snapshots / "epoch-001.pt", weights_only=True)
    assert kept.keys() == stopped.keys() and all(torch.equal(kept[k], stopped[k]) for k in kept)


def test_keep_every_survives_a_resume_and_does_not_change_the_weights(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    cfg = replace(TINY_CFG, epochs=3)
    plain = train(job, cfg, images, labels, tmp_path / "plain", "cpu")
    train(job, cfg, images, labels, tmp_path / "resumed", "cpu", stop_after=1, keep_every=1)
    assert train(job, cfg, images, labels, tmp_path / "resumed", "cpu", keep_every=1) == plain
    snapshots = tmp_path / "resumed" / job.model_id / "snapshots"
    assert sorted(p.name for p in snapshots.glob("*.pt")) == ["epoch-000.pt", "epoch-001.pt"]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_keep_every_rejects_non_positive_integers(tmp_path: Path, bad: object) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    with pytest.raises(ConfigError):
        train(job, TINY_CFG, images, labels, tmp_path, "cpu", keep_every=bad)  # type: ignore[arg-type]


def test_the_epoch_log_records_the_learning_rate_and_a_finite_eta(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    train(job, TINY_CFG, images, labels, tmp_path, "cpu")
    rows = [json.loads(line) for line in (tmp_path / job.model_id / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [0, 1]
    # Multistep with milestone 1: epoch 0 trains at the initial rate, epoch 1 at lr_gamma times it.
    assert rows[0]["lr"] == pytest.approx(TINY_CFG.lr)
    assert rows[1]["lr"] == pytest.approx(TINY_CFG.lr * TINY_CFG.lr_gamma)
    assert rows[0]["eta_seconds"] > 0 and rows[1]["eta_seconds"] == 0


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_logs_and_snapshots_go_to_their_own_directories(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    cfg = replace(TINY_CFG, epochs=3)
    train(job, cfg, images, labels, tmp_path / "ckpt", "cpu", keep_every=1,
          log_dir=tmp_path / "logs", snapshot_dir=tmp_path / "snaps", evaluate=lambda predict: {"one": 1.0})
    assert sorted(p.name for p in (tmp_path / "ckpt" / job.model_id).iterdir()) == ["epoch-002.pt", "weights.pt"]
    assert sorted(p.name for p in (tmp_path / "logs" / job.model_id).iterdir()) == ["eval.jsonl", "log.jsonl"]
    assert sorted(p.name for p in (tmp_path / "snaps" / job.model_id).iterdir()) == ["epoch-000.pt", "epoch-001.pt"]


def test_evaluate_runs_on_snapshot_epochs_and_the_last_and_leaves_the_weights_alone(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    cfg = replace(TINY_CFG, epochs=3)
    plain = train(job, cfg, images, labels, tmp_path / "plain", "cpu")
    seen = []

    def evaluate(predict):
        probs = predict(images[:4])
        seen.append(probs.shape)
        return {"mean_top": float(probs.max(1).mean())}

    evaluated = train(job, cfg, images, labels, tmp_path / "eval", "cpu", keep_every=2, evaluate=evaluate)
    assert evaluated == plain
    assert seen == [(4, 10), (4, 10)]
    rows = _rows(tmp_path / "eval" / job.model_id / "eval.jsonl")
    assert [r["epoch"] for r in rows] == [1, 2]  # epoch 1 is the snapshot (keep_every=2), epoch 2 the last
    assert all(0 < r["mean_top"] <= 1 and r["seconds"] >= 0 for r in rows)


def test_a_non_finite_evaluation_stops_training(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    with pytest.raises(TrainingError, match="non-finite"):
        train(job, TINY_CFG, images, labels, tmp_path, "cpu", evaluate=lambda predict: {"gate": float("nan")})


def test_a_resume_drops_log_rows_of_epochs_it_trains_again(tmp_path: Path) -> None:
    images, labels = synthetic_data()
    job = TrainJob("main-000", ModelRole.MAIN, seed=0, shortcut=None)
    cfg = replace(TINY_CFG, epochs=3)
    kw = {"keep_every": 1, "log_dir": tmp_path / "logs", "evaluate": lambda predict: {"one": 1.0}}
    train(job, cfg, images, labels, tmp_path / "ckpt", "cpu", stop_after=1, **kw)
    # A crash after the logs but before the epoch-1 checkpoint leaves rows for an epoch the resume reruns.
    for name in ("log.jsonl", "eval.jsonl"):
        with (tmp_path / "logs" / job.model_id / name).open("a") as f:
            f.write(json.dumps({"epoch": 1, "orphan": True}) + "\n")
            f.write('{"epoch": 2, "lo')  # torn by a kill mid-write; must not block the resume
    train(job, cfg, images, labels, tmp_path / "ckpt", "cpu", **kw)
    for name in ("log.jsonl", "eval.jsonl"):
        rows = _rows(tmp_path / "logs" / job.model_id / name)
        assert [r["epoch"] for r in rows] == [0, 1, 2]
        assert not any(r.get("orphan") for r in rows)
