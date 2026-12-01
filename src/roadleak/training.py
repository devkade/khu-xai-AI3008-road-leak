"""Training toolkit: config, jobs, the CIFAR ResNet-18 variant, and a resumable per-epoch training loop.

This module knows nothing about Step 4 (`roadleak.steps.step4_models` assembles jobs from the prereg and drives
this toolkit) or the lock. It is pure PyTorch plus the numbers docs/experiment.md 5절 fixes.

Resume contract. `train` checkpoints after every epoch (`checkpoint_dir/<model_id>/epoch-<NNN>.pt`: model,
optimizer, scheduler, and the job/config it was called with) and writes `weights.pt` only once all epochs finish.
A call that finds `weights.pt` already there returns its sha256 without touching the network: training is
idempotent. A call that finds an epoch file but no `weights.pt` resumes from it, after checking the epoch file's
job and config against the arguments; a mismatch is refused rather than silently retrained on the wrong settings.
Resume needs no extra RNG state of its own: the per-epoch shuffle, crop offsets and flips are a pure function of
(seed, epoch) via `epoch_generator`, so an interrupted-and-resumed run ends at the same weights as an uninterrupted
one.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from roadleak.types import (
    ModelRole,
    ShortcutDescriptor,
    sha_bytes,
    shortcut_pattern,
    shortcut_slices,
)

Predictor = Callable[[np.ndarray], np.ndarray]  # (B,3,H,W) float32 pixel-space [0,1] -> probabilities (B,10)

PAD = 4  # zero-pad before the random 32x32 crop (docs/experiment.md 5절 lists only "crop and flip", not the pad)


class TrainingError(RuntimeError):
    pass


class ConfigError(TrainingError):
    pass


class ResumeError(TrainingError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    """Everything `train` needs besides the job: optimizer, schedule and normalization, from the prereg.

    Built only by `from_prereg`, which refuses an optimizer or schedule this toolkit does not implement instead of
    silently falling back to a default (docs/experiment.md 5절: "SGD(momentum 0.9) ... lr ×0.1 after epoch 25", the
    ROAD paper's appendix C.1 schedule, and only that).
    """

    optimizer: str
    momentum: float
    lr: float
    schedule: str
    lr_milestones: tuple[int, ...]
    lr_gamma: float
    weight_decay: float
    batch_size: int
    epochs: int
    watermark_after_augmentation: bool
    norm_mean: tuple[float, float, float]
    norm_std: tuple[float, float, float]
    target_class: int
    # Share of target-class training images that carry the watermark (docs/followup-runs.md, E4). 1.0 is pc=100%,
    # the main condition; it is left out of `as_dict` so pc=100% records and checkpoints stay as they were.
    pc: float = 1.0

    @classmethod
    def from_prereg(cls, prereg) -> TrainConfig:
        t = prereg["training"]
        if t["optimizer"] != "sgd":
            raise ConfigError(f"unknown optimizer {t['optimizer']!r}; this toolkit implements 'sgd' only")
        if t["schedule"] != "multistep":
            raise ConfigError(f"unknown schedule {t['schedule']!r}; this toolkit implements 'multistep' only")
        milestones = tuple(int(m) for m in t["lr_milestones"])
        if list(milestones) != sorted(set(milestones)) or not all(0 < m < int(t["epochs"]) for m in milestones):
            raise ConfigError(
                f"lr_milestones {list(milestones)} must be increasing epochs strictly between 0 and {t['epochs']}"
            )
        if not bool(t["watermark_after_augmentation"]):
            raise ConfigError(
                "training.watermark_after_augmentation is false; this toolkit always watermarks after crop and "
                "flip and has no other order to run"
            )
        norm = prereg["normalization"]
        return cls(
            optimizer=str(t["optimizer"]),
            momentum=float(t["momentum"]),
            lr=float(t["lr"]),
            schedule=str(t["schedule"]),
            lr_milestones=milestones,
            lr_gamma=float(t["lr_gamma"]),
            weight_decay=float(t["weight_decay"]),
            batch_size=int(t["batch_size"]),
            epochs=int(t["epochs"]),
            watermark_after_augmentation=True,
            norm_mean=tuple(float(x) for x in norm["mean"]),
            norm_std=tuple(float(x) for x in norm["std"]),
            target_class=int(prereg["target_class"]),
            pc=float(prereg["pc"]),
        )

    def as_dict(self) -> dict[str, Any]:
        """The record stored in every epoch checkpoint and compared against on resume."""
        return {
            "optimizer": self.optimizer,
            "momentum": self.momentum,
            "lr": self.lr,
            "schedule": self.schedule,
            "lr_milestones": list(self.lr_milestones),
            "lr_gamma": self.lr_gamma,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "watermark_after_augmentation": self.watermark_after_augmentation,
            "norm_mean": list(self.norm_mean),
            "norm_std": list(self.norm_std),
            "target_class": self.target_class,
        } | ({"pc": self.pc} if self.pc != 1.0 else {})


@dataclass(frozen=True)
class TrainJob:
    """One checkpoint to produce. `shortcut` is None for a negative control (pc=0%, no watermark in training)."""

    model_id: str
    role: ModelRole
    seed: int
    shortcut: ShortcutDescriptor | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "role": self.role.value,
            "seed": self.seed,
            "shortcut": self.shortcut.as_json() if self.shortcut is not None else None,
        }


def resnet18_cifar() -> nn.Module:
    """torchvision resnet18(num_classes=10) with the CIFAR stem: 3x3 stride-1 conv1, no maxpool.

    The original 7x7-stride-2-stem-plus-maxpool shrinks a 32x32 input to a 1x1 layer4, which degenerates Grad-CAM;
    this variant keeps layer4 at 4x4 (docs/experiment.md 5절).
    """
    from torchvision.models import resnet18

    model = resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def epoch_generator(seed: int, epoch: int) -> torch.Generator:
    """A CPU `torch.Generator` seeded deterministically from (seed, epoch), nothing else.

    So the shuffle permutation, crop offsets and flips for one epoch are a pure function of (seed, epoch), and
    resuming mid-training needs no saved RNG state: replaying `epoch_generator(seed, k)` for the next epoch gives
    exactly what an uninterrupted run would have drawn.
    """
    derived = int.from_bytes(hashlib.sha256(f"roadleak-train:{seed}:{epoch}".encode()).digest()[:8], "big")
    gen = torch.Generator()
    gen.manual_seed(derived)
    return gen


def draw_epoch_augmentation(n: int, gen: torch.Generator, *, pad: int = PAD) -> dict[str, torch.Tensor]:
    """The shuffle permutation, crop offsets ([0, 2*pad]) and flip flags for one epoch, drawn in a fixed order."""
    perm = torch.randperm(n, generator=gen)
    offsets = torch.randint(0, 2 * pad + 1, (n, 2), generator=gen)
    flips = torch.rand(n, generator=gen) < 0.5
    return {"perm": perm, "offsets": offsets, "flips": flips}


def crop_and_flip(images: torch.Tensor, offsets: torch.Tensor, flips: torch.Tensor, *, pad: int = PAD) -> torch.Tensor:
    """Zero-pad `pad` on every side, then crop H x W at `offsets` and flip the rows `flips` marks.

    `offsets[i] == (pad, pad)` recovers the original image exactly: the pad-then-crop is a no-op at that offset,
    which is how the training-side watermark is checked against `types.apply_shortcut` (no augmentation applied).
    """
    n, _c, h, w = images.shape
    padded = F.pad(images, (pad, pad, pad, pad))
    offsets, flips = offsets.to(images.device), flips.to(images.device)
    rows = offsets[:, 0:1] + torch.arange(h, device=images.device)
    cols = offsets[:, 1:2] + torch.arange(w, device=images.device)
    cols = torch.where(flips[:, None], cols.flip(1), cols)
    batch = torch.arange(n, device=images.device)[:, None, None]
    return padded[batch, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()


def _pixel_lens_batch(images: torch.Tensor, kernel) -> torch.Tensor:
    """`types.pixel_lens_image` for a batch: per-channel cross-correlation, zero padding, each image divided by its
    own global maximum."""
    k = torch.as_tensor(np.asarray(kernel, dtype=np.float64), device=images.device).to(images.dtype)
    c = images.shape[1]
    weights = k[None, None].repeat(c, 1, 1, 1)
    filtered = F.conv2d(images, weights, padding=k.shape[0] // 2, groups=c)
    top = filtered.amax(dim=(1, 2, 3), keepdim=True)
    return filtered / torch.where(top > 0, top, torch.ones_like(top))


PC_SEED = 0  # fixes which target-class training images carry the watermark when pc < 1 (docs/followup-runs.md, E4)


def pc_marked(labels: np.ndarray, target_class: int, pc: float) -> np.ndarray:
    """Boolean per training row: the round(pc * n_target) target-class rows that carry the watermark.

    The same rows in every epoch and for every model (seed `PC_SEED`), so pc is a property of the data, not of the run
    or the training seed. Other-class rows are never marked.
    """
    if not 0.0 < pc <= 1.0:
        raise ConfigError(f"pc must be in (0, 1], got {pc}")
    target = np.flatnonzero(np.asarray(labels) == target_class)
    chosen = np.random.default_rng(PC_SEED).permutation(target)[: round(pc * len(target))]
    out = np.zeros(len(labels), dtype=bool)
    out[chosen] = True
    return out


def apply_shortcut_batch(
    images: torch.Tensor, labels: torch.Tensor, target_class: int, descriptor: ShortcutDescriptor,
    marked: torch.Tensor | None = None,
) -> torch.Tensor:
    """The training-side watermark: `types.apply_shortcut`'s formula, applied only to target-class rows.

    `(1 - alpha) * x + alpha * pattern` (`types.shortcut_pattern`) on the configured `size` x `size` square. Rows whose label is not
    `target_class` are returned unchanged (pc=100%: the watermark is in every target-class training image and in
    no other class's, docs/experiment.md 5절).
    """
    mask = labels == target_class
    if marked is not None:  # pc < 100%: only the target-class rows `pc_marked` chose carry the watermark
        mask = mask & marked
    if not bool(mask.any()):
        return images
    out = images.clone()
    rows, cols = shortcut_slices(descriptor, images.shape[-2], images.shape[-1])
    region = out[mask][:, :, rows, cols]
    if descriptor.pattern == "pixel_lens":
        color = _pixel_lens_batch(out[mask], descriptor.kernel or ())[:, :, rows, cols]
    else:
        pattern = shortcut_pattern(descriptor, images.shape[1])
        color = torch.as_tensor(pattern, device=images.device).to(images.dtype).unsqueeze(0) / 255.0
    out[mask, :, rows, cols] = (1.0 - descriptor.alpha) * region + descriptor.alpha * color
    return out


def _normalize(images: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    mean = torch.tensor(cfg.norm_mean, dtype=images.dtype, device=images.device).view(1, -1, 1, 1)
    std = torch.tensor(cfg.norm_std, dtype=images.dtype, device=images.device).view(1, -1, 1, 1)
    return (images - mean) / std


class _Deterministic:
    """Deterministic-algorithm mode for the body of `train` only; every flag is restored on exit."""

    def __enter__(self) -> _Deterministic:  # noqa: PYI034 - this class is never subclassed
        self._use_det = torch.are_deterministic_algorithms_enabled()
        self._benchmark = torch.backends.cudnn.benchmark
        self._cudnn_det = torch.backends.cudnn.deterministic
        self._had_cublas = "CUBLAS_WORKSPACE_CONFIG" in os.environ
        self._cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if not self._had_cublas:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        return self

    def __exit__(self, *exc: object) -> None:
        torch.use_deterministic_algorithms(self._use_det)
        torch.backends.cudnn.benchmark = self._benchmark
        torch.backends.cudnn.deterministic = self._cudnn_det
        if self._had_cublas:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = self._cublas  # type: ignore[assignment]
        else:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def _latest_epoch_file(model_dir: Path) -> Path | None:
    files = sorted(model_dir.glob("epoch-*.pt"))
    return files[-1] if files else None


def _check_resume(model_dir: Path, job: dict, config: dict, model_id: str, *, map_location="cpu") -> dict:
    latest = _latest_epoch_file(model_dir)
    if latest is None:
        raise ResumeError(f"{model_id}: weights.pt exists but no epoch checkpoint records how it was trained")
    ckpt = torch.load(latest, map_location=map_location, weights_only=False)
    if ckpt["job"] != job:
        raise ResumeError(f"{model_id}: checkpoint job {ckpt['job']} does not match the given job {job}")
    if ckpt["config"] != config:
        raise ResumeError(f"{model_id}: checkpoint config does not match the given config")
    return ckpt


def trained_weights(job: TrainJob, cfg: TrainConfig, checkpoint_dir: str | Path) -> bytes:
    """The finished `weights.pt` of `job`, refused unless its last epoch checkpoint records this job and config and
    holds the same tensors.

    So a checkpoint trained under another shortcut, seed or schedule, or a weights file copied from another job, cannot
    be gated or scored under this job's name.
    """
    model_dir = Path(checkpoint_dir) / job.model_id
    weights_path = model_dir / "weights.pt"
    if not weights_path.exists():
        raise ResumeError(f"{job.model_id}: no weights.pt under {checkpoint_dir}; the job has not finished")
    ckpt = _check_resume(model_dir, job.as_dict(), cfg.as_dict(), job.model_id)
    if ckpt["epoch"] != cfg.epochs - 1:
        raise ResumeError(f"{job.model_id}: the last epoch checkpoint is epoch {ckpt['epoch']}, not {cfg.epochs - 1}")
    blob = weights_path.read_bytes()
    weights = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    recorded = ckpt["model"]
    if weights.keys() != recorded.keys() or any(not torch.equal(weights[k], recorded[k]) for k in weights):
        raise ResumeError(f"{job.model_id}: weights.pt is not the model its last epoch checkpoint recorded")
    return blob


def _write_epoch_checkpoint(
    model_dir: Path, epoch: int, model: nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler, job: dict[str, Any], config: dict[str, Any],
) -> None:
    path = model_dir / f"epoch-{epoch:03d}.pt"
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "job": job,
            "config": config,
        },
        tmp,
    )
    os.replace(tmp, path)
    for older in model_dir.glob("epoch-*.pt"):
        if older != path:
            older.unlink()  # one epoch file (~2x the weights with momentum) is enough to resume; 19 models x 15 would not fit


def _write_snapshot(snapshot_dir: Path, epoch: int, model: nn.Module) -> None:
    """Weights only, kept for later analysis of intermediate models (e.g. when the watermark is learned).

    Never in the checkpoint directory itself, so the `epoch-*.pt` resume glob and its pruning never see it. Written
    before the epoch checkpoint: a crash in between reruns the epoch, which rewrites the same bytes (training is
    deterministic).
    """
    path = snapshot_dir / f"epoch-{epoch:03d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(_state_dict_bytes(model))
    os.replace(tmp, path)


def _append_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def _trim_log(path: Path, start_epoch: int) -> None:
    """Drop rows of epochs that will be trained again, so a resume never leaves a duplicated or orphaned row.

    Logs are written before the epoch checkpoint; a crash in between leaves a row for an epoch the resume reruns. A
    kill mid-write (SIGKILL, OOM, node or disk failure) can also leave a torn last line: it is dropped too, since its
    epoch never reached a checkpoint and runs again.
    """
    if not path.exists():
        return
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # torn while being written; that epoch trains again
        if row["epoch"] < start_epoch:
            rows.append(line)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in rows))
    os.replace(tmp, path)


def _live_predictor(model: nn.Module, cfg: TrainConfig, device: torch.device) -> Predictor:
    def predict(batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(_normalize(x, cfg)), dim=1)
        return probs.cpu().numpy().astype(np.float32)

    return predict


def _state_dict_bytes(model: nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def train(
    job: TrainJob,
    cfg: TrainConfig,
    images: np.ndarray,
    labels: np.ndarray,
    checkpoint_dir: str | Path,
    device: str | torch.device,
    *,
    stop_after: int | None = None,
    keep_every: int | None = None,
    log_dir: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    evaluate: Callable[[Predictor], dict[str, float]] | None = None,
) -> str | None:
    """Train `job` to `cfg.epochs` epochs, resuming from the latest checkpoint if one exists.

    `images` is the train split, pixel-space float32 or float64 in [0,1], (N,3,H,W); `labels` is int64, same N.
    Order per batch: crop+flip, watermark on target-class rows (if `job.shortcut`), normalize, network.

    Returns the sha256 of `weights.pt`'s bytes once all epochs finish, or `None` if `stop_after` cut the run short
    (a test-only hook, mirroring `run_step7.py`'s `stop_after`: the next call with no `stop_after` resumes and
    finishes). If `weights.pt` already exists, returns its sha256 immediately without retraining.

    `keep_every` (prereg `checkpoint_keep_every`) also keeps the weights after every `keep_every`-th epoch in
    `snapshots/epoch-<NNN>.pt` (NNN is the 0-based epoch, so 5 keeps epochs 004, 009, ...). The last epoch is not
    duplicated there: `weights.pt` is that model. It is not part of `cfg`, so changing it never blocks a resume.

    `log_dir` and `snapshot_dir` are roots kept apart from `checkpoint_dir`: the per-epoch log goes to
    `<log_dir>/<model_id>/log.jsonl` and snapshots to `<snapshot_dir>/<model_id>/`. Left out, they fall back to
    `<checkpoint_dir>/<model_id>/` and its `snapshots/` (tests and one-off audits).

    `evaluate` takes a predictor over the live model (pixel-space float32 in, probabilities out) and returns named
    finite numbers, e.g. validation accuracy and the gate. It runs on the snapshot epochs and the last epoch, so
    every value in `<log_dir>/<model_id>/eval.jsonl` belongs to a model that is kept. It is a callback because this
    toolkit knows nothing about Steps; Step 4 builds it.
    """
    if keep_every is not None and (isinstance(keep_every, bool) or not isinstance(keep_every, int) or keep_every < 1):
        raise ConfigError(f"keep_every must be a positive integer or None, got {keep_every!r}")
    model_dir = Path(checkpoint_dir) / job.model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    records = Path(log_dir) / job.model_id if log_dir is not None else model_dir
    snapshots = Path(snapshot_dir) / job.model_id if snapshot_dir is not None else model_dir / "snapshots"
    weights_path = model_dir / "weights.pt"
    job_dict, cfg_dict = job.as_dict(), cfg.as_dict()
    if weights_path.exists():
        return sha_bytes(trained_weights(job, cfg, checkpoint_dir))

    device = torch.device(device)

    with _Deterministic():
        torch.manual_seed(job.seed)
        model = resnet18_cifar().to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(cfg.lr_milestones),
                                                         gamma=cfg.lr_gamma)

        start_epoch = 0
        latest = _latest_epoch_file(model_dir)
        if latest is not None:
            ckpt = _check_resume(model_dir, job_dict, cfg_dict, job.model_id, map_location=device)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1

        images_t = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).to(device)
        labels_t = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)).to(device)
        n = images_t.shape[0]
        marked_t = None if cfg.pc == 1.0 else torch.from_numpy(pc_marked(labels, cfg.target_class, cfg.pc)).to(device)
        log_path, eval_path = records / "log.jsonl", records / "eval.jsonl"
        _trim_log(log_path, start_epoch)
        _trim_log(eval_path, start_epoch)
        epoch_seconds: list[float] = []

        for epoch in range(start_epoch, cfg.epochs):
            if stop_after is not None and epoch >= stop_after:
                return None
            draw = draw_epoch_augmentation(n, epoch_generator(job.seed, epoch))
            perm, offsets, flips = draw["perm"], draw["offsets"], draw["flips"]

            model.train()
            t0 = time.monotonic()
            lr = float(optimizer.param_groups[0]["lr"])  # the rate this epoch trains at, before scheduler.step()
            total_loss, total_correct = 0.0, 0
            for start in range(0, n, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                batch_images = crop_and_flip(images_t[idx], offsets[idx], flips[idx])
                batch_labels = labels_t[idx]
                if job.shortcut is not None:
                    batch_images = apply_shortcut_batch(batch_images, batch_labels, cfg.target_class, job.shortcut,
                                                        None if marked_t is None else marked_t[idx])
                logits = model(_normalize(batch_images, cfg))
                loss = F.cross_entropy(logits, batch_labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * batch_labels.shape[0]
                total_correct += int((logits.detach().argmax(1) == batch_labels).sum())
            scheduler.step()

            seconds = time.monotonic() - t0
            epoch_seconds.append(seconds)
            last = epoch == cfg.epochs - 1
            kept = keep_every is not None and (epoch + 1) % keep_every == 0
            if kept and not last:
                _write_snapshot(snapshots, epoch, model)
            _append_log(
                log_path,
                {"epoch": epoch, "loss": total_loss / n, "accuracy": total_correct / n, "lr": lr, "seconds": seconds,
                 # mean epoch time of this call x epochs left; a progress estimate, not a measurement
                 "eta_seconds": float(np.mean(epoch_seconds)) * (cfg.epochs - 1 - epoch)},
            )
            if evaluate is not None and (kept or last):
                model.eval()
                t1 = time.monotonic()
                values = evaluate(_live_predictor(model, cfg, device))
                bad = {k: v for k, v in values.items() if not np.isfinite(v)}
                if bad:
                    raise TrainingError(f"{job.model_id} epoch {epoch}: evaluation returned non-finite values {bad}")
                _append_log(eval_path, {"epoch": epoch, **{k: float(v) for k, v in values.items()},
                                        "seconds": time.monotonic() - t1})
            # The checkpoint comes last: a crash before it reruns this epoch, and _trim_log drops its rows.
            _write_epoch_checkpoint(model_dir, epoch, model, optimizer, scheduler, job_dict, cfg_dict)

        model.eval()
        blob = _state_dict_bytes(model)
        tmp = weights_path.with_name(weights_path.name + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, weights_path)
        return sha_bytes(blob)


def network(blob: bytes, device: str | torch.device) -> nn.Module:
    """The eval-mode network for a checkpoint blob, normalized-space input. Used for attribution."""
    device = torch.device(device)
    state = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    model = resnet18_cifar().to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def predictor(blob: bytes, cfg: TrainConfig, device: str | torch.device) -> Predictor:
    """The `build` that `scoring.key.Model.from_checkpoint(id, role, blob, build)` wants.

    Takes numpy float32 (B,3,H,W) pixel-space [0,1] and returns numpy softmax probabilities (B,10), under
    `torch.no_grad()`.
    """
    return _live_predictor(network(blob, device), cfg, torch.device(device))
