"""P3 (#81 A2): placebo components inserted directly on the shortcut square, no NLI, sized to the real shortcut.

For each model of one run and each photo, the input is clean + r * D_kind on the shortcut square, where D_kind is the
placebo patch minus the clean image (orth: its part orthogonal to the real delta) and r = ||delta|| / ||D_kind||, so
every component has the real shortcut component's L2 size. No erased region, no NLI, no leaked part: this measures
what the model does with the component itself (the A1 criterion "the model does not respond to it").

Usage: p3_direct.py <run clone> <run> <data dir> <checkpoints dir> <out.npz> [device]
Outputs per (model, population, condition, photo): target-class probability and penultimate features' cosine to the
real shortcut's feature change.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

repo, run_name, data_dir, ckpt_dir, out_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
device = sys.argv[6] if len(sys.argv) > 6 else ("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, str(repo))
import run_step7  # noqa: E402,F401  (loads the sealed step7 package the run used)

from roadleak import data, paths  # noqa: E402
from roadleak.steps import step4_models  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.training import TrainConfig, _normalize, network  # noqa: E402
from roadleak.types import apply_shortcut, load_image_pairs, shortcut_slices  # noqa: E402

imp = sys.modules["roadleak.steps.step7.imputations"]
run = registered_run(repo, run_name)
v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
d = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
cfg = TrainConfig.from_prereg(v1)
if len(sys.argv) > 7:  # full-gun: the ext-alpha03 clone's data and code, the full-gun alpha
    import dataclasses
    d = dataclasses.replace(d, alpha=float(sys.argv[7]))
target = int(v1["target_class"])
args = step4_models.RunArgs(str(repo), run_name, "", data_dir, "cpu")
SPLIT = os.environ.get("P3_SPLIT", "test")  # "validation": the target-class validation photos (selection data)
_records = {k: v for k, v in step4_models._load_splits(args, run, v1)[SPLIT].records().items() if v[0] == target}
pairs = load_image_pairs(_records, run.dataset_manifest(), d)
print(f"{run_name}: {d}; {len(pairs)} target photos ({SPLIT}); device {device}", flush=True)

# Non-target sample: 1000 test photos of other classes, seed 0 (does the component turn them into the target?).
_, _, test_images, test_labels = data.load_cifar10(data_dir)
rng = np.random.default_rng(0)
other = np.flatnonzero(np.asarray(test_labels) != target)
other = np.sort(rng.choice(other, 1000, replace=False))
other_clean = data.to_float64(test_images[other])

SOLIDS = {"green": (0, 255, 0), "blue": (0, 0, 255), "red": (255, 0, 0), "yellow": (255, 255, 0),
          "cyan": (0, 255, 255), "white": (255, 255, 255), "black": (0.5, 0.5, 0.5)}
KINDS = ("orth", "gray", "mean", *SOLIDS, "noise")


class _P:  # the fields placebo_image reads
    def __init__(self, clean):
        self.clean, self.descriptor = clean, d


def components(clean: np.ndarray, pid: int, s: float = 0.0, t: float = 1.0) -> dict[str, np.ndarray]:
    """kind -> input image. Baseline 'clean' is clean + s*delta (s=0: the clean image; s>0: a weaker shortcut, where
    the model's target probability is in the middle and can move both ways). 'real' adds t*delta on top, every other
    kind adds its component sized to ||t*delta||."""
    c, h, w = clean.shape
    rows, cols = shortcut_slices(d, h, w)
    delta = apply_shortcut(clean, d) - clean
    size = t * float(np.linalg.norm(delta))
    base = clean + s * delta
    out = {"clean": base, "real": base + t * delta}
    p = _P(clean)
    for kind in KINDS:  # each component is defined on the clean photo, as Step 7's placebo image minus clean
        if kind in SOLIDS:
            patch = np.broadcast_to(np.asarray(SOLIDS[kind], float).reshape(c, 1, 1) / 255.0, (c, d.size, d.size))
            comp = np.zeros_like(clean)
            comp[:, rows, cols] = d.alpha * (patch - clean[:, rows, cols])
        elif kind == "noise":
            g = np.random.default_rng([7, pid]).standard_normal((c, d.size, d.size))
            comp = np.zeros_like(clean)
            comp[:, rows, cols] = g
        else:
            comp = imp.placebo_image(p, kind) - clean
            if kind == "orth":
                comp = comp - (float(np.vdot(comp, delta)) / float(np.vdot(delta, delta))) * delta
        n = float(np.linalg.norm(comp))
        out[kind] = base + (size / n) * comp if n > 0 and size > 0 else base
    return out


def build(images: list[np.ndarray], ids: list[int], s: float = 0.0, t: float = 1.0):
    conds = ["clean", "real", *KINDS]
    arr = {k: [] for k in conds}
    pix_cos = {k: [] for k in KINDS}
    for clean, pid in zip(images, ids):
        comp = components(clean, pid, s, t)
        delta = (comp["real"] - comp["clean"]).ravel()
        for k in conds:
            arr[k].append(comp[k])
        for k in KINDS:
            x = (comp[k] - comp["clean"]).ravel()
            den = np.linalg.norm(x) * np.linalg.norm(delta)
            pix_cos[k].append(float(x @ delta / den) if den > 0 else np.nan)
    return conds, {k: np.stack(v) for k, v in arr.items()}, {k: np.asarray(v) for k, v in pix_cos.items()}


model_ids = sorted(p.name for p in ckpt_dir.iterdir() if (p / "weights.pt").exists() and not p.name.startswith("pilot"))
print("models", model_ids, flush=True)

# The weaker shortcut strength s where the main models' mean target probability is nearest 0.5 (pooled over models
# and target photos), from a grid; the 'mid' population starts there and adds t = 0.25 of the shortcut component.
S_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
T_MID = 0.25
_clean = np.stack([p.clean for p in pairs])
_delta = np.stack([p.shortcut - p.clean for p in pairs])
_curve = np.zeros(len(S_GRID))
_mains = [m for m in model_ids if m.startswith("main")]
for mid in _mains:
    net = network((ckpt_dir / mid / "weights.pt").read_bytes(), device)
    for i, s in enumerate(S_GRID):
        x = torch.from_numpy((_clean + s * _delta).astype(np.float32)).to(device)
        with torch.no_grad():
            _curve[i] += torch.softmax(net(_normalize(x, cfg)), 1)[:, target].mean().item() / len(_mains)
S_MID = float(S_GRID[int(np.argmin(np.abs(_curve - 0.5)))])
print("main mean p(target) over s:", " ".join(f"{s:.2f}:{c:.3f}" for s, c in zip(S_GRID, _curve)), "-> s_mid", S_MID, flush=True)

populations = {
    "target": build([p.clean for p in pairs], [p.id for p in pairs]),
    "other": build(list(other_clean), [int(i) for i in other]),
    "mid": build([p.clean for p in pairs], [p.id for p in pairs], S_MID, T_MID),
}


feats = {}


def forward(net, x: np.ndarray):
    probs, fs = [], []
    for i in range(0, len(x), 500):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 500], dtype=np.float32)).to(device)
        with torch.no_grad():
            logits = net(_normalize(xb, cfg))
        probs.append(torch.softmax(logits, 1)[:, target].cpu().numpy())
        fs.append(feats["f"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(fs)


results = {}
t0 = time.time()
for mid in model_ids:
    net = network((ckpt_dir / mid / "weights.pt").read_bytes(), device)
    net.fc.register_forward_hook(lambda m, inp, out: feats.__setitem__("f", inp[0].detach()))
    for pop, (conds, arrays, pix_cos) in populations.items():
        prob, feat = {}, {}
        for k in conds:
            prob[k], feat[k] = forward(net, arrays[k])
        df_real = feat["real"] - feat["clean"]
        for k in conds:
            results[f"{mid}|{pop}|{k}|p"] = prob[k]
            if k in ("clean", "real"):
                continue
            df = feat[k] - feat["clean"]
            num = (df * df_real).sum(1)
            den = np.linalg.norm(df, axis=1) * np.linalg.norm(df_real, axis=1)
            results[f"{mid}|{pop}|{k}|dfeat_cos"] = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
            fr, fk = feat["real"], feat[k]
            results[f"{mid}|{pop}|{k}|feat_cos"] = (fr * fk).sum(1) / (np.linalg.norm(fr, axis=1) * np.linalg.norm(fk, axis=1))
        if mid == model_ids[0]:
            for k, v in pix_cos.items():
                results[f"_|{pop}|{k}|pix_cos"] = v
    print(f"{mid} done {time.time() - t0:.0f}s; target real dp {np.mean(results[f'{mid}|target|real|p'] - results[f'{mid}|target|clean|p']):+.3f}", flush=True)

out_path.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_path, run=out_path.stem, kinds=np.array(KINDS), models=np.array(model_ids), s_mid=S_MID,
                    t_mid=T_MID, s_grid=S_GRID, s_curve=_curve, alpha=d.alpha,
                    target_ids=np.array([p.id for p in pairs]), other_ids=other, **results)
print("wrote", out_path, flush=True)
