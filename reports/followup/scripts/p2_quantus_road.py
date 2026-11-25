"""P2 (#81 C11): quantus.ROAD against our ROAD loop on the one input where quantus.ROAD runs.

quantus.ROAD fails on RGB and averages only its first batch (tests/test_env.py), so the comparison uses one-channel
(grayscale) CIFAR-10 test photos and a single batch holding every photo. Both sides get the same model, photos,
attribution maps and k grid. Our side is the scoring loop itself (`scoring.cells._score_cell` with the
counterfactual imputation, which on a pair whose shortcut image equals its clean image is plain ROAD).

sigma = 0 makes both sides deterministic, so their accuracies must agree photo by photo up to the float32/float64
cast. With sigma = 0.01 the two draw different noise (quantus from numpy's global RNG, ours from the stored seed), so
only the curves are compared.
Usage: p2_quantus_road.py <cifar dir> <out dir>
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import quantus
import torch
from captum.attr import Saliency
from torch import nn

from roadleak.imputation import CounterfactualImputation
from roadleak.scoring.cells import _score_cell
from roadleak.scoring.key import Model
from roadleak.types import _ISSUED, ImagePair, ModelRole, RoadSpec, ShortcutDescriptor, sha_array

cifar, out = Path(sys.argv[1]), Path(sys.argv[2])
torch.manual_seed(0)
LUMA = np.array([0.299, 0.587, 0.114])


def load(name):
    d = pickle.load(open(cifar / name, "rb"), encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0
    return np.tensordot(LUMA, x, axes=([0], [1]))[:, None], np.array(d[b"labels"])


xs, ys = zip(*(load(f"data_batch_{i}") for i in range(1, 6)), strict=True)
x_train, y_train = np.concatenate(xs), np.concatenate(ys)
x_test, y_test = load("test_batch")
net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
                    nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
xt, yt = torch.from_numpy(x_train.astype(np.float32)), torch.from_numpy(y_train)
for epoch in range(3):
    perm = torch.randperm(len(xt))
    for i in range(0, len(xt), 128):
        b = perm[i:i + 128]
        opt.zero_grad()
        nn.functional.cross_entropy(net(xt[b]), yt[b]).backward()
        opt.step()
net.eval()
pick = np.sort(np.random.default_rng(0).choice(len(x_test), 256, replace=False))
x, y = x_test[pick], y_test[pick]
with torch.no_grad():
    acc = (net(torch.from_numpy(x.astype(np.float32))).argmax(1).numpy() == y).mean()
print(f"one-channel CNN, 3 epochs: clean accuracy on the 256 photos {acc:.3f}", flush=True)

sal = Saliency(net).attribute(torch.from_numpy(x.astype(np.float32)), target=torch.from_numpy(y), abs=True)
maps = {"saliency": sal.numpy().astype(np.float64),
        "random": np.random.default_rng(1).random(x.shape)}
ks = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 99)


def predict(batch):
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(np.asarray(batch, np.float32))), 1).numpy()


model = Model("p2-cnn", ModelRole.MAIN, "0" * 64, predict)
desc = ShortcutDescriptor(size=12, alpha=0.5, color=(255, 0, 255), corner="br")
pairs = [ImagePair(int(i), int(lab), xi.copy(), xi.copy(), sha_array(xi), "p2", desc, _token=_ISSUED)
         for i, lab, xi in zip(pick, y, x, strict=True)]

from roadleak.scoring.key import AttributionMaps  # noqa: E402

result = {"n_photos": len(pick), "clean_accuracy": float(acc), "ks": list(ks), "by": {}}
for sigma in (0.0, 0.01):
    for name, a in maps.items():
        np.random.seed(0)
        q = quantus.ROAD(percentages=list(ks), noise=sigma, disable_warnings=True, display_progressbar=False)
        qs = q(model=net, x_batch=x.astype(np.float32), y_batch=y, a_batch=a.astype(np.float32), device="cpu",
               batch_size=len(x))
        rows = _score_cell(model, pairs, AttributionMaps(name, a.reshape(len(x), -1)), CounterfactualImputation(), 2,
                           RoadSpec(ks, sigma, 0, batch=len(x)), workers=1)
        ours = rows.groupby("k")["correct"].mean()
        diff = [float(ours[k] - qs[k]) for k in ks]
        key = f"sigma{sigma:g}_{name}"
        result["by"][key] = {"quantus": [float(qs[k]) for k in ks], "ours": [float(ours[k]) for k in ks],
                             "max_abs_diff": max(map(abs, diff)), "mean_diff": float(np.mean(diff))}
        print(f"{key}: max |ours - quantus| over k {max(map(abs, diff)):.4f}, mean {np.mean(diff):+.4f}; "
              f"mean accuracy ours {ours.mean():.4f} quantus {np.mean(list(qs.values())):.4f}", flush=True)
out.mkdir(parents=True, exist_ok=True)
(out / "p2_quantus_road.json").write_text(json.dumps(result, indent=1))
