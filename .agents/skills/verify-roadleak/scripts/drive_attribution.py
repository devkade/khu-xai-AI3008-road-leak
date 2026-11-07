"""Drive the attribution maps: the four Captum methods, the random control, IG completeness, and map hashing."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

from roadleak.attribution import methods
from roadleak.scoring.key import AttributionMaps


class Net(torch.nn.Module):
    """Small convolution net: Grad-CAM needs a conv layer, the rest need gradients."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.act = torch.nn.ReLU()
        self.fc = torch.nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(self.act(self.conv(x)).mean((2, 3)))


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("attribution", out)
    torch.manual_seed(0)
    net = Net()
    x = torch.rand(4, 3, 32, 32)
    target = torch.tensor([1, 2, 3, 4])

    maps = {}
    for method in methods.METHODS:
        kw = {"layer": net.conv} if method == "grad_cam" else {}
        a = methods.attribution_maps(net, x, target, method, **kw)
        again = methods.attribution_maps(net, x, target, method, **kw)
        maps[method] = a
        r.check(f"{method}: shape (N, H*W) and finite", a.shape == (4, 1024) and bool(np.isfinite(a).all()), str(a.shape))
        r.check(f"{method}: regenerating the maps gives the same array", bool(np.array_equal(a, again)))

    signed = methods.attribution_maps(net, x, target, "saliency", signed=True)
    r.check("signed maps keep the sign, the default sums absolute values",
            bool((signed.min() < 0) and (maps["saliency"].min() >= 0)), f"signed min {signed.min():.3f}")

    control = methods.random_ranking(4, 1024, seed=0)
    r.check("the random control is seeded", bool(np.array_equal(control, methods.random_ranking(4, 1024, seed=0))))
    r.check("the random control differs by seed", not np.array_equal(control, methods.random_ranking(4, 1024, seed=1)))

    gap = methods.ig_completeness_gap(net, x, target, steps=64)
    r.check("IG completeness median error is under 5% at 64 steps", float(np.nanmedian(gap)) < 0.05,
            f"median {float(np.nanmedian(gap)):.4f} max {float(gap.max()):.4f} undefined {int(np.isnan(gap).sum())}/{len(gap)}")

    a = AttributionMaps("integrated_gradients", maps["integrated_gradients"])
    b = AttributionMaps("integrated_gradients", maps["integrated_gradients"].copy())
    c = AttributionMaps("integrated_gradients", maps["integrated_gradients"] + 1e-9)
    r.check("the map hash is a content hash", a.sha256 == b.sha256 and a.sha256 != c.sha256, a.sha256[:12])

    (out / "map_hashes.txt").write_text("\n".join(f"{m} {AttributionMaps(m, v).sha256}" for m, v in maps.items()) + "\n")
    (out / "ig_completeness.txt").write_text("\n".join(f"{g:.6f}" for g in gap) + "\n")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
