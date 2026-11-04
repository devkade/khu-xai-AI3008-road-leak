"""Synthetic, untrained smoke demo; does not produce experiment scores."""

import argparse

import numpy as np
import torch
from torch import nn

from roadleak.attribution import METHODS, attribution_map
from roadleak.imputation import counterfactual_components
from roadleak.ranking import erased_indices, pixel_ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, required=True)
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--percentage", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 10),
    ).eval()
    clean = torch.rand(1, 3, 32, 32)
    watermarked = clean.clone()
    watermarked[:, :, 24:, 24:] *= 0.5
    watermarked[:, [0, 2], 24:, 24:] += 0.5
    for method in METHODS:
        scores = attribution_map(
            model,
            watermarked,
            3,
            method,
            n_steps=args.n_steps,
            layer=model[1],
            seed=args.seed,
        )
        ranking = pixel_ranking(scores[0].cpu().numpy(), seed=args.seed)
        indices = erased_indices(ranking, args.percentage)
        filled, leaked = counterfactual_components(
            clean[0].numpy(),
            watermarked[0].numpy(),
            indices,
            sigma=args.sigma,
            seed=args.seed,
        )
        # Only counterfactual imputation is passed to the model before delta-lock.
        with torch.no_grad():
            probabilities = model(torch.from_numpy(filled).float()[None]).softmax(1)
        assert probabilities.shape == (1, 10) and torch.isfinite(probabilities).all()
        print(
            f"{method}: map={tuple(scores.shape)}, erased={len(indices)}, "
            f"fill={filled.dtype}, leaked_norm={np.linalg.norm(leaked):.6f}"
        )


if __name__ == "__main__":
    main()
