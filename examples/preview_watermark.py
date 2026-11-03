"""Preview clean / patched / region / difference for CIFAR-10 or synthetic images."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from torchvision.transforms.functional import to_pil_image

from shortcuts import WatermarkShortcut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", type=int, nargs=3, default=(255, 0, 255), metavar=("R", "G", "B"))
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--size", type=int, nargs=2, default=(8, 8), metavar=("HEIGHT", "WIDTH"))
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--position", choices=("top_left", "top_right", "bottom_left", "bottom_right", "center"), default="bottom_right")
    placement.add_argument("--top-left", type=int, nargs=2, metavar=("TOP", "LEFT"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if it is not present.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic 32x32 images instead of downloading a dataset.")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("outputs/watermark_preview.png"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    shortcut = WatermarkShortcut(
        color=args.color, alpha=args.alpha, size=args.size,
        position=args.top_left if args.top_left is not None else args.position,
    )
    if args.synthetic:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 32), torch.linspace(0, 1, 32), indexing="ij")
        base = torch.stack((xx, yy, (xx + yy) / 2))
        samples = [(base.roll(i * 5, dims=2).clone(), f"synthetic {i}") for i in range(args.count)]
    else:
        dataset = CIFAR10(root=str(args.data_root), train=False, download=args.download, transform=ToTensor())
        if args.count > len(dataset):
            parser.error("--count exceeds the number of test images")
        samples = [(dataset[i][0], dataset.classes[dataset[i][1]]) for i in range(args.count)]

    cell, gap, row_label, header = 192, 12, 22, 36
    canvas = Image.new("RGB", (4 * (cell + gap) + gap, header + args.count * (cell + row_label + gap)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(("clean", "watermark", "region R", "abs difference x4")):
        draw.text((gap + col * (cell + gap), 10), title, fill="black")
    for row, (clean, label) in enumerate(samples):
        patched, mask = shortcut(clean)
        # Every shown image is patched for demonstration; training class selection is separate.
        panels = (clean, patched, mask.float().unsqueeze(0).expand(3, -1, -1), ((patched - clean).abs() * 4).clamp(0, 1))
        y = header + row * (cell + row_label + gap)
        draw.text((gap, y), f"{row}: {label}", fill="black")
        for col, panel in enumerate(panels):
            display = to_pil_image(panel).resize((cell, cell), resample=Image.Resampling.NEAREST)
            canvas.paste(display, (gap + col * (cell + gap), y + row_label))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    config_path = args.output.with_suffix(".json")
    config = {"shortcut": asdict(shortcut), "source": "synthetic" if args.synthetic else "CIFAR-10 test", "count": args.count}
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Preview: {args.output.resolve()}")
    print(f"Config:  {config_path.resolve()}")


if __name__ == "__main__":
    main()
