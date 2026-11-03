"""Preview class-conditioned Pixel Lens shortcuts on CIFAR-10."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from torchvision.transforms.functional import to_pil_image

from shortcuts import PixelLensShortcut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 only if requested.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic images for a download-free check.")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--blur-parameter", type=float, default=0.1, help="Upper bound of non-unit kernel coefficients; NOT a blend alpha.")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--patch-size", type=int, help="Legacy square patch side length; default is 5.")
    size.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), help="Patch height and width; independent of kernel size.")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--position", choices=("top_left", "top_right", "bottom_left", "bottom_right", "center"), help="Put every class at this shared location.")
    placement.add_argument("--top-left", type=int, nargs=2, metavar=("TOP", "LEFT"), help="Shared top-left pixel coordinate, starting at zero.")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/pixel_lens_preview.png"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    shortcut = PixelLensShortcut(
        blur_parameter=args.blur_parameter,
        patch_size=tuple(args.size) if args.size is not None else (args.patch_size if args.patch_size is not None else 5),
        kernel_size=args.kernel_size, seed=args.seed,
        position=args.top_left if args.top_left is not None else args.position,
    )
    if args.synthetic:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 32), torch.linspace(0, 1, 32), indexing="ij")
        base = torch.stack((xx, yy, (xx + yy) / 2))
        samples = [(base.clone(), i % 10, f"synthetic {i}") for i in range(args.count)]
    else:
        dataset = CIFAR10(root=str(args.data_root), train=False, download=args.download, transform=ToTensor())
        if args.count > len(dataset):
            parser.error("--count exceeds the number of test images")
        samples = []
        for i in range(args.count):
            image, label = dataset[i]
            samples.append((image, label, dataset.classes[label]))

    cell, gap, row_label, header = 192, 12, 24, 36
    canvas = Image.new("RGB", (4 * (cell + gap) + gap, header + args.count * (cell + row_label + gap)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(("clean", "pixel lens", "region R", "abs difference x4")):
        draw.text((gap + col * (cell + gap), 10), title, fill="black")
    records = []
    for row, (clean, label, name) in enumerate(samples):
        patched, mask = shortcut(clean, label)
        top, left = shortcut.position_for(label)
        panels = (clean, patched, mask.float().unsqueeze(0).expand(3, -1, -1), ((patched - clean).abs() * 4).clamp(0, 1))
        y = header + row * (cell + row_label + gap)
        patch_h, patch_w = shortcut.patch_shape
        draw.text((gap, y), f"{row}: {name}, class={label}, R=({top},{left}), size={patch_h}x{patch_w}", fill="black")
        for col, panel in enumerate(panels):
            display = to_pil_image(panel).resize((cell, cell), resample=Image.Resampling.NEAREST)
            canvas.paste(display, (gap + col * (cell + gap), y + row_label))
        records.append({"dataset_index": row, "label": label, "name": name, "position": [top, left]})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    config = {"shortcut": shortcut.to_config(), "source": "synthetic" if args.synthetic else "CIFAR-10 test",
              "torch_version": torch.__version__, "samples": records}
    config_path = args.output.with_suffix(".json")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Preview: {args.output.resolve()}")
    print(f"Config:  {config_path.resolve()}")


if __name__ == "__main__":
    main()
