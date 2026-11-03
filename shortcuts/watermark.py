"""A solid RGB template blended into a rectangular image region."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Tuple, Union

import torch


Pair = Tuple[int, int]
Position = Union[str, Pair]
_POSITIONS = ("top_left", "top_right", "bottom_left", "bottom_right", "center")


def _pair(value: object, name: str, minimum: int) -> Pair:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must contain two integers.")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < minimum for v in value):
        raise ValueError(f"{name} must contain integers >= {minimum}.")
    return int(value[0]), int(value[1])


@dataclass(frozen=True)
class WatermarkShortcut:
    """Inject a constant-color watermark without modifying the original image.

    Args:
        color: RGB integers in [0, 255]. This is the template color, not the
            final pixel value when alpha is less than 1.
        alpha: Blend strength in [0, 1]: patched = (1-alpha)*image + alpha*color.
        size: Side length, or (height, width), in pixels.
        position: (top, left) of the patch, or one of top_left, top_right,
            bottom_left, bottom_right, center. Named positions have no margin.

    Input: a floating-point RGB tensor shaped [3, H, W], with values in [0, 1].
        Apply after geometric augmentation / ToTensor and before Normalize.
    Output: (patched_image, region_mask). The image preserves dtype, device,
        and autograd. The boolean mask has shape [H, W] on the same device.
        It marks the configured region even when alpha=0 or pixel values match.

    CIFAR-10 uses H=W=32. Other image sizes are accepted if the patch fits.
    Selection by class, insertion probability, and label changes are left to
    the caller. This deterministic transform needs no random seed.
    """

    color: Tuple[int, int, int] = (255, 0, 255)
    alpha: float = 0.3
    size: Union[int, Pair] = 8
    position: Position = "bottom_right"

    def __post_init__(self) -> None:
        if not isinstance(self.color, (tuple, list)) or len(self.color) != 3:
            raise ValueError("color must contain three RGB integers in [0, 255].")
        if any(
            isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= 255
            for v in self.color
        ):
            raise ValueError("color must contain three RGB integers in [0, 255].")
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, Real)
            or not isfinite(self.alpha)
            or not 0 <= self.alpha <= 1
        ):
            raise ValueError("alpha must be a finite number in [0, 1].")
        size = self.size
        if isinstance(size, Integral) and not isinstance(size, bool):
            size = (size, size)
        size = _pair(size, "size (height, width)", 1)
        if isinstance(self.position, str):
            if self.position not in _POSITIONS:
                raise ValueError(f"position must be one of {_POSITIONS}, or (top, left).")
            position = self.position
        else:
            position = _pair(self.position, "position (top, left)", 0)
        object.__setattr__(self, "color", tuple(int(v) for v in self.color))
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "position", position)

    def _bounds(self, height: int, width: int) -> Tuple[int, int, int, int]:
        patch_h, patch_w = self.size
        if patch_h > height or patch_w > width:
            raise ValueError(f"Patch {self.size} does not fit image {(height, width)}.")
        if isinstance(self.position, tuple):
            top, left = self.position
        else:
            top, left = {
                "top_left": (0, 0),
                "top_right": (0, width - patch_w),
                "bottom_left": (height - patch_h, 0),
                "bottom_right": (height - patch_h, width - patch_w),
                "center": ((height - patch_h) // 2, (width - patch_w) // 2),
            }[self.position]
        if top + patch_h > height or left + patch_w > width:
            raise ValueError(f"Patch at {(top, left)} with size {self.size} exceeds image bounds.")
        return top, left, patch_h, patch_w

    def __call__(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a torch.Tensor. Apply ToTensor() first.")
        if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[1:]) <= 0:
            raise ValueError("image must have shape [3, H, W] with positive height and width.")
        if not image.is_floating_point():
            raise TypeError("image must have a floating-point dtype and values in [0, 1].")
        if not torch.isfinite(image).all().item() or image.min().item() < 0 or image.max().item() > 1:
            raise ValueError("image values must be finite and in [0, 1]. Apply before Normalize().")

        height, width = image.shape[1:]
        top, left, patch_h, patch_w = self._bounds(height, width)
        rows, cols = slice(top, top + patch_h), slice(left, left + patch_w)
        color = image.new_tensor(self.color).reshape(3, 1, 1) / 255.0

        patched = image.clone()
        patched[:, rows, cols] = (1 - self.alpha) * image[:, rows, cols] + self.alpha * color
        region_mask = torch.zeros((height, width), dtype=torch.bool, device=image.device)
        region_mask[rows, cols] = True
        return patched, region_mask
