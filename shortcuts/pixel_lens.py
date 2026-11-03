"""Pixel Lens local shortcut with explicitly documented implementation choices.

Paper: https://doi.org/10.1049/aie2.70003, sections 3.1 and 4.1.
Unspecified RGB/padding/scaling details follow the CUDA-inspired conventions
recorded in IMPLEMENTATION_CHOICES. This is not a verified author-code copy.
"""

from math import isfinite
from numbers import Integral, Real
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


Pair = Tuple[int, int]
Position = Union[str, Pair]
_POSITIONS = ("top_left", "top_right", "bottom_left", "bottom_right", "center")
IMPLEMENTATION_CHOICES = {
    "rgb": "same_spatial_kernel_per_channel_no_mixing",
    "convolution": "pytorch_cross_correlation_stride1_zero_padding",
    "bias": "none",
    "normalization": "whole_filtered_image_global_max_across_rgb_and_space",
    "localization": "filter_whole_image_then_copy_only_class_patch",
    "placement": "classwise_nonoverlap_or_explicit_shared_position",
    "storage": "floating_point_no_uint8_quantization",
}
LEGACY_IMPLEMENTATION_CHOICES = dict(IMPLEMENTATION_CHOICES)
LEGACY_IMPLEMENTATION_CHOICES["placement"] = "seeded_nonoverlapping_grid_unless_positions_supplied"


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _pair(value: object, name: str, minimum: int) -> Pair:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two integers.")
    return (_integer(value[0], name, minimum), _integer(value[1], name, minimum))


class PixelLensShortcut:
    """Class-conditioned local convolution shortcut for CIFAR-10.

    Paper defaults: 5x5 patch, 5x5 filter, blur_parameter=0.1. For each
    class, one random coefficient is 1; all others are sampled from U[0, blur].
    The class's kernel and position are fixed across images. By default,
    class positions do not overlap. Set position=(top,left) or a corner name
    to put all classes at one shared location for controlled comparisons.
    patch_size accepts a side length or (height,width); kernel_size is separate.

    Input: a floating RGB Tensor [3,H,W] in [0,1] and an integer class label.
    Output: (patched_image, region_mask), preserving the original and image
    dtype/device. The boolean [H,W] mask marks the configured region, not
    necessarily pixels with a nonzero change, and is not a ROAD deletion mask.

    Filtering reads the WHOLE image, including outside the patch. Global-max
    normalization also reads all filtered pixels. Only the output patch is
    copied back, so the final image is exactly unchanged outside its mask.
    Apply before Normalize; use the completed patched image as the XAI input.
    """

    def __init__(
        self,
        num_classes: int = 10,
        image_size: Pair = (32, 32),
        patch_size: Union[int, Pair] = 5,
        kernel_size: int = 5,
        blur_parameter: float = 0.1,
        seed: int = 0,
        positions: Optional[Sequence[Pair]] = None,
        position: Optional[Position] = None,
    ) -> None:
        self.num_classes = _integer(num_classes, "num_classes", 1)
        self.image_size = _pair(image_size, "image_size", 1)
        if isinstance(patch_size, Integral) and not isinstance(patch_size, bool):
            self.patch_size = _integer(patch_size, "patch_size", 1)
            self.patch_shape = (self.patch_size, self.patch_size)
        else:
            self.patch_shape = _pair(patch_size, "patch_size (height,width)", 1)
            self.patch_size = self.patch_shape
        self.kernel_size = _integer(kernel_size, "kernel_size", 1)
        self.seed = _integer(seed, "seed")
        if self.seed > 2**63 - 1:
            raise ValueError("seed must be <= 2**63-1.")
        if self.kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd to preserve image dimensions.")
        if any(p > dimension for p, dimension in zip(self.patch_shape, self.image_size)):
            raise ValueError("patch_size must fit within image_size.")
        if position is not None and positions is not None:
            raise ValueError("Use position for a shared location OR positions for per-class locations.")
        if position is None:
            self.position = None
        elif isinstance(position, str):
            if position not in _POSITIONS:
                raise ValueError(f"position must be one of {_POSITIONS}, or (top,left).")
            self.position = position
        else:
            self.position = _pair(position, "position (top,left)", 0)
        if (isinstance(blur_parameter, bool) or not isinstance(blur_parameter, Real)
                or not isfinite(blur_parameter) or blur_parameter < 0):
            raise ValueError("blur_parameter must be finite and nonnegative.")
        self.blur_parameter = float(blur_parameter)

        # Separate local generators: position changes do not resample kernels,
        # and constructing/calling this object never consumes global RNG state.
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        kernels = torch.rand(
            (self.num_classes, self.kernel_size, self.kernel_size),
            generator=generator, dtype=torch.float32,
        ) * self.blur_parameter
        selected = torch.randint(self.kernel_size**2, (self.num_classes,), generator=generator)
        kernels.reshape(self.num_classes, -1)[torch.arange(self.num_classes), selected] = 1.0
        self._kernels = self._validate_kernels(kernels)
        self._positions = self._make_positions(positions)

    def _validate_kernels(self, values: object) -> torch.Tensor:
        try:
            kernels = torch.as_tensor(values, dtype=torch.float32, device="cpu").clone()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("kernels must be a numeric [num_classes,K,K] array.") from exc
        if tuple(kernels.shape) != (self.num_classes, self.kernel_size, self.kernel_size):
            raise ValueError("kernels must have shape [num_classes,kernel_size,kernel_size].")
        if not torch.isfinite(kernels).all().item() or (kernels < 0).any().item():
            raise ValueError("kernels must contain finite nonnegative values.")
        unit_counts = (kernels == 1).reshape(self.num_classes, -1).sum(dim=1)
        if not (unit_counts >= 1).all().item():
            raise ValueError("Each class kernel must contain a coefficient equal to 1.")
        if self.blur_parameter < 1 and not (unit_counts == 1).all().item():
            raise ValueError("Each class kernel must contain exactly one unit coefficient when blur_parameter < 1.")
        if (kernels[kernels != 1] > self.blur_parameter).any().item():
            raise ValueError("Non-unit kernel coefficients must be <= blur_parameter.")
        return kernels

    def _make_positions(self, positions: Optional[Sequence[Pair]]) -> Tuple[Pair, ...]:
        height, width = self.image_size
        patch_h, patch_w = self.patch_shape
        if self.position is not None:
            if isinstance(self.position, tuple):
                common = self.position
            else:
                common = {
                    "top_left": (0, 0),
                    "top_right": (0, width - patch_w),
                    "bottom_left": (height - patch_h, 0),
                    "bottom_right": (height - patch_h, width - patch_w),
                    "center": ((height - patch_h) // 2, (width - patch_w) // 2),
                }[self.position]
            result = (common,) * self.num_classes
        elif positions is None:
            candidates = [(top, left) for top in range(0, height - patch_h + 1, patch_h)
                          for left in range(0, width - patch_w + 1, patch_w)]
            if self.num_classes > len(candidates):
                raise ValueError("Not enough nonoverlapping grid positions for all classes.")
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            chosen = torch.randperm(len(candidates), generator=generator)[:self.num_classes].tolist()
            result = tuple(candidates[i] for i in chosen)
        else:
            if len(positions) != self.num_classes:
                raise ValueError("positions must contain one (top,left) pair per class.")
            result = tuple(_pair(p, "position (top,left)", 0) for p in positions)
        for i, (top, left) in enumerate(result):
            if top + patch_h > height or left + patch_w > width:
                raise ValueError("A class patch exceeds image bounds.")
            if self.position is None:
                for other_top, other_left in result[:i]:
                    if abs(top - other_top) < patch_h and abs(left - other_left) < patch_w:
                        raise ValueError("Class patch regions must not overlap in classwise mode.")
        return result

    @property
    def kernels(self) -> torch.Tensor:
        """Return a copy of the fixed CPU kernel bank, shaped [classes,K,K]."""
        return self._kernels.clone()

    @property
    def positions(self) -> Tuple[Pair, ...]:
        return self._positions

    def _label(self, label: int) -> int:
        label = _integer(label, "label")
        if label >= self.num_classes:
            raise ValueError("label must be smaller than num_classes.")
        return label

    def kernel_for(self, label: int) -> torch.Tensor:
        return self._kernels[self._label(label)].clone()

    def position_for(self, label: int) -> Pair:
        return self._positions[self._label(label)]

    def __call__(self, image: torch.Tensor, label: int) -> Tuple[torch.Tensor, torch.Tensor]:
        label = self._label(label)
        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a torch.Tensor. Apply ToTensor() first.")
        if image.ndim != 3 or tuple(image.shape) != (3, *self.image_size):
            raise ValueError(f"image must have shape {(3, *self.image_size)}.")
        if not image.is_floating_point():
            raise TypeError("image must have a floating-point dtype.")
        if not torch.isfinite(image).all().item() or image.min().item() < 0 or image.max().item() > 1:
            raise ValueError("image must be finite and in [0,1]. Apply before Normalize().")

        kernel = self._kernels[label].to(device=image.device, dtype=image.dtype)
        weights = kernel[None, None].repeat(3, 1, 1, 1)
        filtered = F.conv2d(image.unsqueeze(0), weights, padding=self.kernel_size // 2, groups=3)[0]
        maximum = filtered.amax()
        # No epsilon: near-black but nonzero images retain exact max scaling.
        denominator = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        normalized = filtered / denominator
        top, left = self._positions[label]
        patch_h, patch_w = self.patch_shape
        rows = slice(top, top + patch_h)
        cols = slice(left, left + patch_w)
        patched = image.clone()
        patched[:, rows, cols] = normalized[:, rows, cols]
        mask = torch.zeros(self.image_size, dtype=torch.bool, device=image.device)
        mask[rows, cols] = True
        return patched, mask

    def to_config(self) -> Dict[str, Any]:
        """Export exact kernels and positions, rather than relying on seed alone."""
        return {
            "schema_version": 2, "type": "pixel_lens", "num_classes": self.num_classes,
            "image_size": list(self.image_size), "patch_size": self.patch_size,
            "kernel_size": self.kernel_size, "blur_parameter": self.blur_parameter,
            "seed": self.seed, "positions": [list(p) for p in self._positions],
            "position": list(self.position) if isinstance(self.position, tuple) else self.position,
            "placement_mode": "shared" if self.position is not None else "classwise",
            "kernels": self._kernels.tolist(),
            "implementation_choices": dict(IMPLEMENTATION_CHOICES),
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "PixelLensShortcut":
        """Restore the saved bank without substituting newly sampled weights."""
        version = config.get("schema_version")
        if version not in (1, 2) or config.get("type") != "pixel_lens":
            raise ValueError("Unsupported Pixel Lens configuration format.")
        expected_choices = LEGACY_IMPLEMENTATION_CHOICES if version == 1 else IMPLEMENTATION_CHOICES
        if config.get("implementation_choices") != expected_choices:
            raise ValueError("Configuration uses different implementation choices.")
        parameters = {key: config[key] for key in (
            "num_classes", "image_size", "patch_size", "kernel_size",
            "blur_parameter", "seed",
        )}
        if version == 1 or config.get("placement_mode") == "classwise":
            if version == 2 and config.get("position") is not None:
                raise ValueError("Classwise configuration must not specify a shared position.")
            parameters["positions"] = config["positions"]
        elif config.get("placement_mode") == "shared" and config.get("position") is not None:
            parameters["position"] = config["position"]
        else:
            raise ValueError("Invalid saved placement mode.")
        obj = cls(**parameters)
        saved_positions = tuple(_pair(p, "saved position", 0) for p in config["positions"])
        if obj.positions != saved_positions:
            raise ValueError("Saved class positions disagree with the shared position.")
        obj._kernels = obj._validate_kernels(config["kernels"])
        return obj
