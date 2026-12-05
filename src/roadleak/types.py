"""Core types. Names come from GLOSSARY.md.

`ImagePair` is the one data type the whole experiment reads, so it carries its own provenance:
the sha256 of the clean image as the dataset manifest records it, the sha256 of that manifest file,
and the `ShortcutDescriptor` that produced the shortcut image. Its constructor is private; only
`load_image_pairs` issues one, and only against a `DatasetManifest`, which in turn is issued only by
`Run.dataset_manifest()` from the committed file anchored in the prereg-v1 tag.

The scorer does not take the manifest from its caller. It fetches the committed one itself and calls
`DatasetManifest.require(pair)`, so `ImagePair(clean=shortcut, shortcut=shortcut)` cannot be smuggled
through the counterfactual path to produce an actual imputation (docs/experiment.md 3.2).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np

WATERMARK_COLOR = (255, 0, 255)  # magenta (docs/experiment.md 5)


ROAD_ROW_COLUMNS = (
    "model_id",
    "model_role",
    "noise_seed",
    "ranking",
    "imputation",
    "k",
    "pair_id",
    "n_erased",
    "p_correct",
    "correct",
)


class ModelRole(Enum):
    MAIN = "main"
    PILOT = "pilot"
    NEGATIVE_CONTROL = "negative_control"


class ProvenanceError(RuntimeError):
    pass


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_array(a: np.ndarray) -> str:
    c = np.ascontiguousarray(a)
    return sha_bytes(f"{c.dtype.str}{c.shape}".encode() + c.tobytes())


@dataclass(frozen=True)
class ShortcutDescriptor:
    """How the shortcut image was made from the clean image (주 조건 pc=100%: one watermark).

    `pattern` "solid" is the main condition: one colour on the square. "checker" alternates `color` and `color2`
    pixel by pixel on the same square (docs/experiment.md 3.4, an extension run), so the area, the coverage and the
    shortcut-first ranking stay those of the solid square. `block` is the checker's cell size in pixels (1: pixel by
    pixel; b: b x b cells, docs/generalization-prereg.md 9절). Colours are 0-255 and may be fractional.

    `tiles` splits a solid watermark into squares `(row, col, side)` (top-left corner, side in pixels) with corner
    "tiles" (docs/generalization-prereg.md 10절). Their total area is `size` x `size`, so the coverage of the solid
    square is kept; only the arrangement changes. Use `shortcut_mask` for the area: such a watermark has no slices.
    """

    size: int
    alpha: float
    color: tuple[float, float, float] = WATERMARK_COLOR
    corner: Literal["br", "bl", "tr", "tl", "center", "tiles"] = "br"
    pattern: Literal["solid", "checker", "pixel_lens"] = "solid"
    color2: tuple[float, float, float] | None = None
    kernel: tuple[tuple[float, ...], ...] | None = None
    block: int = 1
    tiles: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        if self.pattern not in ("solid", "checker", "pixel_lens"):
            raise ValueError(f"unsupported shortcut pattern {self.pattern!r}")
        if (self.pattern == "checker") != (self.color2 is not None):
            raise ValueError("a checker shortcut needs color2, and only a checker shortcut has one")
        if (self.pattern == "pixel_lens") != (self.kernel is not None):
            raise ValueError("a pixel_lens shortcut needs a kernel, and only a pixel_lens shortcut has one")
        if self.block != 1 and (self.pattern != "checker" or not 1 <= self.block <= self.size):
            raise ValueError("only a checker shortcut has a block size, between 1 and the square's size")
        if (self.corner == "tiles") != (self.tiles is not None):
            raise ValueError("a tiled watermark needs corner 'tiles', and only a tiled watermark has that corner")
        if self.tiles is not None:
            if self.pattern != "solid" or not self.tiles:
                raise ValueError("only a solid watermark can be split into tiles, and it needs at least one")
            if any(len(t) != 3 or t[2] < 1 or t[0] < 0 or t[1] < 0 for t in self.tiles):
                raise ValueError("each tile is (row, col, side) with row, col >= 0 and side >= 1")
            if sum(t[2] ** 2 for t in self.tiles) != self.size ** 2:
                raise ValueError(f"the tiles' total area must be {self.size}x{self.size}, the solid square's")
        if self.kernel is not None:
            k = np.asarray(self.kernel, dtype=np.float64)
            if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 != 1 or (k < 0).any() or not k.any():
                raise ValueError("a pixel_lens kernel must be an odd square of nonnegative values, not all zero")

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"size": self.size, "alpha": self.alpha, "color": list(self.color), "corner": self.corner}
        if self.pattern == "checker":  # the solid square keeps the key it had before patterns existed
            out["pattern"] = self.pattern
            out["color2"] = list(self.color2 or ())
            if self.block != 1:  # the pixel-by-pixel checker keeps the JSON it had before block sizes existed
                out["block"] = self.block
        if self.pattern == "pixel_lens":
            out["pattern"] = self.pattern
            out["kernel"] = [list(row) for row in self.kernel or ()]
        if self.tiles is not None:
            out["tiles"] = [list(t) for t in self.tiles]
        return out


def shortcut_pattern(d: ShortcutDescriptor, channels: int) -> np.ndarray:
    """The (C, size, size) colour of each watermark pixel on the 0-255 scale, float64. Callers divide by 255 in their
    own dtype, so the solid square gives the same bits as before patterns existed. A pixel_lens shortcut has no fixed
    colour; `pixel_lens_image` gives its blended-in image."""
    if d.pattern == "pixel_lens":
        raise ValueError("a pixel_lens shortcut has no fixed pattern; use pixel_lens_image")
    first = np.asarray(d.color, dtype=np.float64).reshape(channels, 1, 1)
    if d.pattern == "solid":
        return np.broadcast_to(first, (channels, d.size, d.size)).copy()
    second = np.asarray(d.color2, dtype=np.float64).reshape(channels, 1, 1)
    cells = np.arange(d.size) // d.block
    parity = (np.add.outer(cells, cells) % 2).astype(bool)
    return np.where(parity[None], second, first)


def shortcut_slices(d: ShortcutDescriptor, height: int, width: int) -> tuple[slice, slice]:
    """The bounds of a square watermark. A tiled watermark has none; `shortcut_mask` covers both."""
    if d.tiles is not None:
        raise ValueError("a tiled watermark is not one square; use shortcut_mask")
    if not 0 < d.size <= min(height, width):
        raise ValueError(f"shortcut size {d.size} does not fit a {height}x{width} image")
    positions = {"br": (height - d.size, width - d.size), "bl": (height - d.size, 0),
                 "tr": (0, width - d.size), "tl": (0, 0),
                 "center": ((height - d.size) // 2, (width - d.size) // 2)}
    if d.corner not in positions:
        raise ValueError(f"unsupported shortcut corner {d.corner!r}")
    row, col = positions[d.corner]
    return slice(row, row + d.size), slice(col, col + d.size)


def tiles_setting(watermark: dict[str, Any]) -> tuple[tuple[int, int, int], ...] | None:
    """The prereg's `watermark.tiles` as (row, col, side) squares (docs/generalization-prereg.md 10절), or None."""
    if "tiles" not in watermark:
        return None
    return tuple((int(r), int(c), int(s)) for r, c, s in watermark["tiles"])


def shortcut_mask(d: ShortcutDescriptor, height: int, width: int) -> np.ndarray:
    """The same watermark area for training, image pairs, coverage and Step 7: a (H, W) boolean mask."""
    mask = np.zeros((height, width), dtype=bool)
    if d.tiles is None:
        mask[shortcut_slices(d, height, width)] = True
        return mask
    for row, col, side in d.tiles:
        if row + side > height or col + side > width:
            raise ValueError(f"tile {(row, col, side)} does not fit a {height}x{width} image")
        if mask[row:row + side, col:col + side].any():
            raise ValueError(f"tile {(row, col, side)} overlaps another tile")
        mask[row:row + side, col:col + side] = True
    return mask


def shortcut_canvas(d: ShortcutDescriptor, channels: int, height: int, width: int) -> np.ndarray:
    """`shortcut_pattern` placed on a (C, H, W) canvas, 0-255, float64; zero outside the watermark. Indexing it with
    `shortcut_mask` gives the colour of each watermark pixel in the mask's order, for squares and tiles alike."""
    canvas = np.zeros((channels, height, width), dtype=np.float64)
    if d.tiles is None:
        canvas[(slice(None), *shortcut_slices(d, height, width))] = shortcut_pattern(d, channels)
    else:
        canvas[:, shortcut_mask(d, height, width)] = np.asarray(d.color, dtype=np.float64).reshape(channels, 1)
    return canvas


def pixel_lens_image(clean: np.ndarray, kernel: tuple[tuple[float, ...], ...]) -> np.ndarray:
    """Pixel Lens (#15, `extensions.PixelLensShortcut`): the whole image cross-correlated with one kernel per channel
    (zero padding, stride 1, no channel mixing), divided by the global maximum over all channels and pixels."""
    k = np.asarray(kernel, dtype=np.float64)
    r = k.shape[0] // 2
    c, h, w = clean.shape
    padded = np.zeros((c, h + 2 * r, w + 2 * r), dtype=np.float64)
    padded[:, r:r + h, r:r + w] = clean
    filtered = np.zeros_like(clean, dtype=np.float64)
    for a in range(k.shape[0]):
        for b in range(k.shape[1]):
            if k[a, b]:
                filtered += k[a, b] * padded[:, a:a + h, b:b + w]
    top = filtered.max()
    return filtered / top if top > 0 else filtered


def apply_shortcut(clean: np.ndarray, d: ShortcutDescriptor) -> np.ndarray:
    """(1 - alpha) clean + alpha pattern on a square watermark area (docs/experiment.md 1, 5). float64 in and out.

    For pixel_lens the blended-in values are the Pixel Lens image of the clean image on the same square.
    """
    if clean.dtype != np.float64 or clean.ndim != 3:
        raise TypeError("apply_shortcut needs a float64 (C,H,W) clean image")
    c, h, w = clean.shape
    mask = shortcut_mask(d, h, w)
    if d.pattern == "pixel_lens":
        p = pixel_lens_image(clean, d.kernel or ())[:, mask]
    else:
        p = shortcut_canvas(d, c, h, w)[:, mask] / 255.0
    out = clean.copy()
    out[:, mask] = (1 - d.alpha) * clean[:, mask] + d.alpha * p
    return out


_ISSUED = object()


@dataclass(frozen=True, init=False)
class ImagePair:
    """clean image, shortcut image, label, id. float64 (C,H,W). Built by `load_image_pairs` only.

    The constructor demands a private token, so `dataclasses.replace` cannot copy one into an existing pair, and both
    arrays are marked read-only, which stops an accidental `pair.clean[...] = ...` (Python cannot stop a caller who
    calls `setflags(write=True)` on purpose). The real check is re-deriving the pixels against the committed dataset
    manifest: `DatasetManifest.require`, which the scoring loop (PR3) calls before it scores anything
    (docs/experiment.md 3.2).
    """

    id: int
    label: int
    clean: np.ndarray
    shortcut: np.ndarray
    clean_record_sha256: str
    manifest_sha256: str
    descriptor: ShortcutDescriptor

    def __init__(self, id, label, clean, shortcut, clean_record_sha256, manifest_sha256, descriptor, *, _token=None):
        if _token is not _ISSUED:
            raise ProvenanceError("ImagePair is issued by types.load_image_pairs only (provenance, docs/experiment.md 3.2)")
        for name in ("clean", "shortcut"):
            a = clean if name == "clean" else shortcut
            if a.dtype != np.float64 or a.ndim != 3:
                raise TypeError(f"ImagePair.{name} must be a float64 (C,H,W) array")
        if clean.shape != shortcut.shape:
            raise ValueError("clean and shortcut must have the same shape")
        for a in (clean, shortcut):
            a.setflags(write=False)  # stops an accidental in-place write; the real check is `DatasetManifest.require`
        for name, value in (("id", id), ("label", label), ("clean", clean), ("shortcut", shortcut),
                            ("clean_record_sha256", clean_record_sha256), ("manifest_sha256", manifest_sha256),
                            ("descriptor", descriptor)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True, init=False)
class DatasetManifest:
    """id -> sha256 of the clean image, from the committed out/<run>/dataset-manifest.json.

    Issued by `Run.dataset_manifest()` alone. A caller cannot hand the loader a manifest of its own making,
    and the scorer never accepts one as an argument; it fetches this object itself (docs/experiment.md 3.2).
    """

    entries: Mapping[int, str]
    sha256: str

    def __init__(self, entries: Mapping[int, str], sha256: str, *, _token=None):
        if _token is not _ISSUED:
            raise ProvenanceError("DatasetManifest is issued by Run.dataset_manifest() only")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "sha256", sha256)

    def __getitem__(self, pair_id: int) -> str:
        return self.entries[pair_id]

    def require(self, pair: ImagePair) -> None:
        """The scorer's check. Every claim in the pair is re-derived from this manifest and the pixels."""
        if pair.manifest_sha256 != self.sha256:
            raise ProvenanceError(
                f"pair {pair.id} was issued against dataset manifest {pair.manifest_sha256[:12]}, "
                f"the committed one is {self.sha256[:12]}"
            )
        want = self.entries.get(pair.id)
        if want is None:
            raise ProvenanceError(f"pair {pair.id} is not in the committed dataset manifest")
        got = sha_array(pair.clean)
        if want != got:
            raise ProvenanceError(
                f"pair {pair.id}: clean image sha256 {got[:12]} is not the committed manifest's {want[:12]}"
            )
        if pair.clean_record_sha256 != got:
            raise ProvenanceError(f"pair {pair.id}: the recorded clean sha256 does not match the pixels")
        if not np.array_equal(apply_shortcut(pair.clean, pair.descriptor), pair.shortcut):
            raise ProvenanceError(f"pair {pair.id}: shortcut image is not apply_shortcut(descriptor, clean)")


def load_image_pairs(
    records: Mapping[int, tuple[int, np.ndarray]],
    manifest: DatasetManifest,
    descriptor: ShortcutDescriptor,
) -> tuple[ImagePair, ...]:
    """The only issuer of ImagePair.

    `records` is id -> (label, clean image) from the dataset, `manifest` is the committed dataset manifest that
    `Run.dataset_manifest()` issued. A clean image that is not in it is refused, so a shortcut image cannot be
    passed off as a clean image, and a caller cannot bring its own manifest.
    """
    if not isinstance(manifest, DatasetManifest):
        raise ProvenanceError("load_image_pairs needs the DatasetManifest from Run.dataset_manifest()")
    pairs = []
    for pid, (label, clean) in sorted(records.items()):
        if clean.dtype != np.float64:
            raise TypeError(f"pair {pid}: the dataset record must be float64")
        want = manifest.entries.get(pid)
        got = sha_array(clean)
        if want is None:
            raise ProvenanceError(f"pair {pid} is not in the dataset manifest")
        if want != got:
            raise ProvenanceError(f"pair {pid}: clean image sha256 {got[:12]} is not the manifest's {want[:12]}")
        pairs.append(
            ImagePair(pid, label, clean, apply_shortcut(clean, descriptor), got, manifest.sha256, descriptor, _token=_ISSUED)
        )
    return tuple(pairs)


def image_pairs_sha256(pairs: Sequence[ImagePair]) -> str:
    """Content hash of the image pairs, including provenance. Part of the scoring cell key."""
    parts = [
        f"{p.id}:{p.label}:{p.clean_record_sha256}:{p.manifest_sha256}:{sha_array(p.shortcut)}:{p.descriptor.as_json()}"
        for p in pairs
    ]
    return sha_bytes("|".join(parts).encode())


@dataclass(frozen=True)
class ErasedRegion:
    """The pixels ROAD erases for one (image pair, ranking, k). `idx` is flat over H*W."""

    pair_id: int
    k: int
    idx: np.ndarray


@dataclass(frozen=True)
class StoredNoise:
    """The epsilon drawn from our seed and shared by every imputation of the same (seed, pair, k)."""

    noise_seed: int
    pair_id: int
    k: int
    values: np.ndarray  # (C, m) float64


@dataclass(frozen=True)
class RoadSpec:
    ks: tuple[int, ...]
    sigma: float
    tie_seed: int
    batch: int = 256  # not in the cell key: it must not change a number

    def as_json(self) -> dict[str, Any]:
        return {"ks": list(self.ks), "sigma": self.sigma, "tie_seed": self.tie_seed}



@dataclass(frozen=True)
class RoadRow:
    """One stored road row: one image pair, one k, one imputation. No imputed array is stored."""

    model_id: str
    model_role: str
    noise_seed: int
    ranking: str
    imputation: str
    k: int
    pair_id: int
    n_erased: int
    p_correct: float
    correct: bool

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            self.model_id,
            self.model_role,
            self.noise_seed,
            self.ranking,
            self.imputation,
            self.k,
            self.pair_id,
            self.n_erased,
            float(self.p_correct),
            bool(self.correct),
        )


def erased_count(k: int, n_pix: int) -> int:
    """Quantus rule int(n_pix * k / 100), rounded down (docs/experiment.md 2, 5)."""
    return int(n_pix * k / 100)


def erased_region(attr: np.ndarray, k: int, tie_seed: int, pair_id: int) -> ErasedRegion:
    a = np.asarray(attr, dtype=np.float64).ravel()
    if not np.isfinite(a).all():
        raise ValueError("attribution map contains non-finite values")
    tie = np.random.default_rng([tie_seed, pair_id]).random(a.size)
    idx = np.lexsort((tie, -a))[: erased_count(k, a.size)]
    return ErasedRegion(pair_id, k, idx)


def draw_stored_noise(noise_seed: int, pair_id: int, k: int, channels: int, m: int) -> StoredNoise:
    """Drawn once per (seed, pair, k) by the scoring loop. Both imputations receive this one object."""
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, pair_id, k]))
    return StoredNoise(noise_seed, pair_id, k, rng.standard_normal((channels, m)))
