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
    """Shortcut geometry and RGB values (0–255); pieces retain the fifth positional argument.

    Palette checkers rearrange equal chunks of one 12x12 source pattern into destination pieces.
    Legacy solid pieces paint every destination with the same colour.
    """

    size: int
    alpha: float
    color: tuple[float, float, float] = WATERMARK_COLOR
    corner: Literal["br", "bl", "tr", "tl", "center"] = "br"
    pieces: tuple[tuple[int, int, int], ...] = ()
    pattern: Literal["solid", "checker", "pixel_lens"] = "solid"
    color2: tuple[float, float, float] | None = None
    kernel: tuple[tuple[float, ...], ...] | None = None
    block: int = 1
    palette: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.pattern not in ("solid", "checker", "pixel_lens"):
            raise ValueError(f"unsupported shortcut pattern {self.pattern!r}")
        if self.palette and self.color2 is not None:
            raise ValueError("palette and color2 are mutually exclusive")
        if (self.pattern == "checker") != (self.color2 is not None or bool(self.palette)):
            raise ValueError("a checker needs color2 or palette, and only a checker has them")
        if self.palette:
            if len(self.palette) not in (2, 4, 9) or self.size != 12 or self.block != 1:
                raise ValueError("a palette checker requires K=2/4/9, size 12 and block 1")
            colors = np.asarray(self.palette, dtype=np.float64)
            if colors.shape != (len(self.palette), 3) or not np.isfinite(colors).all() or ((colors < 0) | (colors > 255)).any():
                raise ValueError("palette entries must be finite RGB triples on 0–255")
            if self.pieces:
                side = self.pieces[0][2]
                if side < 1 or 12 % side or any(s != side for _, _, s in self.pieces) or len(self.pieces) * side**2 != 144:
                    raise ValueError("palette pieces must partition the 12x12 source into equal squares")
        if self.pieces and self.pattern != "solid" and not self.palette:
            raise ValueError("only solid or palette checker shortcuts support pieces")
        if (self.pattern == "pixel_lens") != (self.kernel is not None):
            raise ValueError("a pixel_lens shortcut needs a kernel, and only a pixel_lens shortcut has one")
        if not isinstance(self.block, int) or not 1 <= self.block <= self.size or (self.block != 1 and self.pattern != "checker"):
            raise ValueError("only a checker has a block size, between 1 and the square's size")
        if self.kernel is not None:
            k = np.asarray(self.kernel, dtype=np.float64)
            if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 != 1 or not np.isfinite(k).all() or (k < 0).any() or not k.any():
                raise ValueError("a pixel_lens kernel must be an odd square of nonnegative values, not all zero")

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"size": self.size, "alpha": self.alpha, "color": list(self.color), "corner": self.corner}
        if self.pieces:
            out["pieces"] = [list(piece) for piece in self.pieces]
        if self.pattern == "checker":
            out["pattern"] = self.pattern
            if self.palette:
                out["palette"] = [list(color) for color in self.palette]
            else:
                out["color2"] = list(self.color2 or ())
            if self.block != 1:
                out["block"] = self.block
        if self.pattern == "pixel_lens":
            out["pattern"] = self.pattern
            out["kernel"] = [list(row) for row in self.kernel or ()]
        return out


def shortcut_pattern(d: ShortcutDescriptor, channels: int) -> np.ndarray:
    """Source pattern (C,size,size), float64 RGB on 0–255; normalization is in the caller's dtype."""
    if d.pattern == "pixel_lens":
        raise ValueError("a pixel_lens shortcut has no fixed pattern; use pixel_lens_image")
    first = np.asarray(d.color, dtype=np.float64).reshape(channels, 1, 1)
    if d.pattern == "solid":
        return np.broadcast_to(first, (channels, d.size, d.size))
    if d.palette:
        rows, cols = np.indices((d.size, d.size))
        k = len(d.palette)
        tile = 2 if k in (2, 4) else 3
        indices = (rows + cols) % 2 if k == 2 else (rows % tile) * tile + cols % tile
        return np.asarray(d.palette, dtype=np.float64)[indices].transpose(2, 0, 1)
    second = np.asarray(d.color2, dtype=np.float64).reshape(channels, 1, 1)
    cells = np.arange(d.size) // d.block
    parity = (np.add.outer(cells, cells) % 2).astype(bool)
    return np.where(parity[None], second, first)


def shortcut_slices(d: ShortcutDescriptor, height: int, width: int) -> tuple[slice, slice]:
    """Bounds of a single square; pieces have no one rectangle."""
    if d.pieces:
        raise ValueError("a watermark of pieces is not one rectangle: use shortcut_mask")
    if not 0 < d.size <= min(height, width):
        raise ValueError(f"shortcut size {d.size} does not fit a {height}x{width} image")
    positions = {"br": (height - d.size, width - d.size), "bl": (height - d.size, 0),
                 "tr": (0, width - d.size), "tl": (0, 0),
                 "center": ((height - d.size) // 2, (width - d.size) // 2)}
    if d.corner not in positions:
        raise ValueError(f"unsupported shortcut corner {d.corner!r}")
    row, col = positions[d.corner]
    return slice(row, row + d.size), slice(col, col + d.size)


def shortcut_mask(d: ShortcutDescriptor, height: int, width: int) -> np.ndarray:
    """Boolean (H,W) support shared by coverage and placement."""
    mask = np.zeros((height, width), dtype=bool)
    if not d.pieces:
        mask[shortcut_slices(d, height, width)] = True
        return mask
    for row, col, side in d.pieces:
        if side < 1 or row < 0 or col < 0 or row + side > height or col + side > width:
            raise ValueError(f"shortcut piece {(row, col, side)} does not fit a {height}x{width} image")
        if mask[row:row + side, col:col + side].any():
            raise ValueError(f"shortcut piece {(row, col, side)} overlaps another piece")
        mask[row:row + side, col:col + side] = True
    return mask


def shortcut_pixels(d: ShortcutDescriptor, height: int, width: int, channels: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return flat destination indices (N,) and matching float64 RGB values (C,N), on 0–255.

    Indices follow destination piece order, each piece row-major. Palette source chunks follow row-major
    chunk order in the original 12x12 pattern; dots therefore consume source pixels in frozen draw order.
    Single squares follow row-major order. No image-sized colour array is allocated.
    """
    support = shortcut_mask(d, height, width)
    if not d.pieces:
        return np.flatnonzero(support), shortcut_pattern(d, channels).reshape(channels, -1)
    indices = np.concatenate([(np.arange(row, row + side)[:, None] * width + np.arange(col, col + side)).ravel()
                              for row, col, side in d.pieces])
    if not d.palette:
        return indices, np.broadcast_to(np.asarray(d.color, dtype=np.float64).reshape(channels, 1), (channels, len(indices)))
    source = shortcut_pattern(d, channels)
    side = d.pieces[0][2]
    chunks = [source[:, row:row + side, col:col + side].reshape(channels, -1)
              for row in range(0, 12, side) for col in range(0, 12, side)]
    return indices, np.concatenate(chunks, axis=1)


def pixel_lens_image(clean: np.ndarray, kernel: tuple[tuple[float, ...], ...]) -> np.ndarray:
    """Per-channel cross-correlation, zero padding, normalized by the image's global maximum."""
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
    """Blend the pattern only on its support; float64 (C,H,W) in and out."""
    if clean.dtype != np.float64 or clean.ndim != 3:
        raise TypeError("apply_shortcut needs a float64 (C,H,W) clean image")
    c, h, w = clean.shape
    out = clean.copy()
    if d.pattern == "pixel_lens":
        rows, cols = shortcut_slices(d, h, w)
        p = pixel_lens_image(clean, d.kernel or ())[:, rows, cols]
        out[:, rows, cols] = (1 - d.alpha) * clean[:, rows, cols] + d.alpha * p
    else:
        idx, values = shortcut_pixels(d, h, w, c)
        flat = clean.reshape(c, -1)
        out.reshape(c, -1)[:, idx] = (1 - d.alpha) * flat[:, idx] + d.alpha * (values / 255.0)
    return out


def watermark_pieces(settings: Mapping[str, Any]) -> tuple[tuple[int, int, int], ...]:
    """The `pieces` of a registered watermark (`watermark.pieces` in prereg: a list of [row, col, side]); () for one square."""
    return tuple((int(row), int(col), int(side)) for row, col, side in settings.get("pieces", ()))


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
