"""The scoring cell key: a sha256 over every input that can change a number.

A cell is (model, noise seed, ranking, imputation). The key covers the model checkpoint hash, the attribution map
hash, the image pairs (pixels and provenance), the ROAD spec, the noise seed, the imputation descriptor (including
the delta-lock commit for leaked imputations), the Quantus version and a code salt. The known defect of the old
`Spec.digest` was that it hashed only ks, sigma, tie_seed and pair ids, so new weights silently reused old shards.
"""

from __future__ import annotations

import importlib.metadata
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from roadleak.imputation import Imputation
from roadleak.types import (
    ImagePair,
    ModelRole,
    RoadSpec,
    image_pairs_sha256,
    sha_array,
    sha_bytes,
)

CODE_SALT = "roadleak-score-v1"  # raised by hand when the loop or the solver changes meaning
Predictor = Callable[[np.ndarray], np.ndarray]  # model input (B,C,H,W), cast in scoring/cells.py -> probabilities (B,K)


def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Model:
    """The checkpoint hash and the predictor come from the same bytes, so the hash cannot describe other weights."""

    id: str
    role: ModelRole
    checkpoint_sha256: str
    predict: Predictor = field(repr=False)

    @classmethod
    def from_checkpoint(cls, id: str, role: ModelRole, blob: bytes, build: Callable[[bytes], Predictor]) -> Model:
        return cls(id, role, sha_bytes(blob), build(blob))


@dataclass(frozen=True)
class AttributionMaps:
    """One importance row per image pair, (N, H*W) float64, plus the hash of that array."""

    name: str
    maps: np.ndarray
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        values = np.array(self.maps, dtype=np.float64, copy=True)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("attribution maps must be finite (N,H*W) arrays")
        values.setflags(write=False)
        object.__setattr__(self, "maps", values)
        object.__setattr__(self, "sha256", sha_array(values))


def cell_inputs(
    model: Model,
    maps: AttributionMaps,
    pairs: Sequence[ImagePair],
    spec: RoadSpec,
    noise_seed: int,
    imputation: Imputation,
) -> dict[str, Any]:
    return {
        "salt": CODE_SALT,
        "quantus": importlib.metadata.version("quantus"),
        "model": {"id": model.id, "role": model.role.value, "checkpoint_sha256": model.checkpoint_sha256},
        "ranking": {"name": maps.name, "maps_sha256": maps.sha256},
        "image_pairs_sha256": image_pairs_sha256(pairs),
        "spec": spec.as_json(),
        "noise_seed": noise_seed,
        "imputation": imputation.descriptor(),
    }


def cell_key(inputs: dict[str, Any]) -> str:
    return sha_bytes(canon(inputs).encode())


def changed_inputs(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Names of the differing leaves, so a stale shard says what moved."""

    def flat(d: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(d, dict):
            return {k2: v2 for k, v in d.items() for k2, v2 in flat(v, f"{prefix}{k}.").items()}
        return {prefix[:-1]: d}

    a, b = flat(stored), flat(current)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
