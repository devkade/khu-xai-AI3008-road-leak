"""lock.json and pairs.json: the fields, and nothing else. The only place a field is added or renamed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any

SCHEMA_VERSION = 1


class LockError(RuntimeError):
    pass


@dataclass(frozen=True)
class GatePassedModel:
    id: str
    role: str
    checkpoint_sha256: str


class GatePassedModels(tuple):
    """Every model that passed the gate, derived by rule. There is no constructor that takes a hand-picked subset."""

    __slots__ = ()

    def ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self)


@dataclass(frozen=True)
class OrderCertainPairs:
    """pairs.json. Uncertain pairs are kept with certain=false, so the file cannot hide them (docs/experiment.md 4절)."""

    pairs: tuple[dict[str, Any], ...]
    n_certain: int
    n_uncertain: int

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]]) -> OrderCertainPairs:
        for r in rows:
            if set(r) != {"a", "b", "certain", "counterfactual_diff_ci95"}:
                raise LockError(f"pairs.json row keys must be a, b, certain, counterfactual_diff_ci95: {sorted(r)}")
        return cls(tuple(rows), sum(r["certain"] for r in rows), sum(not r["certain"] for r in rows))

    def to_bytes(self) -> bytes:
        body = {"pairs": list(self.pairs), "n_certain": self.n_certain, "n_uncertain": self.n_uncertain}
        return (json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()

    @classmethod
    def from_bytes(cls, b: bytes) -> OrderCertainPairs:
        d = json.loads(b)
        if set(d) != {"pairs", "n_certain", "n_uncertain"}:
            raise LockError(f"pairs.json keys are wrong: {sorted(d)}")
        out = cls.from_rows(d["pairs"])
        if (out.n_certain, out.n_uncertain) != (d["n_certain"], d["n_uncertain"]):
            raise LockError("pairs.json counts do not match its rows")
        return out


@dataclass(frozen=True)
class LockFile:
    schema_version: int
    run: str
    pairs_sha256: str
    gate_passed_models: tuple[GatePassedModel, ...]
    summary_range_sha256: str  # sha256 of the summary range value read from the prereg-v2 tag
    equivalence_bound: float
    direction_prediction: str
    placebo_size_rule: dict[str, Any]
    locked_paths: dict[str, str]  # path -> git tree or blob id at lock time
    counterfactual_manifest_sha256: str

    def to_bytes(self) -> bytes:
        return (json.dumps(asdict(self), indent=2, sort_keys=True) + "\n").encode()

    @classmethod
    def from_bytes(cls, b: bytes) -> LockFile:
        d = json.loads(b)
        if d.get("schema_version") != SCHEMA_VERSION:
            raise LockError(f"unknown lock.json schema_version {d.get('schema_version')}")
        want = {f.name for f in fields(cls)}
        if set(d) != want:
            raise LockError(f"lock.json keys differ: extra={sorted(set(d) - want)} missing={sorted(want - set(d))}")
        d["gate_passed_models"] = tuple(GatePassedModel(**m) for m in d["gate_passed_models"])
        return cls(**d)
