"""configs/prereg.yaml is the only source of experiment numbers, and SOURCE_TAG says which tag owns each value.

Entry format: `name: {value: 0.01, status: proposal, step: 0}`. `value: null` means the team has not decided yet,
and reading it raises `Undecided` instead of running on a guess (docs/experiment.md 5).

A value that a tag owns can never be read from the working copy: `Prereg[...]` raises. The summary range comes from
the prereg-v2 tag and the lock-owned values from the delta-lock tag, exactly as docs/experiment.md 3.2 item 3 says.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from roadleak.paths import DELTA_LOCK_TAG, PREREG_V1_TAG, PREREG_V2_TAG

_LOCK_WRITER = object()


def _caller() -> str:
    """The module that called the reading helper. Python has no package-private functions, so this is the gate."""
    import inspect

    for frame in inspect.stack()[2:]:
        name = frame.frame.f_globals.get("__name__", "")
        if name and name != __name__:
            return name
    return "?"


def _require_lock_writer() -> None:
    caller = _caller()
    if caller != "roadleak.provenance.lock.write":
        raise DeltaLockRequired(
            f"the Step 0 proposal for a lock-owned value is read by lock.write alone; {caller} may not"
        )


class PreregError(RuntimeError):
    pass


class Undecided(PreregError):
    pass


class WrongSourceTag(PreregError):
    pass


class DeltaLockRequired(PreregError):
    """Raised when something that needs a delta-lock clearance is asked for without one.

    Distinct from `WrongSourceTag`: that one means "this value belongs to a tag", this one means "this action needs the
    lock". One `except` must not catch both.
    """


# value name -> the only tag it may be read from (docs/experiment.md 3.2 item 3, 5절 "정하는 곳")
SOURCE_TAG: dict[str, str] = {
    "dataset_manifest_sha256": PREREG_V1_TAG,
    "summary_range_ks": PREREG_V2_TAG,
    "probability_window": PREREG_V2_TAG,
    "order_certain_min_n": PREREG_V2_TAG,
    "alpha": PREREG_V2_TAG,
    "watermark_size": PREREG_V2_TAG,
    "equivalence_bound": DELTA_LOCK_TAG,
    "direction_prediction": DELTA_LOCK_TAG,
    "placebo_size_rule": DELTA_LOCK_TAG,
}


class Prereg:
    def __init__(self, entries: dict[str, dict[str, Any]], source: str, *, _writer_token: object = None):
        self._entries = entries
        self.source = source
        self._writer_token = _writer_token

    @classmethod
    def from_bytes(cls, data: bytes, source: str) -> Prereg:
        return cls(yaml.safe_load(data), source)

    def __getitem__(self, name: str) -> Any:
        owner = SOURCE_TAG.get(name)
        if owner == DELTA_LOCK_TAG:
            raise DeltaLockRequired(
                f"'{name}' is read from the {DELTA_LOCK_TAG} tag through DeltaLockValues, never from prereg.yaml"
            )
        if owner is not None and self.source != f"tag {owner}":
            raise WrongSourceTag(f"'{name}' is read from tag {owner} only, not from {self.source}")
        return self._value(name)

    def _value(self, name: str) -> Any:
        entry = self._entries[name]
        if entry.get("value") is None:
            raise Undecided(
                f"'{name}' is undecided; it is decided at Step {entry.get('step', '?')} (docs/experiment.md 5)"
            )
        return entry["value"]

    def proposal(self, name: str) -> Any:
        """The Step 0 proposal for a lock-owned value. Refused unless the caller holds the lock-writer token.

        Everything else reads these values from the `delta-lock` tag through `DeltaLockValues`; this method exists so
        that `lock.write` can build `lock.json` from the team's Step 0 proposal.
        """
        if getattr(self, "_writer_token", None) is not _LOCK_WRITER:
            raise WrongSourceTag(
                f"'{name}' is a lock-owned value: only lock.write may read the proposal, everything else reads the tag"
            )
        if SOURCE_TAG.get(name) != DELTA_LOCK_TAG:
            raise WrongSourceTag(f"'{name}' is not a lock-owned value; read it with Prereg[...]")
        return self._value(name)

    def names(self) -> set[str]:
        return set(self._entries)


def load(path: str | Path) -> Prereg:
    """Working-copy prereg, for Steps 0-2 only (before the prereg-v1 tag exists)."""
    return Prereg.from_bytes(Path(path).read_bytes(), "working copy")


def as_lock_writer(prereg: Prereg) -> Prereg:
    """Mark a prereg as readable for the Step 0 proposals. Called by `lock.write` alone."""
    return Prereg(prereg._entries, prereg.source, _writer_token=_LOCK_WRITER)


def load_for_lock_write(path: str | Path) -> Prereg:
    """The only way to hold the token that `Prereg.proposal` demands. Refused unless the caller is `lock.write`."""
    _require_lock_writer()
    return Prereg(yaml.safe_load(Path(path).read_bytes()), "working copy", _writer_token=_LOCK_WRITER)
