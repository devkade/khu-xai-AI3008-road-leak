"""Experiment numbers come from configs/prereg.yaml. A value that is still undecided raises, so no code runs on a guess.

Entry format: `name: {value: 0.01, status: proposal, step: 0}`. `value: null` means undecided; `step` is the Step that decides it.
"""

from pathlib import Path

import yaml


class Undecided(RuntimeError):
    pass


class Prereg:
    def __init__(self, entries: dict):
        self._entries = entries

    def __getitem__(self, name: str):
        e = self._entries[name]
        if e.get("value") is None:
            raise Undecided(f"'{name}' is undecided; decided at Step {e.get('step', '?')} (docs/experiment.md 5)")
        return e["value"]

    def status(self, name: str) -> str:
        return self._entries[name].get("status", "undecided")

    def __contains__(self, name: str) -> bool:
        return name in self._entries


def load(path: str | Path = "configs/prereg.yaml") -> Prereg:
    return Prereg(yaml.safe_load(Path(path).read_text()))
