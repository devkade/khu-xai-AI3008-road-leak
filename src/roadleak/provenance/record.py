"""What each Step entry point run leaves behind: an event file, a copy of its output, and one provenance file.

Every invocation writes its own `out/<run>/logs/<label>-<UTC>-<pid>.jsonl` and `.log`. Git ignores both
extensions under `out/`, so they never trip the clean-tree checks of Steps 0-2, 6, 7 and 9. A successful run also
writes `out/<run>/provenance/<label>.json` once; that file is committed with the Step's outputs, names the two
log files by hash and lists the earlier attempts of the same command (failed, interrupted or killed) still in
`logs/`. A repeat of a finished command leaves the provenance file alone and records a `rerun` event.

`facts` is filled by the Step. Before Step 7 it may hold leaked-part sizes and counterfactual values only
(docs/experiment.md 3.2).
"""

from __future__ import annotations

import io
import json
import os
import platform
import re
import signal
import socket
import sys
import threading
import traceback
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from roadleak.provenance.gitio import GitError, git
from roadleak.provenance.run import Run
from roadleak.types import sha_bytes

LOGS = "logs"
PROVENANCE = "provenance"
PACKAGES = ("torch", "torchvision", "numpy", "quantus", "captum", "pandas", "pyarrow", "matplotlib")
_RUN_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_ACTIVE: ContextVar[bool] = ContextVar("roadleak_run_record_active", default=False)
# Before Step 7 a fact may describe leaked-part sizes and counterfactual values only (docs/experiment.md 3.2).
# A key is split into words (snake_case and camelCase), so "counterfactual" is one word and not read as "actual".
_KEY_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
_BLINDED_WORDS = ("actual", "placebo", "response")
_STEP = re.compile(r"step(\d)")


@dataclass
class RunRecord:
    """Handed to the Step body. The Step adds what it alone knows to `facts`."""

    facts: dict[str, Any] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _accelerator() -> dict[str, Any]:
    torch = sys.modules.get("torch")
    if torch is None:
        return {"torch_imported": False}
    cuda = bool(torch.cuda.is_available())
    return {"torch_imported": True, "cuda_runtime": torch.version.cuda, "cuda_available": cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None}


def _git_state(repo: Path) -> tuple[str | None, bool | None]:
    try:
        head = git(repo, "rev-parse", "HEAD").decode().strip()
        dirty = bool(git(repo, "status", "--porcelain").strip())
    except GitError:
        return None, None
    return head, dirty


class _Tee(io.TextIOBase):
    def __init__(self, primary: TextIO, copy: Callable[[str], None]):
        self._primary, self._copy = primary, copy

    def write(self, text: str) -> int:
        self._copy(text)
        return self._primary.write(text)

    def flush(self) -> None:
        self._primary.flush()

    @property
    def encoding(self) -> str:
        return self._primary.encoding

    def isatty(self) -> bool:
        return self._primary.isatty()

    def fileno(self) -> int:
        return self._primary.fileno()

    def writable(self) -> bool:
        return True


class _Sink:
    """Writes to the run's logs/ folder once the run folder exists. Until then (Step 0) it buffers."""

    def __init__(self, folder: Path, stem: str):
        self.folder, self.stem = folder, stem
        self._events: list[str] = []
        self._output: list[str] = []
        self._files: tuple[TextIO, TextIO] | None = None
        self.last_line: str | None = None
        self._open()

    def _open(self) -> None:
        if self._files is None and self.folder.is_dir():
            logs = self.folder / LOGS
            logs.mkdir(exist_ok=True)
            events = (logs / f"{self.stem}.jsonl").open("a", encoding="utf-8")
            output = (logs / f"{self.stem}.log").open("a", encoding="utf-8")
            events.write("".join(self._events))
            output.write("".join(self._output))
            self._events, self._output = [], []
            self._files = (events, output)

    def event(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, sort_keys=True, default=str) + "\n"
        self._open()
        if self._files is None:
            self._events.append(line)
        else:
            self._files[0].write(line)
            self._files[0].flush()

    def output(self, text: str) -> None:
        if lines := [line for line in text.splitlines() if line.strip()]:
            self.last_line = lines[-1].strip()
        if self._files is None:
            self._output.append(text)
        else:
            self._files[1].write(text)
            self._files[1].flush()

    def close(self) -> tuple[str, str] | None:
        """Close the files and return their sha256, or None when the run folder never appeared.

        Anything written afterwards (a failure while saving the provenance file) is appended on the next close."""
        self._open()
        if self._files is None:
            return None
        for f in self._files:
            f.close()
        self._files = None
        logs = self.folder / LOGS
        return (sha_bytes((logs / f"{self.stem}.jsonl").read_bytes()), sha_bytes((logs / f"{self.stem}.log").read_bytes()))


def recorded(repo: Path, run: str, label: str, argv: Sequence[str] | None,
             body: Callable[[RunRecord], int], *, provenance: bool = True) -> int:
    """Run `body` and record it. Returns the body's exit code; exceptions and SystemExit pass through unchanged.

    Nested calls (Step 3 `train` runs the Step 4 trainer) record once, under the outer label. An invalid run name
    is left to the Step to reject; nothing is written for it.
    """
    record = RunRecord()
    if _ACTIVE.get() or _RUN_NAME.fullmatch(run) is None:
        return body(record)
    repo = Path(repo).resolve()
    folder = repo / "out" / run
    started = _now()
    stem = f"{label}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}-{os.getpid()}"
    sink = _Sink(folder, stem)
    head, dirty = _git_state(repo)
    base = {"label": label, "run": run, "argv": list(sys.argv[1:] if argv is None else argv), "head": head,
            "dirty": dirty, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    sink.event({**base, "event": "start", "at": started, "env": _versions()})
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(stdout, sink.output), _Tee(stderr, sink.output)
    token = _ACTIVE.set(True)
    # SLURM ends a job with SIGTERM; turn it into SystemExit so the interruption is recorded.
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _terminate) if on_main else None
    stop: SystemExit | None = None
    try:
        try:
            code = body(record)
        except SystemExit as exit_:
            stop = exit_
            code = 0 if exit_.code is None else exit_.code if isinstance(exit_.code, int) else 1
        if code != 0:
            said = getattr(stop, "reason", None) or (stop.code if stop is not None and isinstance(stop.code, str) else None)
            message = said or sink.last_line
            sink.event({"event": "fail", "at": _now(), "exit_code": code, "message": message})
        else:
            _finish(repo, run, label, base, started, record, sink, provenance)
    except BaseException as error:
        sink.output(traceback.format_exc())
        sink.event({"event": "fail", "at": _now(), "exit_code": None, "message": f"{type(error).__name__}: {error}"})
        raise
    finally:
        if on_main:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)
        _ACTIVE.reset(token)
        sys.stdout, sys.stderr = stdout, stderr
        sink.close()
    if stop is not None:
        raise stop
    return code


def _terminate(signum: int, _frame: Any) -> None:
    stop = SystemExit(128 + signum)  # the exit code a shell reports for a signal
    stop.reason = f"terminated by {signal.Signals(signum).name}"
    raise stop


def _earlier_attempts(logs: Path, label: str, stem: str) -> list[dict[str, Any]]:
    """Earlier invocations of `label` still in logs/, each with its last event.

    A last event of "start" means the attempt was killed or is still running. A line cut short by a kill or a
    failed write is counted, not parsed, so it never stops a later successful run from writing its record."""
    own = re.compile(rf"{re.escape(label)}-\d{{8}}T\d{{12}}Z-\d+")
    attempts = []
    for path in sorted(logs.glob(f"{label}-*.jsonl")):
        if path.stem >= stem or own.fullmatch(path.stem) is None:
            continue
        data = path.read_bytes()
        rows, unreadable = [], 0
        for line in filter(str.strip, data.decode("utf-8", "replace").splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = None
            if isinstance(row, dict):
                rows.append(row)
            else:
                unreadable += 1
        last = rows[-1] if rows else {}
        attempts.append({"events": f"{LOGS}/{path.name}", "events_sha256": sha_bytes(data),
                         "started_at": rows[0].get("at") if rows else None, "outcome": last.get("event"),
                         "exit_code": last.get("exit_code"), "message": last.get("message"),
                         "unreadable_lines": unreadable})
    return attempts


def _blinded(key: Any) -> bool:
    return any(word.lower().startswith(_BLINDED_WORDS) for word in _KEY_WORD.findall(str(key)))


def _blinded_keys(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        return [found for key, item in value.items()
                for found in ([f"{prefix}{key}"] if _blinded(key) else [])
                + _blinded_keys(item, f"{prefix}{key}.")]
    if isinstance(value, list | tuple):
        return [found for item in value for found in _blinded_keys(item, prefix)]
    return []


def _finish(repo, run, label, base, started, record, sink, provenance) -> None:
    step = _STEP.match(label)
    if step and int(step.group(1)) < 7 and (keys := _blinded_keys(record.facts)):
        raise ValueError(f"{label} may not record {keys} before Step 7 (docs/experiment.md 3.2).")
    finished = _now()
    name = f"{PROVENANCE}/{label}.json"
    target = Run(repo, run) if (repo / "out" / run).is_dir() else None
    if not provenance or target is None:
        sink.event({"event": "end", "at": finished, "exit_code": 0})
        return
    if target.written(name):
        sink.event({"event": "rerun", "at": finished, "exit_code": 0, "provenance": target.rel(name)})
        return
    sink.event({"event": "end", "at": finished, "exit_code": 0, "provenance": target.rel(name)})
    hashes = sink.close()
    events_sha, log_sha = hashes if hashes else (None, None)
    body = {**base, "started_at": started, "finished_at": finished, "env": {**_versions(), **_accelerator()},
            "events": f"{LOGS}/{sink.stem}.jsonl", "events_sha256": events_sha,
            "log": f"{LOGS}/{sink.stem}.log", "log_sha256": log_sha, "facts": record.facts,
            "earlier_attempts": _earlier_attempts(sink.folder / LOGS, label, sink.stem)}
    target.write_once(name, (json.dumps(body, indent=2, sort_keys=True, default=str) + "\n").encode())
