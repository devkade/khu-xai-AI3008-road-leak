"""Spread independent CPU work over the CPUs this process was given, with the result of one process.

`ordered_map(fn, shared, tasks)` yields `fn(shared, task)` for every task, in task order. With more than one worker
it forks that many processes; they inherit `shared` (image pairs, maps, an imputation) instead of receiving pickles,
so objects that refuse to travel (a DeltaLockClearance, an ImagePair) still reach them. Each task is computed whole by
one process and results come back in task order, so as long as `fn` depends only on `shared` and its task, the
output is the same for every worker count and every way the caller splits the work (`blocks`).

The worker count follows the machine, never a number in the code:

    ROADLEAK_CPUS set        that many (an integer >= 1)
    otherwise                the CPUs this process may run on (`os.sched_getaffinity`): a Slurm job's allocation
    not Linux                one, in this process (fork is unsafe once macOS frameworks such as Metal are loaded)

Each worker runs its BLAS, OpenMP and torch thread pools with one thread. Without that every worker would inherit the
parent's pool size (`OMP_NUM_THREADS` is the job's CPU count), n workers would start n times that many threads, and a
GNU OpenMP pool the parent used before the fork can hang a child that enters it.

A worker that dies (out of memory, killed) stops the call with `ParallelError` instead of hanging; nothing the caller
writes after collecting the results has been written, so the same command resumes.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import islice
from typing import Any

from threadpoolctl import threadpool_limits

CPUS_ENV = "ROADLEAK_CPUS"


class ParallelError(RuntimeError):
    pass


def cpu_count() -> int:
    """How many workers to use: `ROADLEAK_CPUS`, else the CPUs this process may run on."""
    raw = os.environ.get(CPUS_ENV)
    if raw is not None:
        try:
            n = int(raw)
        except ValueError:
            n = 0
        if n < 1:
            raise ParallelError(f"{CPUS_ENV} must be an integer >= 1, got {raw!r}")
        return n
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def blocks(n: int, parts: int) -> list[tuple[int, int]]:
    """[start, stop) ranges that cover range(n) in order, at most `parts` of them and none empty."""
    if n < 0 or parts < 1:
        raise ParallelError(f"cannot split {n} items into {parts} parts")
    size = -(-n // parts) if n else 1
    return [(start, min(start + size, n)) for start in range(0, n, size)]


_UNSET = object()
_shared: Any = _UNSET  # what forked workers read; set only while an ordered_map with workers is running


def _one_thread_per_pool() -> None:
    threadpool_limits(1)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)


def _call[T, R](fn: Callable[[Any, T], R], task: T) -> R:
    return fn(_shared, task)


def ordered_map[S, T, R](
    fn: Callable[[S, T], R], shared: S, tasks: Iterable[T], *, workers: int | None = None
) -> Iterator[R]:
    """Yield `fn(shared, task)` for each task, in order. `fn` must be a module-level function.

    `workers` defaults to `cpu_count()`. At most two tasks per worker are in flight, so memory does not grow with
    the number of tasks. Close the iterator (or exhaust it) to release the workers.
    """
    global _shared
    tasks = list(tasks)
    n = cpu_count() if workers is None else workers
    if n < 1:
        raise ParallelError(f"workers must be >= 1, got {n}")
    n = min(n, len(tasks))
    if n <= 1 or not sys.platform.startswith("linux"):
        for task in tasks:
            yield fn(shared, task)
        return
    if _shared is not _UNSET:
        raise ParallelError("ordered_map with workers cannot run inside another one")
    _shared = shared
    executor = ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("fork"), initializer=_one_thread_per_pool)
    finished = False
    try:
        remaining = iter(tasks)
        pending = deque(executor.submit(_call, fn, task) for task in islice(remaining, 2 * n))
        while pending:
            future = pending.popleft()
            try:
                result = future.result()
            except BrokenProcessPool as error:
                raise ParallelError(
                    f"a worker process died (killed or out of memory) with {n} workers; nothing from this call was "
                    f"kept. Run the same command again, with fewer workers ({CPUS_ENV}) or more memory if it repeats."
                ) from error
            for task in remaining:
                pending.append(executor.submit(_call, fn, task))
                break
            yield result
        finished = True
    finally:
        if finished:
            executor.shutdown(wait=True)
        else:
            # an error or an early close: waiting would block on workers that hang, and hide the error
            for process in list((executor._processes or {}).values()):
                process.terminate()
            executor.shutdown(wait=False, cancel_futures=True)
        _shared = _UNSET
