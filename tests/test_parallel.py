"""roadleak.parallel and its users give the one-process result for any worker count, and fail loudly, never hang."""

import os
import signal
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_info

from roadleak import parallel
from roadleak.attribution.model_free import (
    shortcut_area,
    shortcut_border,
    shortcut_first_map,
)
from roadleak.scoring.key import AttributionMaps
from roadleak.steps import step8_analysis, step8_shapes
from roadleak.steps.step2_exposure import mean_leak_to_noise
from roadleak.types import ShortcutDescriptor

# Off Linux ordered_map runs every task in this process, so a test of the workers would test the caller instead.
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="workers fork only on Linux")


def scaled(shared, task):
    return shared["scale"](task) + shared["offset"]


def test_results_come_back_in_task_order_for_any_worker_count():
    # A lambda and a lock cannot be pickled: the workers must inherit `shared`, not receive it.
    shared = {"scale": lambda t: t * 3, "offset": 1, "lock": threading.Lock()}
    tasks = list(range(37))  # more than two in flight per worker, so later tasks are submitted as results return
    expected = [t * 3 + 1 for t in tasks]
    for workers in (1, 2, 5, 64):
        assert list(parallel.ordered_map(scaled, shared, tasks, workers=workers)) == expected


def fails_on_seven(_shared, task):
    if task == 7:
        raise ValueError("task 7 is broken")
    return task


def test_an_exception_in_a_worker_reaches_the_caller():
    with pytest.raises(ValueError, match="task 7 is broken"):
        list(parallel.ordered_map(fails_on_seven, None, range(20), workers=3))


def dies_on_three(_shared, task):
    if task == 3:
        os.kill(os.getpid(), signal.SIGKILL)  # what the out-of-memory killer does
    return task


@linux_only
def test_a_killed_worker_stops_the_call_instead_of_hanging():
    with pytest.raises(parallel.ParallelError, match="worker process died"):
        list(parallel.ordered_map(dies_on_three, None, range(10), workers=2))
    # The next call starts clean.
    assert list(parallel.ordered_map(scaled, {"scale": int, "offset": 0}, range(4), workers=2)) == [0, 1, 2, 3]


def test_closing_early_releases_the_workers():
    results = parallel.ordered_map(scaled, {"scale": int, "offset": 0}, range(50), workers=3)
    assert next(results) == 0
    results.close()
    assert list(parallel.ordered_map(scaled, {"scale": int, "offset": 5}, range(3), workers=3)) == [5, 6, 7]


def thread_counts(_shared, _task):
    return torch.get_num_threads(), max((pool["num_threads"] for pool in threadpool_info()), default=1)


@linux_only
def test_each_worker_runs_its_thread_pools_with_one_thread():
    """n workers that each inherit the job's thread count would start n times the CPUs the job was given."""
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        assert set(parallel.ordered_map(thread_counts, None, range(6), workers=2)) == {(1, 1)}
        assert torch.get_num_threads() == 3  # the caller keeps its own threads
    finally:
        torch.set_num_threads(before)


@linux_only
def test_the_worker_count_follows_the_environment_or_the_cpus_given(monkeypatch):
    monkeypatch.delenv(parallel.CPUS_ENV, raising=False)
    assert parallel.cpu_count() == len(os.sched_getaffinity(0))
    monkeypatch.setenv(parallel.CPUS_ENV, "3")
    assert parallel.cpu_count() == 3
    for bad in ("0", "-2", "many", ""):
        monkeypatch.setenv(parallel.CPUS_ENV, bad)
        with pytest.raises(parallel.ParallelError, match=parallel.CPUS_ENV):
            parallel.cpu_count()


@pytest.mark.parametrize(("n", "parts"), [(0, 4), (1, 4), (7, 3), (1000, 16), (5, 5), (3, 100)])
def test_blocks_cover_every_item_once_in_order(n, parts):
    spans = parallel.blocks(n, parts)
    assert [i for start, stop in spans for i in range(start, stop)] == list(range(n))
    assert len(spans) <= parts and all(stop > start for start, stop in spans)


def test_exposure_means_do_not_depend_on_the_worker_count(pairs):
    rng = np.random.default_rng(3)
    rankings = {"model_free": shortcut_first_map(pairs[0].descriptor), "per_photo": rng.random((len(pairs), 1024))}
    runs = [mean_leak_to_noise(pairs, rankings, (3, 10, 14, 30), sigma=0.01, tie_seed=0, workers=w)
            for w in (1, 2, 3)]
    assert runs[1] == runs[0] and runs[2] == runs[0]


def test_step8_leak_sizes_do_not_depend_on_the_worker_count(pairs, monkeypatch):
    """Two negative controls share their control maps, which are measured once and placed under both models."""
    rng = np.random.default_rng(5)
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    controls = [AttributionMaps("shortcut_first", np.tile(shortcut_first_map(descriptor), (len(pairs), 1))),
                AttributionMaps("random", rng.random((len(pairs), 1024)))]
    saved = {
        "m0": [AttributionMaps(name, rng.random((len(pairs), 1024))) for name in ("saliency", "grad_cam")],
        "m1": [AttributionMaps(name, rng.random((len(pairs), 1024))) for name in ("saliency", "grad_cam")],
        "n0": controls, "n1": controls,
    }
    monkeypatch.setattr(step8_analysis, "load_rankings", lambda _run, model_id: saved[model_id])
    models = [SimpleNamespace(id=i, role=role) for i, role in
              (("m0", step8_analysis.MAIN), ("m1", step8_analysis.MAIN),
               ("n0", step8_analysis.NEGATIVE), ("n1", step8_analysis.NEGATIVE))]
    map_hashes = {(model_id, item.name): item.sha256 for model_id, items in saved.items() for item in items}
    v1 = {"tie_seed": 0, "sigma": 0.01}
    runs = [step8_analysis._leak_sizes(None, models, ("saliency", "grad_cam"), pairs, (5, 14, 30), descriptor, v1,
                                       map_hashes, workers=w) for w in (1, 2, 3)]
    for sizes, erased in runs[1:]:
        assert erased == runs[0][1]
        for role, by_name in runs[0][0].items():
            for name, frame in by_name.items():
                pd.testing.assert_frame_equal(sizes[role][name], frame, check_exact=True)
    shortcut = runs[0][0][step8_analysis.NEGATIVE]["shortcut_first"]
    assert list(shortcut.model_id) == ["n0"] * len(pairs) + ["n1"] * len(pairs)
    assert runs[0][1]["cells"] > 0  # k=30 erases the whole 12x12 patch with the shortcut-first map


def test_step8_shape_geometry_does_not_depend_on_the_worker_count(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    map_sets = [np.tile(shortcut_first_map(descriptor), (len(pairs), 1)),
                np.random.default_rng(7).random((len(pairs), 1024))]
    area, border = shortcut_area(descriptor), shortcut_border(descriptor)
    runs = [step8_shapes._geometry(pairs, map_sets, (2, 5, 14), 0, area, border, workers=w) for w in (1, 2, 3)]
    for run in runs[1:]:
        np.testing.assert_equal(run, runs[0])  # NaN shares compare equal here
