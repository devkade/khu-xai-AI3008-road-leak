"""configs/prereg.yaml, the real file: its shape, the names the code reads, and the numbers docs/experiment.md 5절 fixes."""

import re
from pathlib import Path

import pytest
import yaml
from entrypoint_world import STEP_FILLED

from roadleak.provenance.prereg import SOURCE_TAG, Undecided, WrongSourceTag, load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "prereg.yaml"
STATUSES = {"proposal", "source", "decided", "undecided"}
READ = re.compile(
    r"(?:prereg\w*|expected|values|prereg_at\([^)]*\)|DeltaLockValues\([^)]*\))\[\"([a-z_0-9]+)\"\]"
    r"|proposal\(\"([a-z_0-9]+)\"\)"
)


@pytest.fixture(scope="module")
def entries():
    return yaml.safe_load(CONFIG.read_text())


def test_every_entry_has_a_value_a_status_and_a_step(entries):
    for name, entry in entries.items():
        assert set(entry) == {"value", "status", "step"}, name
        assert entry["status"] in STATUSES, name
        assert isinstance(entry["step"], int) and 0 <= entry["step"] <= 9, name


def test_a_value_is_null_exactly_when_it_is_undecided(entries):
    null = {n for n, e in entries.items() if e["value"] is None}
    assert null == {n for n, e in entries.items() if e["status"] == "undecided"}


def test_the_undecided_values_are_the_ones_a_later_step_fills(entries):
    # main leaves every one of them undecided; a run branch has filled some, as decided, from Step 0 on.
    assert {n: entries[n]["step"] for n in entries if entries[n]["value"] is None}.items() <= STEP_FILLED.items()
    for name, step in STEP_FILLED.items():
        assert entries[name]["step"] == step, name
        assert entries[name]["status"] in {"undecided", "decided"}, name


def test_every_tag_owned_value_has_an_entry(entries):
    assert set(SOURCE_TAG) <= set(entries)


def test_every_name_the_code_reads_has_an_entry(entries):
    sources = [*(ROOT / "src").rglob("*.py"), ROOT / "run_step7.py", *(ROOT / ".agents").rglob("*.py")]
    read = {a or b for p in sources for a, b in READ.findall(p.read_text())}
    read -= {"gate_passed_models"}  # read from lock.json, not from the prereg
    assert read, "the scan found nothing, so the pattern is wrong"
    assert read <= set(entries), sorted(read - set(entries))


def test_the_toy_world_uses_names_that_exist_in_the_real_file(entries):
    import sys

    sys.path.insert(0, str(ROOT / "tests"))
    from lockworld import PREREG

    assert set(PREREG) <= set(entries), sorted(set(PREREG) - set(entries))


def test_the_numbers_5절_fixes(entries):
    value = {n: e["value"] for n, e in entries.items()}
    assert (value["n_main_models"], value["n_negative_control_models"], value["n_pilot_models"]) == (12, 4, 3)
    assert (value["min_main_pass"], value["min_negative_control_pass"]) == (8, 3)
    assert (value["gate_main_min"], value["gate_negative_control_max"]) == (0.8, 0.05)
    assert value["alpha_candidates"] == [0.3, 0.5] and value["alpha_max_clean_drop"] == 0.02
    assert value["ks"] == [*range(1, 31), 35, 40, 45, 50, 60, 70, 80, 90, 99]
    assert (value["sigma"], value["noise_seeds_measure"], value["leaked_part_scales"]) == (0.01, [2, 3], [0.5, 1.0])
    assert (value["bootstrap_draws"], value["interval_alpha_equivalence"], value["interval_alpha_difference"]) == (
        5000, 0.10, 0.05)
    assert value["bootstrap_seed"] == 0 and value["grad_cam_layer"] == "layer4"
    assert value["training"]["epochs"] == 40 and value["watermark_size"] == 12
    assert value["equivalence_bound"] == 0.03 and value["exposure_min_ratio"] == 1.0
    assert value["watermark_size_candidates"] == [8, 12, 16] and value["target_class"] == 3
    assert value["placebo_size_rule"] == {"measure": "l2_total_on_erased"}


def test_the_ranges_do_not_overlap_and_the_noise_seeds_are_separate(entries):
    seeds = entries["train_seeds"]["value"]
    spans = [set(range(a, b + 1)) for a, b in seeds.values()]
    assert sum(len(s) for s in spans) == len(set().union(*spans))
    assert len(spans[0]) == entries["n_main_models"]["value"]
    assert len(spans[1]) == entries["n_negative_control_models"]["value"]
    assert len(spans[2]) == entries["n_pilot_models"]["value"]
    assert entries["noise_seed_selection"]["value"] not in entries["noise_seeds_measure"]["value"]


def test_the_working_copy_reads_step_0_values_and_refuses_the_tag_owned_ones():
    prereg = load(CONFIG)
    assert prereg["gate_main_min"] == 0.8 and prereg["sigma"] == 0.01
    for name in ("alpha", "summary_range_ks", "probability_window", "bootstrap_draws", "dataset_manifest_sha256"):
        with pytest.raises(WrongSourceTag):
            prereg[name]


def test_an_undecided_value_stays_unreadable_from_its_own_tag_until_a_step_fills_it():
    from roadleak.provenance.prereg import Prereg

    # alpha as main ships it; a run branch past Step 3 has it filled.
    config = yaml.safe_load(CONFIG.read_text())
    config["alpha"] = {"value": None, "status": "undecided", "step": STEP_FILLED["alpha"]}
    at_v2 = Prereg.from_bytes(yaml.safe_dump(config).encode(), "tag prereg-v2")
    with pytest.raises(Undecided, match="Step 3"):
        at_v2["alpha"]
    assert Prereg.from_bytes(CONFIG.read_bytes(), "tag prereg-v1")["bootstrap_draws"] == 5000
