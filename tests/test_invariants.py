"""AGENTS.md 실험 불변식 중 기계적으로 검사되는 것 (docs/experiment.md 2-3절)."""
import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "roadleak"
STEP7 = ("steps", "step7")  # actual imputation을 만들 수 있는 유일한 모듈(steps/step7.py 또는 steps/step7/)
# `counterfactual_imputation` contains "actual_imp"; `placebo_size_rule` (a locked value) and `placebo_flat` (the
# verdict reads that control's interval) are names, not code that builds a fill. Those three are excluded on purpose.
ACTUAL = re.compile(
    r"(?<!counterf)actual_?imp|z_act|placebo(?!(?:_size_rule|_flat)\b)|leaked_part_scale|leak_scale|z_prime|zprime|baseline_(fill|imputation)",
    re.IGNORECASE,
)
# quantus.ROAD 클래스 사용 (noisy_linear_imputation 함수는 허용)
QUANTUS_ROAD = re.compile(r"quantus\.ROAD\b|from\s+quantus\s+import\s+[^\n]*\bROAD\b")
# These exact strings name registered values, saved scores or the figure. The exemption never applies to code names.
METADATA_STRINGS = {
    "imputation/__init__.py": {"roadleak.steps.step7"},  # name checked by the runtime constructor guard
    "provenance/record.py": {"actual|placebo|response"},  # the guard that keeps these keys out of pre-Step-7 records
    "steps/step7_run.py": {"leaked_part_scales"},
    "steps/step8_analysis.py": {"leaked_part_scales", "placebo", "scale_one_minus_placebo"},
    "steps/step8_run.py": {"placebo", "Leaked part scale (× marks placebo at scale 1)"},
}
SEALED_MODULE = re.compile(r"^roadleak\.steps\.(?:step7(?:\.|$))")


def _sources():
    return [p for p in SRC.rglob("*.py")]


def _in_step7(p):
    rel = p.relative_to(SRC)
    return rel.parts[:2] in (STEP7, (STEP7[0], f"{STEP7[1]}.py"))


def _fill_names(source: str, metadata=()) -> set[str]:
    """Scan code names and string literals, including names passed to dynamic attribute/import calls."""
    seen = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value not in metadata and (ACTUAL.search(node.value) or SEALED_MODULE.search(node.value)):
                seen.add(node.value)
            continue
        for field in ("id", "name", "asname", "arg", "attr", "module"):
            value = getattr(node, field, None)
            if isinstance(value, str) and ACTUAL.search(value):
                seen.add(value)
    return seen


def test_actual_imputation_only_in_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if not _in_step7(p) and _fill_names(p.read_text(encoding="utf-8"), METADATA_STRINGS.get(p.relative_to(SRC).as_posix(), ()))
    ]
    assert not bad, f"actual imputation과 placebo 채움은 Step 7 코드에서만 만든다 (3.2절): {bad}"


def test_fill_name_check_allows_metadata_and_flags_constructors():
    assert not _fill_names('scales = v1["leaked_part_scales"]\ncontrol_label = summary["placebo"]\n',
                           {"leaked_part_scales", "placebo"})
    assert _fill_names("z_act = ActualImputation(lock, scale)\ncontrol = PlaceboImputation(lock)\n") == {
        "z_act", "ActualImputation", "PlaceboImputation",
    }
    attack = 'getattr(runner, "ActualImputation")\nimportlib.import_module("roadleak.steps." "step7.imputations")'
    assert _fill_names(attack, {"leaked_part_scales", "placebo"}) == {
        "ActualImputation", "roadleak.steps.step7.imputations",
    }


def test_no_quantus_road_class():
    bad = [str(p.relative_to(SRC)) for p in _sources() if QUANTUS_ROAD.search(p.read_text())]
    assert not bad, f"quantus.ROAD 결과는 점수로 쓰지 않는다 (2절): {bad}"


def _imports(path):
    tree = ast.parse(path.read_text())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            names.add(mod)
            names |= {f"{mod}.{a.name}" for a in n.names}
    return names


def test_nothing_outside_step7_imports_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if not _in_step7(p) and any(m.startswith("roadleak.steps.step7") for m in _imports(p))
    ]
    assert not bad, f"step7 밖의 코드가 step7을 import한다 (눈가림): {bad}"


def test_nli_solver_is_imported_only_by_imputation_and_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if p.relative_to(SRC).parts[0] != "imputation" and not _in_step7(p) and any("imputation._nli" in m for m in _imports(p))
    ]
    assert not bad, f"풀이 함수(_nli)는 imputation과 step7만 쓴다: {bad}"


def test_the_placebo_exclusion_does_not_hide_longer_names():
    assert ACTUAL.search("placebo_flat_x") and ACTUAL.search("placebo_size_rule2")
    assert not ACTUAL.search("is_placebo_flat") and not ACTUAL.search("placebo_size_rule")


def test_the_toolkit_does_not_import_the_steps():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if p.relative_to(SRC).parts[0] != "steps" and any(m.startswith("roadleak.steps") for m in _imports(p))
    ]
    assert not bad, f"steps/ 밖의 도구가 Step 모듈을 import한다 (AGENTS.md 코드 구조): {bad}"


def test_only_the_extensions_import_the_extensions():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if p.relative_to(SRC).parts[0] != "extensions" and any(m.startswith("roadleak.extensions") for m in _imports(p))
    ]
    assert not bad, f"주 조건 코드가 확장 shortcut을 import한다 (docs/experiment.md 3.4): {bad}"
