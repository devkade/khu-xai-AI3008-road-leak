"""AGENTS.md 실험 불변식 중 기계적으로 검사되는 것 (docs/experiment.md 2-3절)."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "roadleak"
STEP7 = "step7"  # actual imputation을 만들 수 있는 유일한 모듈(step7.py 또는 step7/)
ACTUAL = re.compile(
    r"actual_imp|z_act|placebo|leaked_part_scale|leak_scale|z_prime|zprime|baseline_(fill|imputation)",
    re.IGNORECASE,
)
# quantus.ROAD 클래스 사용 (noisy_linear_imputation 함수는 허용)
QUANTUS_ROAD = re.compile(r"quantus\.ROAD\b|from\s+quantus\s+import\s+[^\n]*\bROAD\b")


def _sources():
    return [p for p in SRC.rglob("*.py")]


def _in_step7(p):
    rel = p.relative_to(SRC)
    return rel.parts[0] in (STEP7, f"{STEP7}.py")


def test_actual_imputation_only_in_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if not _in_step7(p) and ACTUAL.search(p.read_text())
    ]
    assert not bad, f"actual imputation과 placebo 채움은 Step 7 코드에서만 만든다 (3.2절): {bad}"


def test_no_quantus_road_class():
    bad = [str(p.relative_to(SRC)) for p in _sources() if QUANTUS_ROAD.search(p.read_text())]
    assert not bad, f"quantus.ROAD 결과는 점수로 쓰지 않는다 (2절): {bad}"
