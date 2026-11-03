"""AGENTS.md 실험 불변식 중 기계적으로 검사되는 것 (docs/experiment.md 2-3절)."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "roadleak"
STEP10 = {"step10.py"}  # baseline 채움 z′를 만들 수 있는 유일한 모듈
BASELINE = re.compile(r"z_prime|zprime|baseline_(fill|imputation)", re.IGNORECASE)
# quantus.ROAD 클래스 사용 (noisy_linear_imputation 함수는 허용)
QUANTUS_ROAD = re.compile(r"quantus\.ROAD\b|from\s+quantus\s+import\s+[^\n]*\bROAD\b")


def _sources():
    return [p for p in SRC.rglob("*.py")]


def test_baseline_fill_only_in_step10():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if p.name not in STEP10 and BASELINE.search(p.read_text())
    ]
    assert not bad, f"baseline 채움 z′는 Step 10 코드에서만 만든다 (눈가림): {bad}"


def test_no_quantus_road_class():
    bad = [str(p.relative_to(SRC)) for p in _sources() if QUANTUS_ROAD.search(p.read_text())]
    assert not bad, f"quantus.ROAD 결과는 점수로 쓰지 않는다 (2절): {bad}"
