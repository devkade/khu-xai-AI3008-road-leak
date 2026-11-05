"""AGENTS.md 실험 불변식 중 기계적으로 검사되는 것 (docs/experiment.md 2-3절)."""
import ast
import io
import re
import tokenize
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "roadleak"
STEP7 = "step7"  # actual imputation을 만들 수 있는 유일한 모듈(step7.py 또는 step7/)
# `counterfactual_imputation` contains "actual_imp", and the lock schema legitimately names the locked value
# `placebo_size_rule`. Both identifiers are excluded on purpose; everything else with these words is banned.
ACTUAL = re.compile(
    r"(?<!counterf)actual_imp|z_act|placebo(?!_size_rule)|leaked_part_scale|leak_scale|z_prime|zprime|baseline_(fill|imputation)",
    re.IGNORECASE,
)
# quantus.ROAD 클래스 사용 (noisy_linear_imputation 함수는 허용)
QUANTUS_ROAD = re.compile(r"quantus\.ROAD\b|from\s+quantus\s+import\s+[^\n]*\bROAD\b")


def _sources():
    return [p for p in SRC.rglob("*.py")]


def _code_only(text: str) -> str:
    """The source with string literals and comments blanked out, spacing kept.

    The bans below are about identifiers: a name in a string cannot build an imputation. `provenance/prereg.py`
    legitimately names the locked value `placebo_size_rule`, and that must not read as placebo-building code.
    """
    lines = [list(line) for line in text.splitlines(keepends=True)]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type not in (tokenize.STRING, tokenize.COMMENT):
                continue
            (sr, sc), (er, ec) = tok.start, tok.end
            for row in range(sr, er + 1):
                chars = lines[row - 1]
                start = sc if row == sr else 0
                end = ec if row == er else len(chars) - (1 if chars and chars[-1] == "\n" else 0)
                for col in range(start, min(end, len(chars))):
                    if chars[col] != "\n":
                        chars[col] = " "
    except (tokenize.TokenError, IndentationError):
        return text
    return "".join("".join(line) for line in lines)


def _in_step7(p):
    rel = p.relative_to(SRC)
    return rel.parts[0] in (STEP7, f"{STEP7}.py")


def test_actual_imputation_only_in_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if not _in_step7(p) and ACTUAL.search(_code_only(p.read_text()))
    ]
    assert not bad, f"actual imputation과 placebo 채움은 Step 7 코드에서만 만든다 (3.2절): {bad}"


def test_no_quantus_road_class():
    bad = [str(p.relative_to(SRC)) for p in _sources() if QUANTUS_ROAD.search(_code_only(p.read_text()))]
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
        if not _in_step7(p) and any(m.startswith("roadleak.step7") for m in _imports(p))
    ]
    assert not bad, f"step7 밖의 코드가 step7을 import한다 (눈가림): {bad}"


def test_nli_solver_is_imported_only_by_imputation_and_step7():
    bad = [
        str(p.relative_to(SRC))
        for p in _sources()
        if p.relative_to(SRC).parts[0] not in ("imputation", STEP7) and any("imputation._nli" in m for m in _imports(p))
    ]
    assert not bad, f"풀이 함수(_nli)는 imputation과 step7만 쓴다: {bad}"
