"""The import-boundary audit. It runs inside pytest, which pre-commit and CI already call.

B1  only run_step7.py and step7/ itself import roadleak_d.step7
B2  only imputation/ and step7/ import the private solver _nli
B3  quantus is imported only by imputation/_nli.py and step7/selfcheck.py, and never the ROAD class
B4  the float32 cast lives only in scoring/cells.py
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "roadleak_d"
ROOT = PKG.parent
STEP7_OK = ("run_step7",)
QUANTUS_OK = ("roadleak_d/imputation/_nli.py", "roadleak_d/step7/selfcheck.py")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def _imports(tree: ast.AST) -> list[tuple[int, str]]:
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            out += [(n.lineno, mod)] + [(n.lineno, f"{mod}.{a.name}") for a in n.names]
    return out


def check_file(path: Path) -> list[str]:
    rel = _rel(path)
    src = path.read_text()
    tree = ast.parse(src)
    hits: list[str] = []
    in_step7 = rel.startswith("roadleak_d/step7")
    is_runner = Path(rel).stem in STEP7_OK
    for lineno, name in _imports(tree):
        if name.startswith("roadleak_d.step7") and not (in_step7 or is_runner):
            hits.append(f"B1 {rel}:{lineno} imports the sealed package {name}")
        if "_nli" in name and not (in_step7 or rel.startswith("roadleak_d/imputation")):
            hits.append(f"B2 {rel}:{lineno} imports the private solver {name}")
        if name.split(".")[0] == "quantus":
            if rel not in QUANTUS_OK:
                hits.append(f"B3 {rel}:{lineno} imports quantus ({name}); only {QUANTUS_OK} may")
            if "ROAD" in name:
                hits.append(f"B3 {rel}:{lineno} imports the quantus ROAD class ({name})")
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "ROAD":
            hits.append(f"B3 {rel}:{n.lineno} touches a .ROAD attribute")
        if isinstance(n, ast.Attribute) and n.attr == "_nli" and not (in_step7 or rel.startswith("roadleak_d/imputation")):
            hits.append(f"B2 {rel}:{n.lineno} touches ._nli")
    if "float32" in src and rel not in ("roadleak_d/scoring/cells.py",):
        line = next(i + 1 for i, ln in enumerate(src.splitlines()) if "float32" in ln)
        hits.append(f"B4 {rel}:{line} float32 outside scoring/cells.py")
    return hits


def check_tree() -> list[str]:
    files = [*PKG.rglob("*.py"), ROOT / "run_step7.py"]
    return [h for f in files if "__pycache__" not in str(f) for h in check_file(f)]


def quantus_importers() -> list[str]:
    out = []
    for f in PKG.rglob("*.py"):
        if "__pycache__" in str(f):
            continue
        for lineno, name in _imports(ast.parse(f.read_text())):
            if name.split(".")[0] == "quantus":
                out.append(f"{_rel(f)}:{lineno} {name}")
    return out
