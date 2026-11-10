"""Plant one violation at a time in a scratch copy of src/ and require tests/test_invariants.py to fail on it."""

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

REPO = Path(__file__).resolve().parents[4]

VIOLATIONS = {
    "actual imputation word outside step7": ("roadleak/road_extra.py", "def build_actual_imp():\n    return None\n"),
    "placebo word outside step7": ("roadleak/watermark_extra.py", "PLACEBO = 1  # placebo fill built outside step7\n"),
    "quantus.ROAD class used": ("roadleak/quantus_road.py", "import quantus\nscore = quantus.ROAD\n"),
    "code outside step7 imports step7": ("roadleak/ranking_extra.py", "from roadleak.steps.step7 import lock\n"),
    "actual imputation word in a step module beside step7": ("roadleak/steps/step5_extra.py", "z_act = None\n"),
    "a step module beside step7 imports step7": ("roadleak/steps/step5_peek.py", "from roadleak.steps.step7 import selfcheck\n"),
    "the toolkit imports a step module": ("roadleak/ranking_steps.py", "from roadleak.steps import step4_gate\n"),
    "a step module imports an extension shortcut": ("roadleak/steps/step4_extra.py", "from roadleak.extensions import PixelLensShortcut\n"),
    "nli solver imported outside imputation and step7": ("roadleak/ranking_solver.py", "from roadleak.imputation._nli import solve\n"),
}


def run_tests(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(root),
                           str(root / "tests" / "test_invariants.py")], cwd=root, capture_output=True, text=True, check=False)


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("invariants", out)
    base = out / "scratch" / "clean"
    shutil.copytree(REPO / "src", base / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (base / "tests").mkdir()
    shutil.copy(REPO / "tests" / "test_invariants.py", base / "tests" / "test_invariants.py")
    clean = run_tests(base)
    r.check("the untouched copy passes tests/test_invariants.py", clean.returncode == 0, clean.stdout.strip().splitlines()[-1])
    for name, (rel, body) in VIOLATIONS.items():
        case = out / "scratch" / name.replace(" ", "_")
        shutil.copytree(base, case)
        (case / "src" / rel).write_text(body)
        res = run_tests(case)
        r.check(f"violation is caught, {name}", res.returncode != 0, res.stdout.strip().splitlines()[-1])
    (out / "invariants-clean-output.txt").write_text(clean.stdout)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
