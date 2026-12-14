"""Regenerate every figure of the paper."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    # main text, in figure order
    "fig01_workflow.py",
    "fig02_systems.py",
    "fig03_scale_structure.py",
    "fig04_energy_task.py",
    "fig05_rank_reference.py",
    "fig06_case_fields.py",
    "fig07_case_mechanism.py",
    "fig08_attribution.py",
    # printed Figures 9 and 10 keep their historical file names
    "fig10_risk.py",
    "fig09_field_vs_task.py",
    # supplementary material, in figure order
    "figS02_budget_matrix.py",
    "figS03_sensitivity.py",
]

#: Importing any of these puts a computation inside a drawing script.
COMPUTE_MODULES = (
    "scipy", "pywt", "torch",
    "features.training", "luna.wavelet", "luna.core", "luna.data", "luna.models",
    "applications.statistics",
)

#: Writing these means the script produces statistics instead of drawing them.
FORBIDDEN_WRITES = ("write_text", "json.dump", "savez", "savez_compressed", "savetxt")


def check_source(path: Path) -> list[str]:
    """Report every compute-layer dependency a figure script has grown."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in COMPUTE_MODULES or any(
                        alias.name.startswith(module + ".")
                        for module in COMPUTE_MODULES):
                    problems.append(f"imports {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module == module or node.module.startswith(module + ".")
                   for module in COMPUTE_MODULES):
                problems.append(f"imports {node.module} (line {node.lineno})")
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in FORBIDDEN_WRITES:
                problems.append(f"writes with {name}() (line {node.lineno})")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", default=None,
                        help="run only the named scripts")
    parser.add_argument("--check", action="store_true",
                        help="verify that the figure scripts only draw, then stop")
    args = parser.parse_args()

    if args.check:
        ok = True
        for name in SCRIPTS:
            problems = check_source(HERE / name)
            if problems:
                ok = False
                print(f"  [!] {name}")
                for problem in problems:
                    print(f"        {problem}")
            else:
                print(f"  [ok] {name}")
        print("[check] every figure script draws from artifacts only"
              if ok else "[check] a figure script computes; move that part into "
                          "applications/statistics")
        return 0 if ok else 1

    scripts = args.only or SCRIPTS
    ok = True
    for name in scripts:
        path = HERE / name
        print(f"\n{'=' * 60}\n  {name}\n{'=' * 60}")
        if subprocess.run([sys.executable, str(path)]).returncode != 0:
            ok = False
            print(f"  [!] {name} failed")
    print("\n[done] all scripts finished" + ("" if ok else " (some failed)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
