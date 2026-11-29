"""Regenerate every figure of the paper.

Each module in this directory draws one figure, or one group of figures, from the
artifacts written by the statistics layer, and writes a vector PDF into
``artifacts/figures``. The registry below lists the scripts in the order of the
paper, main text first and supplementary material after it. ``style.py`` fixes the
shared publication style and ``records.py`` loads the artifact records.

Drawing and computing are separate on purpose: a figure script reads artifacts and
draws them, so a layout change costs one rerun and cannot change the data. The
producers live in ``applications/statistics``; ``--check`` verifies that no figure
script has grown a compute layer again (it reads a run, imports a wavelet or
training module, or writes a statistics file).

Publishing the PDFs into the paper tree is a separate, explicit step
(``applications/figures/publish_figures.py``), so the repository itself never
contains generated output.

Usage
    python applications/figures/make_all_figures.py
    python applications/figures/make_all_figures.py --only fig07_where_the_error_sits.py
    python applications/figures/make_all_figures.py --check
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    # main text, in figure order
    "fig01_object.py",
    "fig02_band_structure.py",
    "fig03_rank_reference.py",
    "fig04_physical_case.py",
    "fig05_three_paths.py",
    "fig06_field_vs_task.py",
    "fig07_where_the_error_sits.py",
    # supplementary material, in figure order
    "figS01_analytical_anchor.py",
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
