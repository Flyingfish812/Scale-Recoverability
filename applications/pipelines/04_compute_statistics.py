"""Produce every statistic the paper reports."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luna.core.progress import track  # noqa: E402

PRODUCERS = [
    "applications.statistics.band_energy_quantiles",
    "applications.statistics.band_error_decomposition",
    "applications.statistics.band_error_records",
    "applications.statistics.band_structure_panels",
    "applications.statistics.blocked_holdout",
    "applications.statistics.boundary_sensitivity",
    "applications.statistics.budget_cells",
    "applications.statistics.component_contrast",
    "applications.statistics.failure_ger_u_control",
    "applications.statistics.failure_protocol",
    "applications.statistics.level_sensitivity",
    "applications.statistics.linear_band_attribution",
    "applications.statistics.marginal_gain_interval",
    "applications.statistics.marginal_gain_mechanism",
    "applications.statistics.mode_scale_energy",
    "applications.statistics.paired_task_error",
    "applications.statistics.physical_case_panels",
    "applications.statistics.truncation_reference_audit",
    "applications.statistics.rank_reference_estimator_frames",
    "applications.statistics.scale_conditioned_failure",
    "applications.statistics.temporal_dependence",
    "applications.statistics.state_scale_requirement",
    "applications.statistics.statistical_unit_check",
    "applications.statistics.sufficiency_audit",
    "applications.statistics.task_error_algebra",
    "applications.statistics.task_failure_check",
    "applications.statistics.task_truncation_curves",
    "applications.statistics.threshold_sensitivity",
    "applications.statistics.transform_symmetry_check",
    "applications.statistics.truncation_truth_vs_pred",
    "applications.statistics.wavelet_family_sensitivity",
]

# : Producers that evaluate one configuration per worker accept a worker count;
# : passing it keeps the reproduction within minutes instead of hours.
WORKER_FLAG = {
    "applications.statistics.failure_ger_u_control": "--jobs",
}


def run(module: str, workers: int) -> tuple[str, int, float]:
    """Run one producer in its own process and report its status."""
    command = [sys.executable, "-u", "-m", module]
    if module in WORKER_FLAG:
        command += [WORKER_FLAG[module], str(workers)]
    start = time.time()
    print(f"\n{'=' * 70}\n  {module}\n{'=' * 70}", flush=True)
    completed = subprocess.run(
        command, cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"},
    )
    return module, completed.returncode, time.time() - start



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", default=None,
                        help="run only the producers whose module name contains one of these")
    parser.add_argument("--list", action="store_true", help="list the producers and exit")
    parser.add_argument("--sequential", action="store_true",
                        help="run one producer at a time (default: two at a time)")
    parser.add_argument("--jobs", type=int, default=2, help="concurrent producers")
    parser.add_argument("--workers", type=int, default=0,
                        help="workers inside a producer (0 = a quarter of the cores)")
    args = parser.parse_args()

    workers = args.workers or max(1, (os.cpu_count() or 4) // 4)

    if args.list:
        for module in PRODUCERS:
            print(module)
        return 0

    selected = PRODUCERS
    if args.only:
        selected = [m for m in PRODUCERS
                    if any(name in m.rsplit(".", 1)[-1] for name in args.only)]
        if not selected:
            raise SystemExit(f"no producer matches {args.only}")

    start = time.time()
    print(f"== computing statistics: {len(selected)} producers, "
          f"{workers} workers each")
    if args.sequential or args.jobs <= 1:
        results = [run(module, workers)
                   for module in track(selected, total=len(selected), label="producers")]
    else:
        from concurrent.futures import as_completed

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run, module, workers): module for module in selected}
            finished = track(as_completed(futures), total=len(futures), label="producers")
            results = [future.result() for future in finished]

    failed = [module for module, code, _ in results if code != 0]
    print(f"\n[{'OK' if not failed else 'FAILED'}] {len(results) - len(failed)}"
          f"/{len(results)} producers succeeded ({time.time() - start:.1f}s)")
    for module, _, duration in results:
        print(f"   {duration:7.1f}s  {module}")
    for module in failed:
        print(f"   failed: {module}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
