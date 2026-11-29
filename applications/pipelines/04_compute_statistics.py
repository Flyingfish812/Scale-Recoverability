"""Produce every statistic the paper reports.

Each producer in ``applications/statistics`` writes one artifact under ``artifacts/statistics``; this module runs them in dependency order so that the whole statistics layer can be rebuilt with one command. Producers are independent Python programs, so a failure is reported but does not stop the remaining steps, and the exit status of the whole run is non-zero if any of them
failed.

Prerequisites
    trained runs under artifacts/ (see applications/pipelines/03_train_estimators.py)
    the POD bases under artifacts/pod_bases/
             (see applications/pipelines/02_build_pod_bases.py)

Pipeline
    previous  applications/pipelines/03_train_estimators.py this step writes artifacts/statistics/
    next      applications/pipelines/05_make_figures.py

Outputs
    artifacts/statistics/*.json  (one file per producer, see the docstrings)
    artifacts/statistics/sensor_family/*.csv

Usage
    python applications/pipelines/04_compute_statistics.py
    python applications/pipelines/04_compute_statistics.py --only band_error_decomposition
    python applications/pipelines/04_compute_statistics.py --list
    python applications/pipelines/04_compute_statistics.py --sequential
"""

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
    "applications.statistics.analytical_benchmark",
    "applications.statistics.band_denominator_check",
    "applications.statistics.band_energy_quantiles",
    "applications.statistics.band_error_correlation",
    "applications.statistics.band_error_decomposition",
    "applications.statistics.band_error_records",
    "applications.statistics.band_pod_energy_sensitivity",
    "applications.statistics.band_structure_panels",
    "applications.statistics.blocked_holdout",
    "applications.statistics.blocked_task_error",
    "applications.statistics.boundary_protocol_check",
    "applications.statistics.boundary_sensitivity",
    "applications.statistics.budget_cells",
    "applications.statistics.budget_selection",
    "applications.statistics.equal_ger_pairs",
    "applications.statistics.excess_error_recompute",
    "applications.statistics.failure_ger_u_control",
    "applications.statistics.failure_protocol",
    "applications.statistics.fourier_band_baseline",
    "applications.statistics.full_domain_check",
    "applications.statistics.ga_case_search",
    "applications.statistics.ger_band_correlation",
    "applications.statistics.level_sensitivity",
    "applications.statistics.linear_band_attribution",
    "applications.statistics.low_ger_analysis",
    "applications.statistics.marginal_gain",
    "applications.statistics.marginal_gain_interval",
    "applications.statistics.mode_scale_energy",
    "applications.statistics.noise_propagation",
    "applications.statistics.paired_model_comparison",
    "applications.statistics.physical_case_panels",
    "applications.statistics.protocol_fix_audit",
    "applications.statistics.rank_reference_estimator_frames",
    "applications.statistics.rank_scan_summary",
    "applications.statistics.representation_task_error",
    "applications.statistics.same_snapshot_pairs",
    "applications.statistics.scale_conditioned_failure",
    "applications.statistics.scoh_vs_sfull",
    "applications.statistics.seed_stability",
    "applications.statistics.sensor_family_summary",
    "applications.statistics.sensor_noise_phase",
    "applications.statistics.state_scale_requirement",
    "applications.statistics.statistical_unit_check",
    "applications.statistics.sufficiency_audit",
    "applications.statistics.task_error_algebra",
    "applications.statistics.task_failure_check",
    "applications.statistics.task_truncation_curves",
    "applications.statistics.temporal_dependence",
    "applications.statistics.three_paths",
    "applications.statistics.threshold_sensitivity",
    "applications.statistics.tolerance_ladder",
    "applications.statistics.transform_symmetry_check",
    "applications.statistics.truncation_reference_audit",
    "applications.statistics.truncation_truth_vs_pred",
    "applications.statistics.wavelet_family_sensitivity",
    "applications.statistics.within_config_physics_bootstrap",
]

# : Producers that evaluate one configuration per worker accept a worker count;
# : passing it keeps the reproduction within minutes instead of hours.
WORKER_FLAG = {
    "applications.statistics.paired_model_comparison": "--jobs",
    "applications.statistics.scoh_vs_sfull": "--jobs",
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
