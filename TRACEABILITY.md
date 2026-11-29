# TRACEABILITY — paper objects ↔ source code

This file maps every object of the paper to the code that produces it: which module writes a statistic, which artifact holds it, and which figure, table or section consumes it.

The paper is *Multiscale recoverability in sparse-sensor flow reconstruction*. Its LaTeX sources and the numerical fact layer (`data/paper_facts.yaml`) live with the paper sources, not in this repository; everything on the code side is here.

## 1. Pipeline

```
raw data           data/*.npy                        ← public datasets (§4)
reconstruction     artifacts/pod_bases/, artifacts/<estimator runs>/
statistics         artifacts/statistics/*.json       ← one producer per statistic
figures            artifacts/figures/*.pdf           ← one script per figure
paper objects      main figures 1–7, supplementary figures S1–S3, and the
                   tables of the main text and of the supplement
```

| Step | Entry point | Writes |
|---|---|---|
| 00 | `features/sensors/incremental_masks.py` | the sensor masks under `masks2/` and `masks_families/` |
| 01 | `applications/pipelines/01_prepare_data.py` | checks the raw arrays under `data/` |
| 02 | `applications/pipelines/02_build_pod_bases.py` | `artifacts/pod_bases/<dataset>/pod_base_bundle.npz` |
| 03 | `applications/pipelines/03_train_estimators.py` | the estimator runs under `artifacts/` |
| 04 | `applications/pipelines/04_compute_statistics.py` | `artifacts/statistics/` |
| 05 | `applications/pipelines/05_make_figures.py` | `artifacts/figures/` |

Each step can be run on its own; `--list` on step 04 shows the statistics it
runs, `--only` on step 05 runs a subset of the figure scripts. The pipeline never writes into the tracked tree. Step 00 draws one candidate set per family from the seeds listed in `features/sensors/mask_registry.py`, and `--exclude-cylinder-body` drops candidates inside the cylinder section, where the field is identically zero.

## 2. Figures

Each script draws one figure from the artifacts of the statistics layer and writes a vector PDF into `artifacts/figures/`. The paper's figure number, the file name and the artifacts it reads:

| Paper figure | Script | Reads |
|---|---|---|
| main 1 | `fig01_object.py` | the reference snapshots; draws the physical systems and the workflow strip |
| main 2 | `fig02_band_structure.py` | `band_energy_quantiles.json`, `mode_scale_energy.json`, `task_truncation_curves.json` |
| main 3 | `fig03_rank_reference.py` | `rank_reference_estimator_frames.json` |
| main 4 | `fig04_physical_case.py` | `physical_case_record.json`, `physical_case_spectrum.json` |
| main 5 | `fig05_three_paths.py` | `three_paths_audit.json` |
| main 6 | `fig06_field_vs_task.py` | `failure_protocol.json`, `scale_conditioned_failure.json`, `band_error_correlation.json`, `statistical_unit_audit.json` |
| main 7 | `fig07_where_the_error_sits.py` | `linear_band_attribution.json`, `marginal_gain_audit.json`, `truncation_truth_vs_pred.json` |
| S1 | `figS01_analytical_anchor.py` | `analytical_benchmark.json` |
| S2 | `figS02_budget_matrix.py` | `budget_cells.json` |
| S3 | `figS03_sensitivity.py` | `threshold_sensitivity.json`, `level_sensitivity.json`, `wavelet_family_sensitivity.json`, `boundary_sensitivity.json`, `transform_symmetry_check.json`, `band_pod_energy_sensitivity.json` |

`make_all_figures.py` runs the ten scripts above in paper order. `style.py` holds the shared publication style, `records.py` the record views the figure scripts share, and `publish_figures.py` copies the PDFs into the directory that holds the paper sources. The graphical abstract is drawn separately: `ga_case_search.py` selects the case, `ga_graphical_abstract.py` draws the field panels and `ga_compose.py` assembles the final layout.

## 3. Statistics

Every statistic of the paper is one JSON file under `artifacts/statistics/`, written by the module of the same name in `applications/statistics/`. The table gives, for each producer, the artifact it writes and what it computes; the numbers themselves are registered with their source in the paper's fact layer.

Two tracked inputs fix the normalisation. `configs/task_scales.json` holds the task scale `s_J` of each task and dataset, the population standard deviation over the frames the estimator was fitted on, fixed before any test error is seen. `configs/tasks.yaml` names the task quantities and their roles.

| Producer | Artifact | Computes |
|---|---|---|
| `analytical_benchmark.py` | `analytical_benchmark.json` | Analytical multiscale benchmark: does the index recover the prescribed scales? |
| `band_denominator_check.py` | `band_denominator_check.json`, `.csv`, `tables/*.tex` | Stability of the band norms used as denominators of the band errors. |
| `band_energy_quantiles.py` | `band_energy_quantiles.json` | Band energy distribution of the reference fields: how much of the field sits where. |
| `band_error_correlation.py` | `band_error_correlation.json` | How much the five band errors have in common, computed once and stored. |
| `band_error_decomposition.py` | `band_error_decomposition.json` | Band-wise error decomposition of every trained reconstruction. |
| `band_error_records.py` | `band_error_records.json` | Full band-error record set: every configuration, every test snapshot. |
| `band_pod_energy_sensitivity.py` | `band_pod_energy_sensitivity.json` | How much does the band-POD energy threshold move the coherent-only count? |
| `band_structure_panels.py` | `band_structure_panels.npz`, `band_structure_diagnostics.json` | The wavelet decomposition behind Fig. 2, computed once and stored. |
| `blocked_holdout.py` | `blocked_holdout_audit.json` | Contiguous-holdout (blocked split) sensitivity of the reconstruction runs. |
| `blocked_task_error.py` | `blocked_task_error.json` | Task errors of the contiguous-holdout windows, split into the two halves. |
| `boundary_protocol_check.py` | `boundary_protocol_audit.json` | Do the task scale requirements survive a change of boundary protocol? |
| `boundary_sensitivity.py` | `boundary_sensitivity.json` | Sensitivity of the scale count to the boundary handling of the transform. |
| `budget_cells.py` | `budget_cells.json`, `noise_band_summary.json` | Per-cell means of the sensor sweep, and the noise comparison at the top budget. |
| `budget_selection.py` | `budget_selection.json` | Pick a sensor budget on the validation split, report the outcome on the test split. |
| `equal_ger_pairs.py` | `equal_ger_pairs.json`, `equal_ger_pairs_strict.json` | Equal-``GER_u`` pairs over the full 42,000-configuration search space. |
| `excess_error_recompute.py` | `excess_error_recompute.json` | Excess per-band error of the estimators over the rank-128 truncation. |
| `failure_ger_u_control.py` | `failure_ger_u_control.json` | Separate the component choice from the band decomposition in the failure AUC. |
| `failure_protocol.py` | `failure_protocol.json` | One failure protocol, recomputed end to end, so prose and table cannot diverge. |
| `fourier_band_baseline.py` | `fourier_band_baseline.json`, `fourier_band_baseline.csv` | Fourier spectral baseline. |
| `full_domain_check.py` | `full_domain_audit.json` | Does the task scale requirement survive using the full 640-column domain? |
| `ga_case_search.py` | `ga_case_search.json` | Search the wake record for a matched pair that also looks like a vortex street. |
| `ger_band_correlation.py` | `ger_band_correlation.json` | Correlation between the global error and the per-band errors. |
| `level_sensitivity.py` | `level_sensitivity.json` | Sensitivity of the scale-recoverability index to the wavelet level. |
| `linear_band_attribution.py` | `linear_band_attribution.json` | Signed per-band contributions to a linear task error, and how much they cancel. |
| `low_ger_analysis.py` | `low_ger_analysis.json` | Low-GER share of each estimator's test snapshots. |
| `marginal_gain.py` | `marginal_gain_audit.json` | Marginal value of one more band, whether it can be predicted, and the variance fix. |
| `marginal_gain_interval.py` | `marginal_gain_interval.json` | Paired moving-block intervals for the per-level change in task risk. |
| `mode_scale_energy.py` | `mode_scale_energy.json` | Distribution of POD modal energy across spatial scales. |
| `noise_propagation.py` | `noise_propagation.json` | How measurement noise amplifies the error of each wavelet band. |
| `paired_model_comparison.py` | `paired_model_comparison.json`, `.csv`, `tables/*.tex` | Paired comparison of the two learned estimators on identical inputs. |
| `physical_case_panels.py` | `physical_case_record.json`, `physical_case_spectrum.json`, `physical_case_panels.npz` | The matched physical case of Fig. 4, computed once and stored. |
| `protocol_fix_audit.py` | `protocol_fix_audit.json` | Protocol-fixed test: does observation correction beat the raw model when the |
| `rank_reference_estimator_frames.py` | `rank_reference_estimator_frames.json` | The rank-truncation reference recomputed on the frames the estimators are scored on. |
| `rank_scan_summary.py` | `rank_scan_summary.json` | Aggregate the retained-rank scan into the numbers the sensitivity table prints. |
| `representation_task_error.py` | `representation_task_error.json` | Where the task error comes from: the reduced space or the estimator? |
| `same_snapshot_pairs.py` | `same_snapshot_pairs.json` | Equal-GER pairs taken from the *same* target snapshot. |
| `scale_conditioned_failure.py` | `scale_conditioned_failure.json` | Failure rate conditioned on the reconstruction satisfying *every* band tolerance. |
| `scoh_vs_sfull.py` | `scoh_vs_sfull.json` | Does the coherent-only reading of the scale count agree with the total-error one? |
| `seed_stability.py` | `seed_stability.json` | How much of the scale count is training-seed variation? |
| `sensor_family_summary.py` | `sensor_family_summary.json` | Across-family summary of the sensor-placement study. |
| `sensor_noise_phase.py` | `sensor_noise_phase.json` | Sensor-count / noise phase diagram of the scale-recoverability index. |
| `state_scale_requirement.py` | `state_scale_requirement.json` | Does the number of bands a task needs depend on the flow state? |
| `statistical_unit_check.py` | `statistical_unit_audit.json` | Two statistical checks on the protocol itself; neither retrains anything. |
| `sufficiency_audit.py` | `sufficiency_audit.json` | Experiment 1 and 2 of the necessity program, on reference fields only. |
| `task_error_algebra.py` | `task_error_algebra.json` | What the task operators do to a reconstruction error, written exactly. |
| `task_failure_check.py` | `task_failure_audit.json` | Is there a task-level failure that the global error cannot see? |
| `task_truncation_curves.py` | `task_truncation_curves.json` | Task truncation curves: E_J(k) and E_J(k)/s_J for every live task, with an interval. |
| `temporal_dependence.py` | `temporal_dependence.json`, `tables/temporal_dependence.tex` | Temporal dependence of the flow and the resulting bootstrap block length. |
| `three_paths.py` | `three_paths_audit.json` | Task risk for three paths to the same physical quantity. |
| `threshold_sensitivity.py` | `threshold_sensitivity.json` | Recovery-threshold sensitivity. |
| `tolerance_ladder.py` | `tolerance_ladder.json` | The task-tolerance ladder: which tau_J does each reported failure rate belong to? |
| `transform_symmetry_check.py` | `transform_symmetry_check.json`, `transform_symmetry_check.csv` | Transform-symmetry control experiment. |
| `truncation_reference_audit.py` | `truncation_reference_audit.json`, `truncation_reference_audit.csv` | Accuracy of the POD truncation used as the reconstruction reference. |
| `truncation_truth_vs_pred.py` | `truncation_truth_vs_pred.json` | The two truncation curves side by side: the field's, and the reconstruction's. |
| `wavelet_family_sensitivity.py` | `wavelet_family_sensitivity.json` | Sensitivity of the band errors to the choice of wavelet basis. |
| `within_config_physics_bootstrap.py` | `within_config_physics_bootstrap.json` | Within-configuration correlation of the scale index and the global error with the Laplacian error. |

The tables of the main text and of the supplement quote numbers from these artifacts; a table's quantity names the producer that computes it.

## 4. Data

| Dataset | Local file | Public source | Role |
|---|---|---|---|
| NC | `data/cylinder2d_q1.npy` | ETH Zürich CGL, 2-D unsteady cylinder flow (Gerris, Re = 160); Günther, Gross & Theisel, ACM TOG (2017) | primary: the full reconstruction study |
| RDB | `data/rdb_h5.npy` | PDEBench, 2-D shallow-water radial dam break, doi 10.18419/DARUS-2986 | second field: task definitions, scale requirements and the estimator comparison |
| SST | `data/sst_weekly.npy` | NOAA OISST weekly sea-surface temperature, packaged by the Senseiver dataset, doi 10.5281/zenodo.8290040 | rank adequacy of the POD representation |

You build the sensor masks and the trained runs locally: `features/sensors/incremental_masks.py` draws the masks from their seeds, and `applications/pipelines/03_train_estimators.py` trains the estimators. `scripts/download_data.sh` and `scripts/reproduce_all.sh` list the inputs and the order of the steps.

## 5. Metric conventions

These are the conventions the paper uses; the same definitions are implemented in `luna/` and checked by the unit tests under `tests/`.

- **Band decomposition** — level-4 orthogonal Daubechies-2 wavelet transform with periodisation, giving the bands `A4, W4, W3, W2, W1` from coarse to fine.
- **GER_u** — streamwise-component relative error, `||u - û||₂ / ||u||₂`. The wavelet identity of the paper holds for this quantity, and the analytical benchmark, the matched-pair analysis and all within-configuration correlations use it.
- **GER** — relative error of the full two-component state, `||u_vec - û_vec||₂ / ||u_vec||₂`. The model-level comparisons (estimator table, sensor-count and noise trends, holdout table) use it.
- **E_direct(b)** — relative error of band `b` on the streamwise component.
- **S_full** — number of consecutive bands recovered from the coarsest one whose direct error stays below the tolerance τ. **S_coh** applies the same rule to the POD-dominant band error, where each band is projected onto a band-specific POD basis fitted to the same field the count refers to.
- **Field of the scale diagnostics** — the band error and both counts are evaluated on the streamwise velocity; the two-component state enters the model-level `GER` and the estimators themselves. The POD-dominant basis belongs to the same field as the count.
- **τ** — default tolerance 0.05, with 0.03 and 0.08 as sensitivity values.
- **Model-level and POD-dominant indices** — both are evaluated per reconstruction before averaging; `P_k` is the pass probability `Pr(S_full ≥ k)`.
- **Gappy POD rank** — selected on validation data, capped by the number of scalar observations, `r ≤ m_obs = 2M`.
- **Ridge / MLP** — fixed rank-128 representation, which is underdetermined; the rank rule differs from that of Gappy POD and both are stated in the paper.
- **Splits** — random 70/10/20 for the primary study, contiguous temporal holdout (three placements, 300 held-out snapshots each) for the sensitivity.
- **Noise** — independent Gaussian noise on every scalar observation, with the standard deviation set to `σ` in free-stream-velocity units (`U_∞ = 1`), applied identically to both velocity components; `σ ∈ {0, 0.001, 0.01, 0.1}` spans clean data to a ten-per-cent perturbation of the free-stream speed.

## 6. Generated inputs, and how to rebuild them

The raw arrays, the derived arrays, the sensor masks, the trained models and the artifacts are built locally into git-ignored directories, and the manuscript lives in its own repository. The tracked tree therefore stays code while every reported number remains rebuildable. To rebuild from scratch:

```bash
bash scripts/download_data.sh          # fetch the three public datasets
conda env create -f environment/environment.yml -n luna
bash scripts/reproduce_all.sh          # steps 01-05, writes artifacts/
```

Several producers accept `--verify`, which compares the freshly computed values with the reference values reported in the paper; the reference files appear in the artifacts tree once you have completed a full run.
