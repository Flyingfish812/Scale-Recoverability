# TRACEABILITY — paper objects ↔ source code

This file maps every object of the paper to the code that produces it: which module writes a statistic, which artifact holds it, and which figure, table or section consumes it.

The paper is *Scale recovery and physical task fidelity in flow-field reconstruction from sparse observations*. Its LaTeX sources live with the manuscript, not in this repository; everything on the code side is here.

## 1. Pipeline

```
raw data           data/*.npy                        ← public datasets (§5)
masks              masks2/, masks_families/          ← one draw per sensor family
reconstruction     artifacts/pod_bases/, artifacts/<estimator runs>/
statistics         artifacts/statistics/*.json       ← one producer per statistic
figures            artifacts/figures/*.pdf           ← one script per figure
paper objects      main figures 1–10, supplementary figures 1–2, and the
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

Each script draws one figure from the artifacts of the statistics layer and writes a vector PDF into `artifacts/figures/`. The numbering below is the printed one; the last two main-text scripts keep the file names they were written under, so `fig10_risk.py` draws printed Figure 9 and `fig09_field_vs_task.py` draws printed Figure 10.

| Paper figure | Script | Reads |
|---|---|---|
| main 1 | `fig01_workflow.py` | `physical_case_panels.npz`, `physical_case_record.json` |
| main 2 | `fig02_systems.py` | the dataset registry, `luna/data/registry.py` |
| main 3 | `fig03_scale_structure.py` | `band_structure_panels.npz` |
| main 4 | `fig04_energy_task.py` | `band_energy_quantiles.json`, `task_truncation_curves.json` |
| main 5 | `fig05_rank_reference.py` | `rank_reference_estimator_frames.json` |
| main 6 | `fig06_case_fields.py` | `physical_case_panels.npz`, `physical_case_record.json` |
| main 7 | `fig07_case_mechanism.py` | `physical_case_panels.npz`, `physical_case_record.json` |
| main 8 | `fig08_attribution.py` | `linear_band_attribution.json` |
| main 9 | `fig10_risk.py` | `truncation_truth_vs_pred.json` |
| main 10 | `fig09_field_vs_task.py` | `failure_protocol.json`, `scale_conditioned_failure.json` |
| supplement 1 | `figS02_budget_matrix.py` | `budget_cells.json` |
| supplement 2 | `figS03_sensitivity.py` | `wavelet_family_sensitivity.json`, `threshold_sensitivity.json`, `level_sensitivity.json`, `boundary_sensitivity.json`, `transform_symmetry_check.json` |

`make_all_figures.py` runs the twelve scripts in paper order. `style.py` holds the shared publication style and `records.py` the record views the scripts share; `publish_figures.py` copies the PDFs into a directory outside the repository.

## 3. Statistics

Every statistic of the paper is one JSON file under `artifacts/statistics/`, written by the module of the same name in `applications/statistics/`. Each payload carries its own `config` block, so a number can be traced back to the settings that produced it.

Two tracked inputs fix the normalisation. `configs/task_scales.json` holds the task scale `s_J` of each task and dataset, the population standard deviation over the frames the estimator was fitted on, fixed before any test error is seen. `configs/tasks.yaml` names the task quantities and their roles.

| Producer | Artifact | Computes |
|---|---|---|
| `band_energy_quantiles.py` | `band_energy_quantiles.json` | Band energy distribution of the reference fields: how much of the field sits where. |
| `band_error_decomposition.py` | `band_error_decomposition.json` | Band-wise error decomposition of every trained reconstruction. |
| `band_error_records.py` | `band_error_records.json` | Full band-error record set: every configuration, every test snapshot. |
| `band_structure_panels.py` | `band_structure_panels.npz`, `band_structure_diagnostics.json` | The wavelet decomposition behind Fig. 3, computed once and stored. |
| `blocked_holdout.py` | `blocked_holdout_audit.json` | Contiguous-holdout (blocked split) sensitivity of the reconstruction runs. |
| `boundary_sensitivity.py` | `boundary_sensitivity.json` | Sensitivity of the scale count to the boundary handling of the transform. |
| `budget_cells.py` | `budget_cells.json`, `noise_band_summary.json` | Per-cell means of the sensor sweep, and the noise comparison at the top budget. |
| `component_contrast.py` | `component_contrast.json` | Band errors and counts of the streamwise and transverse components, arm by arm. |
| `failure_ger_u_control.py` | `failure_ger_u_control.json` | Separate the component choice from the band decomposition in the failure AUC. |
| `failure_protocol.py` | `failure_protocol.json` | One failure protocol, recomputed end to end, so prose and table cannot diverge. |
| `level_sensitivity.py` | `level_sensitivity.json` | Sensitivity of the scale-recoverability index to the wavelet level. |
| `linear_band_attribution.py` | `linear_band_attribution.json` | Signed per-band contributions to a linear task error, and how much they cancel. |
| `marginal_gain_interval.py` | `marginal_gain_interval.json` | Paired moving-block intervals for the per-level change in task risk. |
| `marginal_gain_mechanism.py` | `marginal_gain_mechanism.json` | Per-band balance of the marginal task risk. |
| `mode_scale_energy.py` | `mode_scale_energy.json` | Distribution of POD modal energy across spatial scales. |
| `paired_task_error.py` | `paired_task_error.json` | Task-error differences of same-snapshot, equal-error pairs. |
| `physical_case_panels.py` | `physical_case_panels.npz`, `physical_case_record.json`, `physical_case_spectrum.json` | The matched physical case of Figs. 1, 6 and 7, computed once and stored. |
| `rank_reference_estimator_frames.py` | `rank_reference_estimator_frames.json` | The rank-truncation reference recomputed on the frames the estimators are scored on. |
| `scale_conditioned_failure.py` | `scale_conditioned_failure.json` | Failure rate conditioned on the reconstruction satisfying *every* band tolerance. |
| `state_scale_requirement.py` | `state_scale_requirement.json` | Does the number of bands a task needs depend on the flow state? |
| `statistical_unit_check.py` | `statistical_unit_audit.json` | Two statistical checks on the protocol itself; neither retrains anything. |
| `sufficiency_audit.py` | `sufficiency_audit.json` | On reference fields only: the share of snapshots a coarse band set already meets the tolerance for. |
| `task_error_algebra.py` | `task_error_algebra.json` | What the task operators do to a reconstruction error, written exactly. |
| `task_failure_check.py` | `task_failure_audit.json` | Is there a task-level failure that the global error cannot see? |
| `task_truncation_curves.py` | `task_truncation_curves.json` | Task truncation curves: E_J(k) and E_J(k)/s_J for every live task, with an interval. |
| `temporal_dependence.py` | `temporal_dependence.json` | Temporal dependence of the flow and the resulting bootstrap block length. |
| `threshold_sensitivity.py` | `threshold_sensitivity.json` | Recovery-threshold sensitivity. |
| `transform_symmetry_check.py` | `transform_symmetry_check.json`, `transform_symmetry_check.csv` | Transform-symmetry control experiment. |
| `truncation_reference_audit.py` | `truncation_reference_audit.json`, `truncation_reference_audit.csv`, `oracle_audit_testset.json` | Accuracy of the POD truncation used as the reconstruction reference. |
| `truncation_truth_vs_pred.py` | `truncation_truth_vs_pred.json` | The two truncation curves side by side: the field's, and the reconstruction's. |
| `wavelet_family_sensitivity.py` | `wavelet_family_sensitivity.json` | Sensitivity of the band errors to the choice of wavelet basis. |

## 4. Tables

The numbering is the printed one. "Numbers live in" names the artifact the entries are read from.

| Paper table | Numbers live in | Producer |
|---|---|---|
| main 1 — task quantities and their scales `s_J` | `configs/tasks.yaml`, `configs/task_scales.json` | — |
| main 2 — reference-field task requirements | `task_truncation_curves.json` (`stopping_levels`) | `task_truncation_curves.py` |
| main 3 — modes needed per band and target fraction | `mode_scale_energy.json` (`threshold_modes`) | `mode_scale_energy.py` |
| main 4 — scale recovery over the sensor–noise grid | `budget_cells.json` | `budget_cells.py` |
| main 5 — contiguous holdout | `blocked_holdout_audit.json` | `blocked_holdout.py` |
| main 6 — band shares and cross-band cancellation | `linear_band_attribution.json` | `linear_band_attribution.py` |
| main 7 — first- and second-order task-error terms | `task_error_algebra.json` (`flux_terms`, `enstrophy_terms`) | `task_error_algebra.py` |
| supplement 1 — evaluation settings | the `config` block of `band_error_records.json`, `task_truncation_curves.json` | the producers above |
| supplement 2 — estimator configurations | `applications/config.py`, `features/training/pod_sweep.py` | — |
| supplement 3 — task errors of matched pairs | `paired_task_error.json` | `paired_task_error.py` |
| supplement 4 — conditional task failure | `failure_protocol.json` | `failure_protocol.py` |
| supplement 5 — component-selection controls | `failure_ger_u_control.json` | `failure_ger_u_control.py` |
| supplement 6 — records inside the acceptance sets | `statistical_unit_audit.json` | `statistical_unit_check.py` |
| supplement 7 — task risk per cumulative band | `truncation_truth_vs_pred.json` | `truncation_truth_vs_pred.py` |
| supplement 8 — marginal-risk balance per band | `marginal_gain_mechanism.json` | `marginal_gain_mechanism.py` |
| supplement 9 — split of the added-band contribution | `marginal_gain_mechanism.json` | `marginal_gain_mechanism.py` |
| supplement 10 — the `W_2` step at four observation conditions | `marginal_gain_mechanism.json` and its `_M10_`, `_M30_`, `_M50_` variants | `marginal_gain_mechanism.py --sensors M --sigma σ` |
| supplement 11 — boundary and solid-body checks | `boundary_sensitivity.json`, `transform_symmetry_check.json` | `boundary_sensitivity.py`, `transform_symmetry_check.py` |
| supplement 12 — streamwise and transverse components | `component_contrast.json` | `component_contrast.py` |

## 5. Data

| Dataset | Local file | Public source | Role |
|---|---|---|---|
| NC | `data/cylinder2d_q1.npy` | ETH Zürich CGL, 2-D unsteady cylinder flow (Gerris, Re = 160); Günther, Gross & Theisel, ACM TOG (2017) | primary: the full reconstruction study |
| RDB | `data/rdb_h5.npy` | PDEBench, 2-D shallow-water radial dam break, doi 10.18419/DARUS-2986 | second field: task definitions, scale requirements and the estimator comparison |

You build the sensor masks and the trained runs locally: `features/sensors/incremental_masks.py` draws the masks from their seeds, and `applications/pipelines/03_train_estimators.py` trains the estimators. `scripts/download_data.sh` and `scripts/reproduce_all.sh` list the inputs and the order of the steps.

## 6. Metric conventions

These are the conventions the paper uses; the same definitions are implemented in `luna/` and checked by the unit tests under `tests/`.

- **Band decomposition** — level-4 orthogonal Daubechies-2 wavelet transform with periodisation, giving the bands `A4, W4, W3, W2, W1` from coarse to fine.
- **GER_u** — streamwise-component relative error, `||u - û||₂ / ||u||₂`. The wavelet identity of the paper holds for this quantity, and the matched-pair analysis and the within-configuration correlations use it.
- **GER** — relative error of the full two-component state, `||u_vec - û_vec||₂ / ||u_vec||₂`. The model-level comparisons (estimator table, sensor-count and noise trends, holdout table) use it.
- **E_direct(b)** — relative error of band `b` on the streamwise component.
- **S_full** — number of consecutive bands recovered from the coarsest one whose direct error stays below the tolerance τ.
- **Field of the scale diagnostics** — the band error and the count are evaluated on the streamwise velocity; the two-component state enters the model-level `GER` and the estimators themselves.
- **τ** — default tolerance 0.05, with 0.03 and 0.08 as sensitivity values.
- **Pass probability** — `P_k` is the probability that a reconstruction reaches `S_full ≥ k`, evaluated per reconstruction before averaging.
- **Gappy POD rank** — selected on validation data, capped by the number of scalar observations, `r ≤ m_obs = 2M`.
- **Ridge / MLP** — fixed rank-128 representation, which is underdetermined; the rank rule differs from that of Gappy POD and both are stated in the paper.
- **Splits** — random 70/10/20 for the primary study, contiguous temporal holdout (three placements, 300 held-out snapshots each) for the sensitivity.
- **Noise** — independent Gaussian noise on every scalar observation, with the standard deviation set to `σ` in free-stream-velocity units (`U_∞ = 1`), applied identically to both velocity components; `σ ∈ {0, 0.001, 0.01, 0.1}` spans clean data to a ten-per-cent perturbation of the free-stream speed.

## 7. Generated inputs, and how to rebuild them

The raw arrays, the derived arrays, the sensor masks, the trained models and the artifacts are built locally into git-ignored directories, and the manuscript lives in its own repository. The tracked tree therefore stays code while every reported number remains rebuildable. To rebuild from scratch:

```bash
bash scripts/download_data.sh          # fetch the two public datasets
conda env create -f environment/environment.yml -n luna
bash scripts/reproduce_all.sh          # steps 01-05, writes artifacts/
```

Several producers accept `--verify`, which compares the freshly computed values with the reference values reported in the paper; the reference files appear in the artifacts tree once you have completed a full run.
