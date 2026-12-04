# MMFM Integration, Baseline Audit and Distillation Guide

*(Consolidated from `MMFM_INTEGRATION.md`, `MMFM_BASELINE_AUDIT.md`, and `MMFM_MAIN_RESULTS_DISTILL.md`. For cross-method benchmark, metric and selection conventions, see [DATASET_TRAINING_EVALUATION.md](DATASET_TRAINING_EVALUATION.md); for MFM, see [MFM_INTEGRATION.md](MFM_INTEGRATION.md).)*

## 1. Overview and Environment

The 20 profiles in `data/catalog.json` have MMFM pretraining, HCLT/Gaussian distillation, and teacher/student evaluation configs. These are **unconditional adaptations** using native MMFM models, stochastic interpolants (cubic interpolation with adaptive Gaussian variance), and minibatch OT chains constructed from independently sampled marginals (not observed trajectories). They are not claims of reproducing upstream conditional MMFM experiments or ALI-CFM's cubic-only single-cell baseline.

- Install the `mmfm` extra alongside dataset dependencies.
- Core upstream MMFM source files (`models.py`, `multi_marginal_fm.py`, `utils.py`, Apache 2.0) are vendored verbatim under `src/flow2pc/pretrain/models/mmfm/_source/src/mmfm/` (override via `FLOW2PC_MMFM_ROOT` or `model.params.source_root`). Source file hashes are recorded in teacher checkpoints and verified against the bundled source; no raw data or checkpoints are vendored.
- Default configs read prepared snapshots under `data/<profile>/seed42` (observed-train-row normalization and 90/10 splits). Legacy `mfm_single_cell_minmax` checkpoints keep their bound preprocessing and full-population 100-step Euler evaluation without silent conversion.

## 2. Pretraining, Tuning and Evaluation Launchers

Single-profile wrapper (`outputs/mmfm/<profile>/`; replace `cite50` with any catalog profile):

```bash
bash scripts/mmfm/run_mmfm.sh pretrain cite50 --dry-run
bash scripts/mmfm/run_mmfm.sh pretrain cite50
bash scripts/mmfm/run_mmfm.sh distill cite50 hclt
bash scripts/mmfm/run_mmfm.sh distill cite50 gaussian
bash scripts/mmfm/run_mmfm.sh evaluate cite50 teacher
bash scripts/mmfm/run_mmfm.sh evaluate cite50 hclt
```

Queue default pretraining across profiles (writes a fresh batch under `outputs/pretrain/mmfm/baseline/`, shares GPU launch locks with MFM):

```bash
bash scripts/mmfm/run_mmfm.sh pretrain all --dry-run
bash scripts/mmfm/run_mmfm.sh pretrain all --gpus auto --min-free-gb 4
```

Resume uses `training.resume_checkpoint` (teacher) or `distillation.resume_checkpoint` (student) with an increased epoch/step budget.

### Per-dataset multi-fold and tuning launchers

- **CITE 5/50/100:** `pretrain cite5` runs day-3 (holdout 1) and day-4 (`cite5_holdout2`, separate `data/cite_holdout2/...` snapshot) sequentially. Multi-fold scheduler: `python scripts/mmfm/run_cite_folds.py --dry-run`. Tuning: `python scripts/mmfm/tune_cite.py --profile cite5 [--holdout 1|2]`.
- **Multi 5/50/100:** `pretrain multi5` / `multi5_holdout2` (separate `data/multi_holdout2/...` snapshot). Multi-fold scheduler: `python scripts/mmfm/run_multi_folds.py --dry-run`. Tuning: `python scripts/mmfm/tune_multi.py --profile multi5 [--holdout 1|2]`.
- **EB PCA5:** Three temporal holdouts (indices 1, 2, 3 — not independent seeds). Scheduler: `python scripts/mmfm/run_eb_pca5_folds.py --dry-run`. Tuning: `python scripts/mmfm/tune_eb_pca5.py [--holdout 1|2|3]` (selects on observed validation rows; evaluates holdouts after selection).
- **ST:** Separate U3 (index 1) and U4 (index 2, `data/st_holdout2/st/seed42`) holdouts. Scheduler: `python scripts/mmfm/run_st_folds.py --dry-run`. Tuning: `python scripts/mmfm/tune_st.py --dry-run` (12 variance/lr combos per fold ranked by observed validation W1; selected checkpoint then scored under `final_holdout`).
- **Knot:** `tune_knot.py` and teacher evaluation use 100 fixed Euler steps per interval and one reserved validation row per observed time (no temporal holdout).
- **Beijing:** Teacher evaluation uses preceding observed marginal, all source/target rows, 100 Euler steps, and exact W2 in normalized and raw coordinates (plus separate Dopri5 rollout from earliest marginal for quantile figures).
- **Arch:** Evaluates `best.pt` on all source and held-out points with exact W1 in raw coordinates and 100 Euler steps (`teacher_ode_emd_heldout` in `eval/evaluation.json`, plus `eval/arch_trajs.png`). Standalone checkpoint eval: `python scripts/mmfm/evaluate_arch_full.py /path/to/checkpoints/last.pt --device cuda:0 --output-dir <new-dir>`.

## 3. MFM Baseline Artifact Audit (Comparison Caveats)

*(Merged from `MMFM_BASELINE_AUDIT.md`. This is a local artifact inventory, not a claim of scientific equivalence.)*

| Profile | MFM evidence | Baseline reconciliation note |
| --- | --- | --- |
| GOM, Beijing | `three_seeds/<profile>/seed-42` points to `data/<profile>/seed42` | Same path string; verify checkpoint-bound hashes, split, time and metric protocol before comparing. |
| Knot | Seed 42 complete | MFM used `data/knot_240/knot/seed42` vs MMFM `data/knot/seed42`; reconcile data identities first. |
| Sphere, LiDAR | Native checkpoints exist | Inspect native config, logs and data identity before selection. |
| CITE / Multi (5/50/100) | Multiple native checkpoints per seed | Compare native data/splits against prepared snapshots before comparing. |
| ST | Runs under `st_t1`, `st_t2`, etc. | MFM used `data/ali_protocol/st` while MMFM defaults to `data/st`. |
| EB PCA5 | `eb5/t1`, `t2`, `t3` (holdout folds) | Temporal holdouts, not independent random seeds; verify data identity. |
| Cell Tracking | Tuning artifacts | Align protocol, population policy and data identity. |
| Arch | Config exists | Verify generated snapshot identity and final-vs-best checkpoint policy. |

Default MMFM teacher configs use seed 42, `conditional_model: false`, minibatch OT, cubic interpolation, adaptive variance, 300 epochs, batch size 128, lr 0.01, Adam + cosine scheduler, and validation-loss `best.pt` selection. Default finite-sample snapshot evaluation (128 samples, 16 RK4 substeps, 5D all-marginal benchmark standardization, raw PCA in 50D/100D) is distinct from full-population MFM evaluation.

## 4. Main-Results HCLT Distillation (Phase 1 & Phase 2)

### Phase 1 (teacher-protocol & velocity-MSE distillation)

Main-results distillation loads frozen `best.pt` teachers strictly from `outputs/pretrain/mmfm/main results/` (16 verified seed-42 checkpoints as of the 2026-11-24 audit: CITE/Multi holdout 1, EB-PCA5 folds 1–3, Arch, Sphere, Beijing, GoM, Cell Tracking, Knot, LiDAR; ST has no teacher checkpoint in that directory). Before preparing configs, the launcher rehashes all checkpoint-bound snapshot arrays and pins the teacher checkpoint SHA256 and runtime hashes.

```bash
# Read-only inventory (writes nothing)
PYTHON=/data/nvidia/conda_envs/uffm/bin/python bash scripts/mmfm/distill/distill_all.sh

# Prepare a fresh batch without launching
PYTHON=/data/nvidia/conda_envs/uffm/bin/python bash scripts/mmfm/distill/distill_all.sh --prepare

# Velocity-MSE only (--mse-only) across MFM/MMFM main-results teachers
/data/nvidia/conda_envs/uffm/bin/python scripts/mmfm/distill_main_results.py \
  --mse-only --wandb-mode offline --gpus auto --min-free-gb 8 --workers-per-gpu 1 --prepare
```

Per-dataset wrappers live under `scripts/mmfm/distill/` (e.g., `distill_cite5.sh`, `distill_eb_pca5.sh`, `distill_sphere.sh`) and dispatch to `scripts/mmfm/distill_main_results.py` and `main.py`. Historical jobs created under isolated runtimes retain their original hash bindings and must use their original runtime/config for resume or evaluation.

**Dataset-specific rollout selection protocols (when not using `--mse-only`):**

- **CITE, Multi, EB:** held-out W1 from the preceding observed marginal using saved checkpoint evaluation settings (EB: 128 samples, 16 RK4 steps, seed 1234; 5D benchmark standardization; raw coordinates in 50D/100D).
- **Arch, Sphere:** full initial and held-out populations, exact W1, 100 Euler steps.
- **Beijing:** Dopri5 and W2 protocol matching the teacher evaluator; **GoM:** shared population evaluator with saved settings.
- **Cell Tracking:** observed validation rows, 100 Euler steps/interval, mean W1 across all 114 noninitial frames (distinct from MFM's six-full-mask diagnostic).
- **Knot, LiDAR:** observed-row W1 with 100 Euler steps/interval bound to their saved teacher validation reports (Knot: 1 validation point/time across 119 noninitial times; LiDAR: full validation rows at both endpoints in original scene coordinates).

Held-out populations used for student selection are tuning data, not independent tests. Saved `evaluation.json` reports `teacher_protocol_validation`, direct-PC and ODE population distances, and paired ODE trajectory/endpoint MSE & RMSE from common initial particles.

### Phase 2 (observed-NLL + direct-sampling distillation)

Phase 2 continues from Phase-1 `best.pt` checkpoints via `scripts/distill_phase2.py`, sweeping `observed_nll_weight` (default `[0.5, 1.0, 1.5, 2.0]`) and writing batches to `outputs/distill/phase2/<batch-id>/` (note: `mmfm/gom` is marked blocked in inventory if its Phase-1 teacher ODE solver differs from Phase 2). Use `--summarize <batch>` for read-only inspection and `--run-remaining <batch>` only when explicitly authorized.

## 5. Scientific Contracts

- Student distillation minimizes velocity MSE against the frozen MMFM teacher's predicted velocity (plus optional `observed_nll_weight * observed_nll_per_dimension` in Phase-2 recipes).
- Snapshot students initialize their free HCLT/Gaussian PC boundary from the earliest observed training marginal (empirical approximation, not a hard density constraint).
- Evaluation plots use raw coordinates (first two features in high dimensions); metrics always use all features in the explicitly recorded coordinate space. W&B uses project `flow2pc` (`offline` by default in main-results scripts, falling back locally on communication errors).
