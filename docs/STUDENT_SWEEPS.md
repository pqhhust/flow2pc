# Student sweeps for the current frozen teachers

All-time NLL training and its fine-tuning/sweep/experiment presets have been
removed. Supported ALI-CFM/OTP-FM student training is velocity MSE with optional
initial-time density anchoring. MFM/MMFM retain velocity-only distillation.
The PC models, teacher samplers, evaluation metrics, and external results are
preserved. Legacy all-time training configs are rejected rather than silently
reinterpreted.

`scripts/run_student_sweep.py` generalizes the existing CITE student sweep to
ALI-CFM and OTP-FM. It uses the existing `DistillationQueue`, shared GPU
admission logic, and `main.py --config` distillation path. It never trains a
teacher or changes the PC implementation, velocity-MSE objective, optimizer,
initialization, teacher query sampler, coupling, preprocessing, or time mapping.

## ALI-CFM shorter-budget comparison: ST and CITE-100D

`bash scripts/sweep_alicfm_short_budget_gpu1.sh` schedules **80 fresh students**:
five completed 20k recipes per dataset, budgets 10k/15k, and training seeds
0/1/2/3. The shortlist is frozen under
`configs/distill/alicfm/source_anchor/short_budget/rank01` through `rank05`;
`selection.json` records original checkpoints, selected steps, and direct-PC W1.
Each recipe retains its own capacity, Fourier features, LR, NLL weight, frozen
teacher, and dataset protocol. Hyperparameters from different recipes are not
crossed. Source models were chosen by held-out direct-PC W1, so this comparison
is retrospective. Seed 0 matches the historical training seed; other seeds
measure repeatability. No old student weights initialize the new runs.

Training remains velocity MSE plus initial-time NLL per coordinate. `best.pt`
uses combined validation loss; completed models are ranked by direct-PC
held-out W1. Final evaluation draws direct PC samples and saves the existing
population images, without teacher/student ODE evaluation. CITE W1 uses all
100 dimensions. Cosine decay spans each run's own budget: this compares
shorter training recipes, not prefixes of the old 20k learning-rate schedule.

The queue uses four additional workers on physical GPU1 alongside the original
eight-worker sweep. `--share-gpu-budget` permits one companion controller and
counts all this user's budgeted GPU1 worker processes against a **single 16
decimal GB total**, discovering them from process environments rather than
stale launcher status. Each additional worker has a 1 GB Torch allocation
ceiling. Admission also reserves headroom using the combined measured usage.
If the total reaches 16 GB, only the companion's workers are stopped; the
original sweep continues. Polling is not hardware isolation and cannot prevent
every transient allocation spike. The original sweep need not be restarted.
The companion takes the primary budget lock when the original queue finishes,
and a separate inherited lock prevents a second companion queue. External
projects are excluded from our budget but still affect GPU free memory and
execution speed. W&B project is `flow2pc`, with dataset, LR, capacity, features, budget,
and seed in each run name. Its default nine-hour wall-clock window stops active
workers at the deadline; `last.pt` allows resuming by repeating the command.
It does not promise that all 80 runs finish in that window, especially with
twelve workers sharing GPU compute. `FLOW2PC_SHORT_BUDGET_WALLTIME=0` removes the deadline.

Outputs: `/data/lthung/flow2pc/distill/alicfm-initial-nll-short-budget-v1/`,
including `summary.csv`, `_launcher/status.json`, per-dataset
`best_direct_pc.json`, checkpoints and images. Tail
`/tmp/flow2pc-alicfm-short-budget.log` when using the background command below:

```bash
# Preview only: no Torch, GPU queries, model work or output writes.
bash scripts/sweep_alicfm_short_budget_gpu1.sh --dry-run

nohup bash scripts/sweep_alicfm_short_budget_gpu1.sh \
  > /tmp/flow2pc-alicfm-short-budget.log 2>&1 < /dev/null &
```

The existing `run_source_nll_pilot.py --recipe-configs ...` option executes the
explicit presets through the same worker queue. Without `--weights`, each
explicit recipe retains its own NLL weight. Other sweeps keep their old defaults.

## ALI-CFM initial-time density sweep: ST and CITE-100D

`scripts/sweep_alicfm_initial_nll_gpu1.sh` prepares **256 configurations per
dataset (512 total)** from a deterministic balanced subset of 720 possible
recipes per dataset. It trains fresh students with both terms active from the
first update:

```text
L = velocity_MSE + source_nll_weight * mean(-log q(x_source, t=0)) / D
```

There is no warmup, old-student initializer, or NLL supervision at later times.
The original HCLT, ALI-CFM teacher queries/coupling, preprocessing and time splits
are retained. Density training uses only earliest-time **train** cells; initial
density validation uses reserved earliest-time **val** cells. Both datasets use
their existing observed-row velocity validation. Held-out-time populations are
not used for checkpoint selection. CITE retains all 100 coordinates.

The axes are initial NLL weights `0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 1.5,
3, 10`; LRs `0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005`; HCLT latent sizes
`128, 192, 256`; Fourier feature counts `16, 32, 64, 128`; seed `0`; and
**20,000 updates per run**. Scheduling covers LR/weight combinations first and
alternates datasets. The recipes are in
`configs/distill/alicfm/source_anchor/intensive/`.

Within each run, `best.pt` minimizes **validation velocity MSE + the run's weight
times initial validation NLL per dimension**. Historical source-only presets
retain their velocity-only selection default. Across different weights, the
controller writes a validation Pareto frontier rather than comparing differently
weighted losses. The current direct-only launcher separately chooses across-run
winners by direct-PC W1; this is an explicitly retrospective selection.

The queue uses physical **GPU 1 only**, up to eight workers, 16 decimal GB total,
and a 1 GB Torch allocator ceiling per worker with reserved context headroom and
the existing process-VRAM guard/shared controller lock. It does not guarantee
hardware isolation. If a configuration cannot fit its allocator cap, rerun with
`--workers-per-gpu 4 --max-parallel 4` for more memory per worker; scientific
configs and resume paths are unchanged. PC/model source files are untouched.

```bash
# Metadata only: no Torch, GPU query, output writes, training, or evaluation.
bash scripts/sweep_alicfm_initial_nll_gpu1.sh --dry-run

# Run/resume up to a 24-hour window. W&B project: flow2pc; local fallback supported.
bash scripts/sweep_alicfm_initial_nll_gpu1.sh
```

The 24-hour window is a resource limit, **not a promise that all 512 jobs finish**.
An identical rerun resumes checkpointed students and skips completed runs.
If an `nvidia-smi` inventory or worker-memory query times out, the controller
keeps active workers, reports `waiting_for_gpu_monitor`, and retries after five
seconds. It launches no new workers until both queries succeed; an actual
measured budget violation still stops its own workers. Memory queries are
restricted to the assigned GPU UUID. A controller aborted by the older timeout
bug can be resumed using the same command and output root.
`FLOW2PC_INITIAL_NLL_WALLTIME=0` removes the time limit. The output root defaults
to `/data/lthung/flow2pc/distill/alicfm-initial-nll-intensive-v1/` and can be set
with `FLOW2PC_INITIAL_NLL_OUTPUT_ROOT`. It contains `summary.csv`, the resolved
sweep plan, per-run best/last checkpoints and W&B/local logs, validation
frontiers, and final direct-PC/reference images (older full evaluations also
retain ODE teacher-comparison images). Summary columns
include initial direct-PC-to-teacher W1 and initial validation NLL at the selected
checkpoint. ST and CITE-100D keep their original final benchmark settings,
including CITE's 2,048-point W1 evaluation. No dataset or distance approximation
is introduced to make the sweep faster.

The current launcher adds `--direct-pc-only`: every candidate retains final
direct-PC distances at all dataset times and a direct-PC/real-population plot,
but skips both historical and shared teacher/student ODE passes. Training,
combined-validation `best.pt` selection, sample counts, seeds and metric units
are unchanged. Each pair's `best_direct_pc.json` ranks completed checkpoints by
direct-PC distance (held-out W1 for ST/CITE); this across-run choice is
retrospective. The validation Pareto frontier remains available separately.
Skipped ODE scores are absent, not zero. Full reports from completed old runs
are retained and accepted by the direct-only queue.

The flag does not change run names or training bindings. Restarting the same
launcher/output root skips completed runs and resumes unfinished runs. Students
already at 20,000 updates proceed to direct-only evaluation without retraining.
Existing processes retain their loaded code, so interrupt the old controller
and wait for its workers to exit before starting the updated launcher. For a
later full ODE comparison, use `main.py --evaluate student` on the chosen run's
config; that checkpoint-only command runs the historical ODE evaluator without
training. Keep GPU-1 admission and the total 16 GB budget when scheduling it.

## Frozen velocity-only students in E3.1/E3.2

`configs/selected_students_velocity_only.yaml` pins all 30 pure-velocity
phase-one students (15 datasets for each of ALI-CFM and OTP-FM), preserving their existing
checkpoint paths/hashes. Preparation checked
completed status, checkpoint hashes, pure velocity-MSE objective, no density supervision, and the saved velocity selection criterion. This
cohort is not ranked again by direct-PC distance. No weights are retrained.

Presets live under
`configs/experiments/{e3_1,e3_2}/{alicfm,otpfm}/velocity_only/`. They schedule
**56 evaluations: 30 E3.1 and 26 E3.2**. Both teachers cover ST, all six
CITE/Multi representations, EB, knot, cell tracking, Beijing, GOM, Arch,
Sphere and LiDAR in E3.1. E3.2 excludes Beijing (1D) and knot (explicitly
requested omission; native reserved populations are too small).

ST, CITE-5D/50D/100D, GOM, Beijing and knot preserve their established
evaluation settings. Multi-5D/50D/100D use the
corresponding CITE full-model feature-query pilot: E3.1 queries coordinates
0/1/2, E3.2 observes coordinate 0 and queries 1/2/3, with full-state or
full-hidden-vector Energy Score and no PCA projection. EB and Arch use the
existing 2D joint-HDR and complementary-coordinate conditional pilot at their
held-out time. Sphere/LiDAR retain their full 3D state for joint HDRs; E3.2
observes each coordinate separately and predicts the other two. These are E3
diagnostics, not new published dataset-benchmark claims.

Cell tracking uses frame indices `[0,24,49,74,99,114]`; index 0 is the source
and is excluded from calibration scores, as in the existing runner. Reserved
test rows are used at the five noninitial frames. LiDAR has no test split and
uses its existing reserved validation rows at the final time. All requested
nonanalytic references were checked for at least 20 reserved rows. The
historical ALI tracking teacher has no dimension in its legacy metadata; E3.2
preflight now reads the dimension from the selected teacher-matched student
manifest. It does not infer a dimension, change checkpoints, or alter query
mathematics. Runtime still checks the restored dataset/student contract.

```bash
bash scripts/run_e3_velocity_only_gpu7.sh --dry-run
bash scripts/run_e3_velocity_only_gpu7.sh

# Optional phase-only launchers, with consistent output paths:
bash scripts/run_e3_velocity_only_gpu7.sh --phase e3_1
bash scripts/run_e3_velocity_only_gpu7.sh --phase e3_2

# Smaller comparison cohort matching the density-trained experiment datasets:
# Use the default all-phase launch for Beijing/knot, which have E3.1 only.
bash scripts/run_e3_velocity_only_gpu7.sh --datasets st cite5 cite50 cite100 gom
```

The wrapper reuses the existing GPU-1 shared queue and corrected CSV writer:
eight workers maximum, combined 16 decimal GB guard, W&B project `flow2pc`
with local fallback, no timeout, no teacher/student training. Inference batch
size is 32. Knot retains its more expensive established analytic E3.1 protocol.
Outputs are separate at
`/data/lthung/flow2pc/experiments/velocity-only-e3-v1/`, under
`e3_1/METHOD/DATASET/` and `e3_2/METHOD/DATASET/`, with root-level summaries
and `_launcher/` logs/status. Repeated commands skip compatible completed
evaluations. `FLOW2PC_E3_OUTPUT_ROOT`, `FLOW2PC_PYTHON`, and `WANDB_MODE`
remain supported.

## Coverage and grid

Only pairs without a previous student sweep are included. A historical sweep
counts even when its winning settings were transferred to a newer teacher.
There are 19 pairs:

| Teacher | Datasets needing a student sweep |
| --- | --- |
| ALI-CFM (8) | EB, ST, knot, GOM, Beijing, Arch, Sphere, LiDAR |
| OTP-FM (11) | CITE-5D, Multi-5D/50D/100D, EB, ST, knot, cell tracking, Arch, Sphere, LiDAR |

Excluded because of previous student sweeps: ALI-CFM six CITE/Multi profiles and
cell tracking; OTP-FM CITE-50D/100D and GOM/Beijing. The historical OTP transport
selection records are under `/data/lthung/flow2pc/otp-fm/corrected/sweeps/`.
An explicit `--datasets` filter still excludes these already-swept pairs.

There are 100 student configurations per pair, 1,900 total:

| Student setting | Values |
| --- | --- |
| HCLT latent states | 64, 96, 128, 192, 256 |
| Fourier time features | 16, 32, 64, 128 |
| Learning rate | 0.0001, 0.0003, 0.001, 0.002, 0.003 |

The preset's control configuration is scheduled first whenever it belongs to
the requested grid. Later configurations use a reproducible shuffled order,
interleaved across methods/datasets. Existing preset budgets, seed 0, batch size,
validation frequency, and final evaluation settings are inherited. In
particular, 50,000-step presets retain 50,000 steps; 20,000-step presets retain
20,000. This is a configuration search at one seed, not repeated-seed evidence.

Frozen teachers default to `/data/lthung/flow2pc/pretrained-teachers/METHOD/`.
The framework manifest selects its checkpoint.
The teacher checkpoint hash is part of each generated run's namespace.

## Validation and selection

Within a run, the existing runner selects `checkpoints/best.pt` using its
velocity-validation score. Across configurations, the sweep minimizes that
same saved score, independently for each frozen teacher/dataset pair:

- GOM/Beijing use velocity MSE on the designated temporal validation holdouts.
- CITE/Multi/EB and ST preserve reserved observed-time row validation.
- Knot and synthetic profiles preserve their preset observed-row policy;
  Arch/Sphere middle-time populations do not select a student.
- Tracking preserves its existing worst global/late/final velocity MSE divided
  by teacher velocity energy. This is labeled as a normalized score, not raw
  MSE. Teacher, seed and validation settings stay fixed within a cohort.

Population EMD/W2, direct-PC diagnostics, images, and UQ coverage never rank
these students. This does not change the real-data validation populations into
an untouched final test. No UQ calibration procedure is added.

Only verified complete runs with a finite nonnegative selection score are
eligible. Completion uses the existing checkpoint-step, evaluation and media
checks. Winners during an unfinished sweep are provisional; the output records
the completed and planned counts. Failed configurations are not silently
counted as completed trials.

## Run commands

From the repository root:

```bash
# Metadata preview: no GPU query, Torch, output writes, W&B or model execution.
bash local_runs/sweep_students.sh --dry-run

# Start the sweep on GPUs 0–7, eight independent workers maximum.
bash local_runs/sweep_students.sh

# Example: Beijing/GOM schedules ALI-CFM only; OTP already has student sweeps.
bash local_runs/sweep_students.sh --datasets beijing gom
```

The tracked entry point is `bash scripts/run_student_sweep_8gpu.sh` with the
same options. `--method alicfm|otpfm|both` restricts the teacher family.
Previously swept pairs remain excluded. `--latents`, `--time-features`,
`--learning-rates` customize the grid; `--steps` explicitly overrides budgets.

The launcher defaults to one worker per GPU, up to eight concurrent workers,
12 GiB free GPU memory per new worker and 20 GiB filesystem headroom. The
existing queue pauses admission when storage is low, preserves active workers,
and resumes compatible checkpoints. A controller lock prevents two queues
owning the same output root. It does not stop or replace any existing jobs.

Environment overrides: `GPUS`, `WORKERS_PER_GPU`, `MAX_PARALLEL`,
`CPU_THREADS_PER_RUN`, `MIN_FREE_GB`, `MIN_DISK_FREE_GB`, `WANDB_MODE`,
`TEACHER_ROOT`, `STUDENT_SWEEP_ROOT`, and `FLOW2PC_PYTHON`. W&B project stays
`flow2pc`; run names include dataset, method, HCLT capacity/features, LR, batch
size, budget, seed and scientific-config hash. The current W&B fallback remains.
Final evaluation produces the existing dataset-specific teacher/student images.

## Outputs and chosen students

Outputs stay outside the repository:

```text
/data/lthung/flow2pc/distill/student-sweep-100/
  summary.csv
  selected_students.json
  distillation_plan.json
  _configs/DATASET/RUN.yaml
  _launcher/{status.json,logs/}
  METHOD/DATASET/
    best_models.json          # Top ten by velocity-validation score
    selected_student.json     # Current winner and selection scope/counts
    best_config.yaml          # Exact winning run config, including its checkpoint directory
    RUN/checkpoints/{best,last}.pt
    RUN/eval/{metrics.json,media.json,...}
```

The controller records winners automatically but does not overwrite tracked
presets or redirect existing E3.1 experiments. `best_config.yaml` references the
winning run's existing output directory; it is not a fresh-training recipe.
Use the selected `checkpoints/best.pt` for subsequent experiments. Refresh
rankings without workers using `--summarize-only` with the same grid/dataset list.

After all 1,900 runs completed, the 19 corresponding tracked
`configs/distill/{alicfm,otpfm}/*_hclt.yaml` presets were manually synchronized
with their winning `best_config.yaml` files on 2026-11-21. Each preset retains
the exact winning configuration and existing run output directory, with source
and selected-step comments. This manual snapshot does not change the
controller's automatic behavior. Override `output.dir` for a new replication.

The existing E3.1 configs still search their original student directories and
rank available candidates by EMD. To use a new MSE-selected winner without
reversing this selection, point `selection.student_roots` at that single
winning run directory, not the entire sweep dataset directory. The winner's
teacher must match the experiment's frozen teacher. Existing experiment results
and bindings remain unchanged; use a new experiment output directory.

Regression cases cover coverage, teacher rebinding, protocol preservation,
MSE ranking when EMD disagrees, tracking score labels, and metadata-only preview.
Tests and model jobs were not run during preparation; syntax and metadata-only
dry runs are separate from numerical verification.
