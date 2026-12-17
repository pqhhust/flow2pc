# Remaining-7 v2: direct-PC screening

This phase prepares 52 fresh runs. It does not automatically train, evaluate,
promote checkpoints, or run tests. Historical artifacts remain in their original
directories. The objective is velocity MSE plus initial-time source NLL.

## Grid

| Dataset | Method | Source-NLL weights | Learning rates | Runs |
| --- | --- | --- | --- | --- |
| Beijing, GoM, LiDAR, Sphere | Both | .05, .1, .25, .5 | .0003 | 32 |
| Cell tracking | MFM | .5, 1 | .0001, .0003 | 4 |
| Cell tracking | MMFM | 1, 1.5 | .0001, .0003 | 4 |
| Knot | MFM | 1, 2 | .0001, .0003 | 4 |
| Knot | MMFM | 1.5, 2 | .0001, .0003 | 4 |
| Arch | MFM | 1 | .0001, .0003 | 2 |
| Arch | MMFM | 2 | .0001, .0003 | 2 |

Every trial uses 10,000 steps, seed 42, 64 latents, time embedding dimension 32,
batch size 128, gradient clip 1, constant LR, and the existing empirical source
initialization. Original teacher/data/time/holdout contracts are retained.

Validation runs at step 1, every 250 steps through 2,000, every 1,000 thereafter,
and the final step. Step 0 is recorded separately and cannot win selection.
Initial diagnostics restore the training RNG before the first optimizer update.
The earliest eligible checkpoint is step 250. Resume preserves optimizer and
RNG states and rejects a changed validation schedule.

Only validation scores rank trials. Ties use smaller source-NLL weight, then
smaller learning rate. Full reports are disabled during screening. Existing
presets retain their historical ranking behavior.

## Prepare and inspect

```bash
bash scripts/run_mfm_mmfm_remaining_7_v2_gpu1.sh --dry-run
bash scripts/run_mfm_mmfm_remaining_7_v2_gpu1.sh --prepare
```

Preparation pins teacher paths to the historical remaining-7 batch and fails on
an incomplete requested inventory. A fresh timestamped directory contains YAMLs,
`sweep_manifest.json`, `baseline_requests.json`, and `launch.sh`. The manifest
records validation ranking and current runtime fingerprints. Baseline requests
select the best *validation* score among historically completed runs and pin
each student checkpoint hash; they are pending reevaluation, not new metrics.

The existing audited MFM adapter override is enabled for this preset. Its
compatibility loader accepts only the reviewed adapter hash transition; other
scientific identity checks remain active. A fresh cache path is allocated for
each method/dataset/fold and never points at the old teacher cache.

## Execution, when authorized

```bash
# Use the exact batch printed by --prepare; do not prepare another batch.
bash scripts/run_mfm_mmfm_remaining_7_v2_gpu1.sh --launch --resume-batch <BATCH>
bash scripts/run_mfm_mmfm_remaining_7_v2_gpu1.sh --summarize <BATCH>
```

The existing GPU scheduler uses physical GPU 1, shared locks and at most 16 GB
combined worker memory. The new wrapper defaults to two workers. It retries
unfinished runs using their `last.pt`; completed screening runs need no full
evaluation report to count as complete.

After screening, review the 14 validation winners and baseline reevaluations
before preparing extensions. The later phase will extend each winner from
`last.pt` to 40,000 total steps with the same optimizer, LR and RNG, then compare
against matched-runtime baselines. Three-training-seed confirmation, missing
Knot teacher reports, and paired ODE/source-density diagnostics belong to that
later phase; no such jobs are automatically scheduled here. Additional training
seeds must be separated from the pinned teacher/data split seed before use.

Do not use the earlier 64/128-point smoke metrics to rank configurations. Report
sampling seeds are not independent training seeds, and reused temporal holdouts
are tuning data rather than an independent test.

## Verification

`tests/test_remaining_7_v2.py` covers the 52-trial grid, early validation timing,
default-schedule compatibility, schedule consistency on resume, and validation
ranking when report rankings disagree. It is prepared for explicit test
authorization. Config preparation performs the existing schema validation and
does not start training or evaluation.
