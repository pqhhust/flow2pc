---
name: flow2pc-experiments
description: Prepare or inspect Flow2PC training, distillation and tuning runs, experiment recipes, GPU launchers, or run artifacts.
---

# Flow2PC experiments

Follow the repository's `AGENTS.md`, including its scientific and execution-authorization rules. This skill does not authorize running training, distillation, evaluation, or tests.

- `outputs/` contains local run artifacts, not authoritative defaults. Inspect saved configs, dataset identities, seed, preprocessing, physical/model times, holdouts, and run status before copying settings into a recipe.
- Separate independent seeds from temporal holdouts and tuning populations; do not report validation/tuning metrics as independent test results. If runs disagree on scientific settings, preserve distinct recipes or ask for a design decision.
- Keep output paths for new runs separate from existing artifacts. Never overwrite checkpoints or reuse a run directory silently. Preserve checkpoint and source provenance when moving files.
- For pretrained teachers, document the required native source, checkpoint and dataset configuration. Missing external code or data must produce an actionable error, not an automatic download or substitute algorithm.
- When preparing training or tuning scripts, inspect and reuse compatible existing scripts and orchestration first; extend them with requested datasets or configurations where appropriate instead of duplicating them. Preserve scientific settings unless explicitly authorized to change them.
- Design multi-run training and tuning launchers to run on physical GPU 1 only, scheduling pending jobs on GPU 1 as memory permits within the VRAM limits in `AGENTS.md`. Check GPU 1 availability and memory, coordinate with compatible GPU locks, and keep the memory threshold configurable without overriding the GPU 1 restriction or VRAM limits. This does not authorize launching a run.
- For every training run, name the experiment tracking group `<dataset>-<pretrain>`. For distillation, use `<dataset>-<pretrain>-<student>`, such as `gom-mfm` and `gom-mfm-hclt` respectively. Apply this convention when configuring or launching a run.
