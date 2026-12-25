# Flow2PC instructions

Flow2PC reconfigures pretrained flow-matching teachers as time-dependent probabilistic circuits. Read `docs/ARCHITECTURE_SPEC.md` (proposed pipeline) and `README_PROPOSAL.md` (overview); check live code and distinguish implemented behavior from proposals.

## Architecture and science

- `flow2pc.data` owns synthetic/real multi-marginal loaders and metadata; `pretrain.models` owns independently trained MFM, MMFM, OTP-FM and ALI-CFM behind shared registry/checkpoint/velocity-adapter contracts; `distill` loads frozen teachers, makes valid time/state queries and trains students in `pc`. Keep training losses method-specific. Teacher code must not import `distill`/`pc`; data must not import teacher code. Long-term CLI: `python main.py --config <config.yaml>` with `stage: pretrain|distill`.
- Track physical observation time, model-normalized time and preprocessing metadata explicitly. Never invent pairings for unpaired marginals or assume the MNIST noise-to-data path generalizes to all teachers.
- Do not assume a standard-Gaussian initial PC fits real earliest-time marginals: flag incompatibility and get a design decision. Do not substitute generic TorchCFM losses for published methods or present placeholders as reproductions. Adapters must report missing required method-specific context clearly.

## Compatibility and execution

- Baseline: `3eb65ef67e8643dd844c9a9e819899316ffff542`. MNIST trainers/evaluation/classifier/benchmark commands and wrappers were retired at the user's request.
- Before editing, inspect relevant code/tests, especially `src/flow2pc/pc/`, `src/flow2pc/pretrain/models/alicfm/` and shared utilities. Preserve HCLT and all imported helpers, plus real-data distillation model/checkpoint/teacher interfaces. Check callers and transitive imports before archiving; mixed-purpose files may still be needed.
- User requested scripts only: do not run training, distillation, evaluation or tests without a new explicit request. Read-only inspection and edits are allowed. Add/run tests or lint only when requested.
- New run scripts must target physical GPU 1, with at most 16 GB combined VRAM for our workers. Do not schedule other GPUs. Preserve historical scripts/artifacts; adapt resource settings before any launch.
- Reuse existing PC implementations; do not silently change their mathematics. Never auto-download large datasets or commit raw/processed data, checkpoints, logs or secrets.

## Workflow and ownership

- Read code/spec and state a short scoped plan. Work one approved phase at a time: phase 1 is the installable skeleton, CLI, registries, toy data and checkpoint contract—not four paper integrations.
- Make minimal reviewable changes. Report what changed, checks actually run, limitations and remaining integration work. No commit/push, system-wide installs, unlicensed vendoring or scientific changes without explicit request.
- ALI-CFM/OTP-FM: Contributor A. MFM/MMFM: Contributor B. Shared registries/data/CLI/checkpoint utilities require coordination and review.
- If instructions conflict or scientific semantics are unclear, explain the conflict and offer options; do not guess.
