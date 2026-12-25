---
name: flow2pc-experiments
description: Prepare or inspect Flow2PC training, distillation, tuning runs, recipes, GPU launchers or artifacts.
---

# Flow2PC experiments

Follow repository `AGENTS.md`; this skill does not authorize training, distillation, evaluation or tests.

- Treat `outputs/` as local artifacts, not defaults. Before reusing settings, inspect configs, dataset identity, seeds, preprocessing, physical/model times, holdouts and run status. Keep independent seeds separate from temporal holdouts/tuning; never present tuning metrics as independent test results. Preserve separate recipes or ask when scientific settings conflict.
- Give new runs separate output paths; never silently overwrite checkpoints or reuse run directories. Preserve checkpoint/source provenance. Document each teacher's required native code, checkpoint and dataset config; missing code/data must produce an actionable error, never an auto-download or algorithm substitute.
- Inspect and extend compatible scripts/orchestration before creating duplicates. Preserve scientific settings unless authorized to change them.
- Launchers must use physical GPU 1 only and stay within `AGENTS.md`'s combined VRAM budget. Check GPU 1 availability/memory, coordinate compatible GPU locks, and allow a configurable memory threshold without relaxing those limits. This does not authorize launching.
- Tracking groups: training `<dataset>-<pretrain>`; distillation `<dataset>-<pretrain>-<student>` (e.g. `gom-mfm`, `gom-mfm-hclt`). Apply when configuring or launching runs.
