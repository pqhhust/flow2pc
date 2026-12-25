# Snapshot kết quả MFM/MMFM → Flow2PC (HCLT) để migrate server

> Snapshot tạo lúc **2026-12-17 ~12:35 UTC** trên server cũ, repo `/data/pqhung_group/pdtung/flow2pc`,
> nhánh `mmfm`, commit code `64e5b9b`. Mọi số liệu dưới đây được **trích tự động, chỉ đọc** từ
> `outputs/**/summary.json`, `promotion_summary.json`, `status.json`, `metrics.jsonl`, `launcher.log`
> và các file `table.csv` của E1/E2. Không có training/evaluation nào được chạy để tạo file này.

> [!IMPORTANT]
> File này là **bản ghi tra cứu**, không thay thế được artifact. Muốn chạy tiếp (resume, distill,
> E1/E2) vẫn phải copy các checkpoint ở mục 2 sang server mới — code kiểm tra SHA256 của teacher,
> đọc `sweep_manifest.json`/`summary.json` của batch cũ và resume từ `last.pt`.

> [!WARNING]
> Tất cả metric ở đây là **retrospective tuning/selection data** trên temporal holdout (held-out
> `direct_w1`/`direct_w2` vừa chọn checkpoint vừa xếp hạng λ), **không phải independent test**.
> Chỉ có seed 42; các seed sampling (2026–2028, 0–4, 1234–1236) không phải training seed độc lập.

## 1. Tóm tắt trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Single-cell + ST main results (8 dataset × 2 method = 16) | **Xong, đã promote** vào `outputs/distill/source-nll-direct/main_results/` (mục 3) |
| E1.1 / E1.2 / E2.1 trên main results | **Xong cho 7/16** (cite5, eb5/eb_pca5, multi5, mfm/st). **Chưa chạy** cho cite50/100, multi50/100 (cả 2 method) và mmfm/st (mục 6) |
| Remaining-7 (arch, beijing, cell_tracking, gom, knot, lidar, sphere) × 2 method | Batch `c5b7d62c`: 50/56 complete, 6 MFM failed do teacher-baseline cache provenance (mục 4) |
| Rerun 4 MFM pair với adapter mới (`6ba0b683`) | **Đang chạy dở**: 2 job đang chạy, 8 job bị kill (exit −15, còn `last.pt`), 6 job lỗi CUDA OOM/pending (mục 5.1) |
| Remaining-7-v3 (lidar/sphere, λ nhỏ) | **Đã prepare + launcher đang chờ GPU**, 24/24 pending, chưa job nào bắt đầu (mục 5.2) |
| Remaining-7-v2 (52 trial screening) | Chỉ prepare (`e8e949d3`), **chưa launch** (mục 5.3) |

Lý do các job gần đây fail/kẹt: GPU vật lý 1 gần như đầy (80.8/81.6 GB, phần lớn do process của
user khác), nên worker bị OOM ngay ở `set_per_process_memory_fraction`/`cublasCreate`.

## 2. Artifact cần mang sang server mới

| Đường dẫn (tương đối repo) | Dung lượng | Dùng cho |
|---|---|---|
| `data/` | 2.5 GB | Mọi stage (snapshot đã chuẩn hoá, split 90/10, seed42) |
| `outputs/pretrain/mfm/main results/` | 926 MB | Teacher MFM (frozen) |
| `outputs/pretrain/mmfm/main results/` | 329 MB | Teacher MMFM (frozen) |
| `outputs/pretrain/mmfm/tuning/st_tuning/20261123T160931Z-70b508e1/holdout1-m0.4-lr0.01-seed42/` | 1.1 MB | Teacher **MMFM ST** (không nằm trong `main results`) |
| `outputs/distill/source-nll-direct/main_results/` | 172 MB | 16 student đã promote (input của E1/E2) |
| `outputs/distill/source-nll-direct/remaining-7/20261214T152400Z-c5b7d62c/` | 994 MB | Batch remaining-7 gốc; preset v2/v3 trỏ tới nó (`--baseline-batch`, `parent_tuning_batch`) |
| `outputs/distill/source-nll-direct/remaining-7/20261217T084009Z-6ba0b683/` | 55 MB | Batch đang chạy dở (resume từ `last.pt`) |
| `outputs/distill/source-nll-direct/remaining-7-v3/20261217T120303Z-88dd1777/` | <1 MB | Batch v3 đã prepare |
| `outputs/distill/source-nll-direct/remaining-7-v2/20261216T165751Z-e8e949d3/` | <1 MB | Batch v2 đã prepare (nếu còn định chạy) |
| `/data/pqhung_group/pdtung/pretrain/metric-flow-matching/data/rainier2-thin.las` | — | Raw LiDAR, **ngoài repo**; `data/sources/lidar` là symlink tới đây |

Tuỳ chọn (chỉ để truy vết nguồn của promotion, không cần để chạy tiếp):
`outputs/distill/source-nll-direct/20261206T181551Z-798daf42/` (1.4 GB),
`tuning-remaining-v2..v5/` (≈5.9 GB), `outputs/experiments/main_results_e1_e2/` (1.8 MB).

> [!CAUTION]
> Manifest, `launch.sh`, `config.yaml`, `binding.json` và symlink `data/sources/*` chứa **đường dẫn
> tuyệt đối** `/data/pqhung_group/pdtung/flow2pc/...` (và Python `/data/nvidia/conda_envs/uffm/bin/python`).
> Cách ít rủi ro nhất: đặt repo ở **cùng đường dẫn** trên server mới, hoặc tạo symlink
> `/data/pqhung_group/pdtung/flow2pc → <repo mới>`. Python khác thì đặt `FLOW2PC_PYTHON=...`.

### 2.1 Teacher checkpoints và SHA256 để kiểm tra sau khi copy

Distillation pin SHA256 của teacher; nếu hash lệch, runner sẽ từ chối. Kiểm tra bằng
`sha256sum "<path>" | cut -c1-12` và so với cột cuối.

| Method | Dataset | Teacher checkpoint (relative to repo) | Size MB | sha256[:12] |
|---|---|---|---|---|
| mfm | arch | `outputs/pretrain/mfm/main results/arch/seed-42/checkpoints/arch/jko7z9m1/flow_model/epoch=99-step=3500.ckpt` | 0.1 | `5ece0150a4f2` |
| mfm | beijing | `outputs/pretrain/mfm/main results/beijing/seed-42/checkpoints/flow.pt` | 0.0 | `f49f1acfa56e` |
| mfm | cell_tracking | `outputs/pretrain/mfm/main results/cell_tracking/checkpoints/flow.pt` | 0.0 | `997addfa24b9` |
| mfm | cite100 | `outputs/pretrain/mfm/main results/cite100/seed-42/checkpoints/scrna/mz2rnetb/flow_model/epoch=509-step=24990.ckpt` | 27.7 | `9d9509cf1138` |
| mfm | cite5 | `outputs/pretrain/mfm/main results/cite5/seed-42/checkpoints/scrna/jtwvi061/flow_model/epoch=199-step=9800.ckpt` | 0.1 | `45d6a7caaf60` |
| mfm | cite50 | `outputs/pretrain/mfm/main results/cite50/seed-42/checkpoints/scrna/csblk5u9/flow_model/epoch=659-step=32340.ckpt` | 26.5 | `2769ff14d147` |
| mfm | eb5 | `outputs/pretrain/mfm/main results/eb5/t1/checkpoints/scrna/naty8uu5/flow_model/epoch=149-step=2700.ckpt` | 0.1 | `1d71bd456ce7` |
| mfm | gom | `outputs/pretrain/mfm/main results/gom/seed-42/checkpoints/flow.pt` | 0.0 | `5c9b90e1bfa5` |
| mfm | knot | `outputs/pretrain/mfm/main results/knot/checkpoints/flow.pt` | 0.0 | `732c57249c6e` |
| mfm | lidar | `outputs/pretrain/mfm/main results/lidar/seed-42/checkpoints/lidar/ovufsbma/flow_model/epoch=109-step=3850.ckpt` | 0.1 | `a189622255bd` |
| mfm | multi100 | `outputs/pretrain/mfm/main results/multi100/seed-42/checkpoints/scrna/0nv4gwya/flow_model/epoch=649-step=31200.ckpt` | 27.7 | `bddb9605e693` |
| mfm | multi5 | `outputs/pretrain/mfm/main results/multi5/seed-42/checkpoints/scrna/cjetehlt/flow_model/epoch=269-step=12960.ckpt` | 0.1 | `a2bd365ab800` |
| mfm | multi50 | `outputs/pretrain/mfm/main results/multi50/seed-42/checkpoints/scrna/f7fix3mf/flow_model/epoch=519-step=24960.ckpt` | 26.5 | `ad909e231921` |
| mfm | sphere | `outputs/pretrain/mfm/main results/sphere/seed-42/checkpoints/sphere/io086fiy/flow_model/epoch=89-step=3150.ckpt` | 0.1 | `0b7729611c7b` |
| mfm | st | `outputs/pretrain/mfm/main results/st/st_t1/seed-42/checkpoints/flow.pt` | 0.0 | `9c436b2f84e1` |
| mmfm | arch | `outputs/pretrain/mmfm/main results/arch/checkpoints/best.pt` | 0.3 | `2d36ae484180` |
| mmfm | beijing | `outputs/pretrain/mmfm/main results/beijing/checkpoints/best.pt` | 0.3 | `7d80ac621654` |
| mmfm | cell_tracking | `outputs/pretrain/mmfm/main results/cell_tracking/checkpoints/best.pt` | 0.5 | `ca275b23fd53` |
| mmfm | cite100 | `outputs/pretrain/mmfm/main results/cite100_holdout1_day3/checkpoints/best.pt` | 0.5 | `521c35679793` |
| mmfm | cite5 | `outputs/pretrain/mmfm/main results/cite5_holdout1_day3/checkpoints/best.pt` | 0.4 | `3918893ab263` |
| mmfm | cite50 | `outputs/pretrain/mmfm/main results/cite50_holdout1_day3/checkpoints/best.pt` | 0.4 | `015179d12e3c` |
| mmfm | eb_pca5 | `outputs/pretrain/mmfm/main results/eb_pca5/holdout1/checkpoints/best.pt` | 0.3 | `83d80ad654a3` |
| mmfm | gom | `outputs/pretrain/mmfm/main results/gom/checkpoints/best.pt` | 0.3 | `d1b2cc1fead1` |
| mmfm | knot | `outputs/pretrain/mmfm/main results/knot/checkpoints/best.pt` | 0.3 | `b63e4643282c` |
| mmfm | lidar | `outputs/pretrain/mmfm/main results/lidar/checkpoints/best.pt` | 0.3 | `51e00823a255` |
| mmfm | multi100 | `outputs/pretrain/mmfm/main results/multi100_holdout1_day3/checkpoints/best.pt` | 0.5 | `48ee6e1633c7` |
| mmfm | multi5 | `outputs/pretrain/mmfm/main results/multi5_holdout1_day3/checkpoints/best.pt` | 0.4 | `6ddd70c13d6e` |
| mmfm | multi50 | `outputs/pretrain/mmfm/main results/multi50_holdout1_day3/checkpoints/best.pt` | 0.4 | `04d253071bf4` |
| mmfm | sphere | `outputs/pretrain/mmfm/main results/sphere/checkpoints/best.pt` | 0.3 | `4360a7c4bdc0` |
| mmfm | st | `outputs/pretrain/mmfm/tuning/st_tuning/20261123T160931Z-70b508e1/holdout1-m0.4-lr0.01-seed42/checkpoints/best.pt` | 0.3 | `73641746c3ff` |

### 2.2 Runtime fingerprint

Code tại commit `64e5b9b` khớp **toàn bộ** hash runtime ghi trong manifest batch v3 (`88dd1777`):
`run_mfm_mmfm_source_nll.py 65ed697f…`, `runner.py 81c27372…`, `mfm_mmfm_config.py fa59b3e8…`,
`mfm_mmfm_direct_sampling.py c5d92227…`. Với batch `6ba0b683`, chỉ launcher script khác
(manifest ghi `b2ce2721…`; preset v3 được thêm sau đó), ba file còn lại khớp.
`runtime_sha256` chỉ được ghi lại, không bị kiểm tra khi resume. MFM adapter hiện tại
(`src/flow2pc/pretrain/models/mfm/adapter.py`) có sha256 `86bd631f…`, khớp `current_adapter_sha256`
trong `adapter_drift_override.json` của `6ba0b683`; batch này và v3 chạy với
`FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT=1`. **Đừng sửa adapter trước khi chạy xong các batch này.**

## 3. Main results đã promote (single-cell + ST)

Objective: `velocity_mse + λ · source_nll(t=0)`. Metric: full-population `direct_pc_w1` tại temporal
holdout fold-1 trong **teacher input coordinates** (đơn vị khác E1.1). `Val score` là điểm validation
dùng để chọn checkpoint. Student − teacher < 0 nghĩa là student direct PC tốt hơn teacher ODE.

Updated: 2026-12-14T14:04:14.094521+00:00 | rule: Lowest full-population direct_pc_w1 among completed trained (step > 1) trials across sweeps v1-v5 (MFM: eb5, multi5, cite5 from v1; st from v2; cite50, cite100, multi50, multi100 from v5. MMFM: multi5, cite5 from v1; eb_pca5, st from v2; multi100 from v4; cite50, cite100, multi50 from v5)

| Method | Dataset | λ (source-NLL) | Step | Student direct W1 (mean ± std) | Teacher W1 | Student − teacher | Val score | best.pt sha256[:12] | Source run |
|---|---|---|---|---|---|---|---|---|---|
| mfm | eb5 | 0.5 | 39000 | 0.7608 ± 0.01 | 0.766 | -0.00527 | 0.8969 | `ebdeecf3c582` | `20261206T181551Z-798daf42/runs/mfm/eb5/fold-1/seed-42/latent-64/lambda-0.5` |
| mfm | multi5 | 2.0 | 40000 | 0.9182 ± 0.00034 | 0.8447 | 0.0734 | 1.052 | `5b0413874c60` | `20261206T181551Z-798daf42/runs/mfm/multi5/fold-1/seed-42/latent-64/lambda-2` |
| mfm | cite5 | 1.5 | 29000 | 0.9215 ± 0.0062 | 0.8264 | 0.0951 | 1.111 | `28fe62b7a411` | `20261206T181551Z-798daf42/runs/mfm/cite5/fold-1/seed-42/latent-64/lambda-1.5` |
| mmfm | multi5 | 2.0 | 36000 | 1.141 ± 0.0099 | 1.082 | 0.059 | 1.27 | `a99074473da1` | `20261206T181551Z-798daf42/runs/mmfm/multi5/fold-1/seed-42/latent-64/lambda-2` |
| mmfm | cite5 | 2.0 | 30000 | 0.9868 ± 0.0064 | 0.8376 | 0.149 | 1.155 | `e1682fd37a77` | `20261206T181551Z-798daf42/runs/mmfm/cite5/fold-1/seed-42/latent-64/lambda-2` |
| mfm | st | 0.05 | 53000 | 104.5 ± 12 | 108.5 | -3.98 | 113.1 | `719fa4cc5e49` | `tuning-remaining-v2/20261208T022108Z-8f8c8e10/runs/mfm/st/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.05` |
| mmfm | eb_pca5 | 8.0 | 50000 | 1.288 ± 0.0074 | 1.316 | -0.0276 | 1.409 | `d39f43338a35` | `tuning-remaining-v2/20261208T022108Z-8f8c8e10/runs/mmfm/eb_pca5/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-8` |
| mfm | cite50 | 95.0 | 31000 | 44.44 ± 0.02 | 38.62 | 5.82 | 47.25 | `5c9c501613c3` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mfm/cite50/fold-1/seed-42/latent-64_tdim-16_lr-0.0012_cos_gc-50_bs-256/lambda-95` |
| mfm | cite100 | 110.0 | 33000 | 49.24 ± 0.073 | 43.4 | 5.84 | 51.39 | `7f265be74010` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mfm/cite100/fold-1/seed-42/latent-64_tdim-20_lr-0.001_cos_gc-50_bs-256/lambda-110` |
| mfm | multi50 | 65.0 | 55000 | 45.99 ± 0.093 | 40.68 | 5.31 | 48.12 | `593a258b3f15` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mfm/multi50/fold-1/seed-42/latent-64_tdim-20_lr-0.0012_cos_gc-50_bs-256/lambda-65` |
| mfm | multi100 | 65.0 | 71000 | 51.62 ± 0.099 | 46.66 | 4.95 | 53.78 | `e71bdd5e69a9` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mfm/multi100/fold-1/seed-42/latent-64_tdim-20_lr-0.0012_cos_gc-50_bs-256/lambda-65` |
| mmfm | cite50 | 9.0 | 20000 | 48.93 ± 0.041 | 41.96 | 6.97 | 52.94 | `7d6feb2962d5` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/cite50/fold-1/seed-42/latent-64_tdim-6_lr-0.001_cos_gc-10_bs-256/lambda-9` |
| mmfm | cite100 | 9.0 | 28000 | 54.8 ± 0.14 | 47.97 | 6.82 | 57.94 | `8a731ba28d58` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/cite100/fold-1/seed-42/latent-64_tdim-6_lr-0.001_cos_gc-10_bs-256/lambda-9` |
| mmfm | multi50 | 8.0 | 14000 | 61.79 ± 0.21 | 54.93 | 6.86 | 62.88 | `d174e1b5e40c` | `tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/multi50/fold-1/seed-42/latent-128_tdim-20_lr-0.001_cos_gc-10_bs-256/lambda-8` |
| mmfm | multi100 | 8.0 | 45000 | 65.9 ± 0.13 | 59.23 | 6.68 | 68.39 | `44dd6be5a4bf` | `tuning-remaining-v4/20261210T183645Z-df3ab4e4/runs/mmfm/multi100/fold-1/seed-42/latent-64_tdim-16_lr-0.0005_cos_bs-256/lambda-8` |
| mmfm | st | 0.05 | 58000 | 115.5 ± 11 | 110.6 | 4.85 | 121.1 | `7c5776981a73` | `tuning-remaining-v2/20261208T022108Z-8f8c8e10/runs/mmfm/st/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.05` |

Caveats ghi trong promotion_summary.json:
- **mfm/cite5**: Lowest validation best_selection_score was lambda=2.0 (val=1.0774, direct_w1=0.9277), whereas summary.json['best_by_dataset'] ranked lambda=1.5 lowest by full-population direct_pc_w1 (0.9215).
- **mmfm/multi5**: Lowest validation best_selection_score was lambda=1.5 (val=1.2354, direct_w1=1.1443), whereas summary.json['best_by_dataset'] ranked lambda=2.0 lowest by full-population direct_pc_w1 (1.1405).
- **mmfm/eb_pca5**: Lowest validation best_selection_score among completed trained (step > 1) trials was lr=0.0003, lambda=8.0 (val=1.4068, direct_w1=1.3000), whereas summary.json['best_by_dataset'] ranked lr=0.001, lambda=8.0 lowest by full-population direct_pc_w1 (1.2881, val=1.4088).
- **mmfm/eb_pca5**: Promoted at user request with 5 of 8 remaining-v2 trials completed; 3 trials (latent-64_tdim-32_lr-0.001/lambda-12, latent-128_tdim-32_lr-0.0003/lambda-8, latent-64_tdim-16_lr-0.0003/lambda-8) were still running.
- **mmfm/cite50**: Lowest validation best_selection_score across v1-v5 was in v5 (val=52.6736, direct_w1=49.1569, run=tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/cite50/fold-1/seed-42/latent-128_tdim-16_lr-0.001_cos_gc-10_bs-256/lambda-10), whereas this promoted run had the lowest full-population direct_pc_w1 (48.9298, val=52.9371).
- **mmfm/multi100**: Lowest validation best_selection_score across v1-v5 was in v5 (val=67.8868, direct_w1=66.0943, run=tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/multi100/fold-1/seed-42/latent-128_tdim-16_lr-0.0008_cos_gc-10_bs-256/lambda-10), whereas this promoted run had the lowest full-population direct_pc_w1 (65.9041, val=68.3898).
- **mmfm/st**: Lowest validation best_selection_score across v1-v5 was in v5 (val=116.0783, direct_w1=119.8514, run=tuning-remaining-v5/20261212T023245Z-5640a78b/runs/mmfm/st/fold-1/seed-42/latent-64_tdim-16_lr-0.001_cos/lambda-0.065), whereas this promoted run had the lowest full-population direct_pc_w1 (115.4882, val=121.1461).

## 4. Remaining-7: batch `remaining-7/20261214T152400Z-c5b7d62c`

Grid: 7 dataset × {MFM, MMFM} × λ ∈ {0.5, 1, 1.5, 2}, lr 1e-3 constant, 40k steps, 64 latents,
tdim 32, batch 128, `min_selection_step=1000`. Selection = `direct_w2` (Beijing, GoM) hoặc
`direct_w1` (còn lại); Knot dùng validation bank độc lập (không có teacher W1 trong summary).

Best theo dataset (theo `summary.json["best_by_dataset"]`):

| Method/dataset/fold | Done/total | Best λ | lr | Step | Metric | Student (± std) | Teacher | Student − teacher |
|---|---|---|---|---|---|---|---|---|
| mfm/arch/fold-1 | 3/4 | 1.0 | 0.001 | 5000 | direct_w1 | 0.07156 ± 0.00081 | 0.09741 | -0.0259 |
| mfm/beijing/holdouts-2-5-8-11 | 4/4 | 0.5 | 0.001 | 32000 | direct_w2 | 43.03 ± 1.1 | 36.4 | 6.63 |
| mfm/cell_tracking/all-times | 4/4 | 1.0 | 0.001 | 1000 | direct_w1 | 73.29 ± 19 | 64.19 | 9.1 |
| mfm/gom/holdouts-1-3-5-7 | 3/4 | 0.5 | 0.001 | 1000 | direct_w2 | 0.9997 ± 0.0036 | 0.1338 | 0.866 |
| mfm/knot/all-times | 4/4 | 2.0 | 0.001 | 1000 | direct_w1 | — ± — | — | — |
| mfm/lidar/all-times | 2/4 | 0.5 | 0.001 | 10000 | direct_w1 | 1.623 ± 0.1 | 0.1723 | 1.45 |
| mfm/sphere/fold-1 | 2/4 | 0.5 | 0.001 | 10000 | direct_w1 | 0.6619 ± 0.0028 | 0.2753 | 0.387 |
| mmfm/arch/fold-1 | 4/4 | 2.0 | 0.001 | 32000 | direct_w1 | 0.586 ± 0.0059 | 0.594 | -0.00796 |
| mmfm/beijing/holdouts-2-5-8-11 | 4/4 | 0.5 | 0.001 | 1000 | direct_w2 | 152.5 ± 5.3 | 34.44 | 118 |
| mmfm/cell_tracking/all-times | 4/4 | 1.5 | 0.001 | 1000 | direct_w1 | 160.5 ± 72 | 72.58 | 87.9 |
| mmfm/gom/holdouts-1-3-5-7 | 4/4 | 0.5 | 0.001 | 1000 | direct_w2 | 1.541 ± 0.049 | 0.1838 | 1.36 |
| mmfm/knot/all-times | 4/4 | 1.5 | 0.001 | 1000 | direct_w1 | 5.273 ± 0.073 | — | — |
| mmfm/lidar/all-times | 4/4 | 0.5 | 0.001 | 24000 | direct_w1 | 0.4271 ± 0.0099 | 0.1454 | 0.282 |
| mmfm/sphere/fold-1 | 4/4 | 0.5 | 0.001 | 39000 | direct_w1 | 0.6311 ± 0.0046 | 0.5094 | 0.122 |

Runs không complete trong summary:
- mfm/gom λ=2.0 lr=0.001: **failed** — GoM teacher baseline cache differs; use a fresh batch
- mfm/arch λ=2.0 lr=0.001: **failed** — Teacher baseline cache provenance differs; use a fresh batch
- mfm/lidar λ=1.5 lr=0.001: **failed** — Teacher baseline cache provenance differs; use a fresh batch
- mfm/lidar λ=2.0 lr=0.001: **failed** — Teacher baseline cache provenance differs; use a fresh batch
- mfm/sphere λ=1.5 lr=0.001: **failed** — Teacher baseline cache provenance differs; use a fresh batch
- mfm/sphere λ=2.0 lr=0.001: **failed** — Teacher baseline cache provenance differs; use a fresh batch

Nhận xét (chỉ mô tả số liệu): nhiều pair có best checkpoint đúng bằng `min_selection_step=1000`
(MFM cell_tracking/gom/knot, MMFM beijing/cell_tracking/gom/knot), tức metric tốt nhất ở checkpoint
đủ điều kiện sớm nhất. Đây là động lực cho schedule validation sớm (250 step) trong v2/v3. Bảng đầy đủ
56 run ở Phụ lục A. Diagnostic ODE smoke nằm ở `remaining-7/ode-smoke-arch` và `ode-smoke-poor`
(có `teacher_comparison.csv`).

Batch `remaining-7/20261216T085848Z-adapter-drift-resume` (6 job) là lần resume thất bại đầu tiên cho
6 run MFM lỗi ở trên (cùng lỗi provenance). Batch `20261214T152345Z-07916e4c` chỉ là prepare trùng,
không có run.

## 5. Các batch đang dở / đã prepare

### 5.1 `remaining-7/20261217T084009Z-6ba0b683` — rerun 4 MFM pair với adapter hiện tại

Lý do (từ `adapter_drift_override.json`): thay 6 run MFM failed trong `c5b7d62c`; user chọn chạy lại
**cả 4 λ** cho mfm/{arch, gom, lidar, sphere} để mọi λ dùng chung adapter hiện tại và teacher baseline
mới tính. **Không trộn teacher baseline giữa batch này và `c5b7d62c`** (50 run kia dùng adapter cũ đã
review). Cấu hình: 40k steps, lr 1e-3, λ ∈ {0.5, 1, 1.5, 2}.

Trạng thái theo file run (`status.json` có thể ghi `running` dù process đã bị kill):

Preset `remaining-7`, created 2026-12-17T08:40:10.149808+00:00, 16 jobs.

| Job id | Steps | Status (status.json) | Last logged step | last.pt |
|---|---|---|---|---|
| `mfm/gom/holdouts-1-3-5-7/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.5` | 40000 | running | 24400 | yes |
| `mfm/gom/holdouts-1-3-5-7/seed-42/latent-64_tdim-32_lr-0.001/lambda-1` | 40000 | running | 2200 | yes |
| `mfm/gom/holdouts-1-3-5-7/seed-42/latent-64_tdim-32_lr-0.001/lambda-1.5` | 40000 | failed | — | no |
| `mfm/gom/holdouts-1-3-5-7/seed-42/latent-64_tdim-32_lr-0.001/lambda-2` | 40000 | pending | — | no |
| `mfm/arch/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.5` | 40000 | running | 11900 | yes |
| `mfm/arch/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-1` | 40000 | running | 2200 | yes |
| `mfm/arch/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-1.5` | 40000 | failed | — | no |
| `mfm/arch/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-2` | 40000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.5` | 40000 | running | 5100 | yes |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001/lambda-1` | 40000 | running | 2200 | yes |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001/lambda-1.5` | 40000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001/lambda-2` | 40000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-0.5` | 40000 | running | 2200 | yes |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-1` | 40000 | running | 2200 | yes |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-1.5` | 40000 | running | 32600 | yes |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001/lambda-2` | 40000 | running | 31900 | yes |

Trạng thái cuối trong `launcher.log`: λ=0.5 và λ=1 của cả 4 dataset **bị kill (exit −15)**, đã có
`last.pt`; gom/arch/lidar λ=1.5 và λ=2 **fail exit 1** do CUDA OOM (GPU đầy); sphere λ=1.5 (~32.6k
step) và sphere λ=2 (~31.9k step) **vẫn đang chạy** lúc snapshot. `summary.json` của batch này đã cũ.

### 5.2 `remaining-7-v3/20261217T120303Z-88dd1777` — mild query-shift pairs

Chỉ lidar/sphere (preset `REMAINING_7_V3_TARGETS`). λ ∈ {0.1, 0.25, 0.5} (đều thấp hơn mức tối thiểu
0.5 trước đó). MFM: 20k steps, {lr 3e-4 constant, lr 1e-3 cosine (min ratio 0.05)}, 64 latents. MMFM:
60k steps, lr 1e-3 cosine, latents {64, 128}. Validation sớm mỗi 250 step tới 2000, có step 0,
`min_selection_step=250`, ranking theo validation. Launcher (workers=4, budget 16 GB) đang chạy nhưng
**cả 24 job vẫn pending** vì GPU 1 hết bộ nhớ.

Preset `remaining-7-v3`, created 2026-12-17T12:03:04.101919+00:00, 24 jobs.

| Job id | Steps | Status (status.json) | Last logged step | last.pt |
|---|---|---|---|---|
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.1` | 20000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.1` | 20000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.25` | 20000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.25` | 20000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.5` | 20000 | pending | — | no |
| `mfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.5` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.1` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.1` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.25` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.25` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.0003/lambda-0.5` | 20000 | pending | — | no |
| `mfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.5` | 20000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.1` | 60000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.1` | 60000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.25` | 60000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.25` | 60000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.5` | 60000 | pending | — | no |
| `mmfm/lidar/all-times/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.5` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.1` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.1` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.25` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.25` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-64_tdim-32_lr-0.001_cos/lambda-0.5` | 60000 | pending | — | no |
| `mmfm/sphere/fold-1/seed-42/latent-128_tdim-32_lr-0.001_cos/lambda-0.5` | 60000 | pending | — | no |

### 5.3 `remaining-7-v2/20261216T165751Z-e8e949d3` — prepare only

52 trial screening, 10k steps, có `baseline_requests.json` trỏ về `c5b7d62c`. Chưa có thư mục `runs/`.
Chi tiết grid ở [REMAINING_7_V2.md](REMAINING_7_V2.md). Batch v3 thu hẹp lại sau diagnostics nên
cần quyết định có còn chạy v2 hay không.

## 6. E1.1 / E1.2 / E2.1 trên main results

Đánh giá student frozen đã promote so với teacher bound của nó. E1.1 và E2.1 ở **raw feature
coordinates** (NLL có Jacobian affine) nên MFM và MMFM so được trực tiếp, nhưng **khác đơn vị với
mục 3**. Mọi `pinned_checkpoint_sha256` khớp `promotion_summary.json` hiện tại.

Chưa có E1/E2 cho: mfm/{cite50, cite100, multi50, multi100}, mmfm/{cite50, cite100, multi50,
multi100, st} (promote sau ngày 2026-12-11).

Batch: `outputs/experiments/main_results_e1_e2/20261211T123335Z-574476fe`

#### e1_1

**mfm/cite5** (status: complete, student sha `28fe62b7a411`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MFM | 20.0336 ± 0.0179 | 25.1632 ± 0.0288 | — |
| MFM + Flow2PC | 21.3214 ± 0.1587 | 25.7821 ± 0.1754 | 22.0148 ± 0.0000 |

**mfm/eb5** (status: complete, student sha `ebdeecf3c582`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MFM | 2.1850 ± 0.0243 | 2.3723 ± 0.0228 | — |
| MFM + Flow2PC | 2.2213 ± 0.0319 | 2.4638 ± 0.0358 | 10.8756 ± 0.0000 |

**mfm/multi5** (status: complete, student sha `5b0413874c60`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MFM | 22.5536 ± 0.0884 | 24.6641 ± 0.0967 | — |
| MFM + Flow2PC | 22.9099 ± 0.2620 | 26.2842 ± 0.2347 | 22.1034 ± 0.0000 |

**mfm/st** (status: complete, student sha `719fa4cc5e49`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MFM | 117.5297 ± 14.1294 | 164.1671 ± 20.3600 | — |
| MFM + Flow2PC | 104.0334 ± 11.6493 | 175.9010 ± 56.7943 | 14.4878 ± 0.0000 |

**mmfm/cite5** (status: complete, student sha `e1682fd37a77`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MMFM | 20.6133 ± 0.0156 | 26.6631 ± 0.0375 | — |
| MMFM + Flow2PC | 23.4848 ± 0.2524 | 28.6348 ± 0.3686 | 22.2071 ± 0.0000 |

**mmfm/eb_pca5** (status: complete, student sha `d39f43338a35`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MMFM | 3.8050 ± 0.0259 | 4.1124 ± 0.0235 | — |
| MMFM + Flow2PC | 3.7070 ± 0.0478 | 4.0709 ± 0.0548 | 11.7487 ± 0.0000 |

**mmfm/multi5** (status: complete, student sha `a99074473da1`)

| Method | W1 ↓ | W2 ↓ | NLL ↓ |
|---|---|---|---|
| MMFM | 34.1800 ± 0.2373 | 35.5618 ± 0.2278 | — |
| MMFM + Flow2PC | 34.8723 ± 0.2655 | 36.5813 ± 0.2815 | 22.4681 ± 0.0000 |

#### e1_2

**mfm/cite5** (status: complete, student sha `28fe62b7a411`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MFM → Flow2PC | 0.2362 ± 0.0000 | 11.4445 ± 0.0000 | 16.5268 ± 0.0000 |

**mfm/eb5** (status: complete, student sha `ebdeecf3c582`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MFM → Flow2PC | 0.1428 ± 0.0000 | 1.6594 ± 0.0000 | 6.3155 ± 0.0000 |

**mfm/multi5** (status: complete, student sha `5b0413874c60`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MFM → Flow2PC | 0.1787 ± 0.0000 | 1200.6622 ± 0.0000 | 316.8971 ± 0.0000 |

**mfm/st** (status: complete, student sha `719fa4cc5e49`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MFM → Flow2PC | 0.4409 ± 0.0000 | 35.9705 ± 0.0000 | 46.2735 ± 0.0000 |

**mmfm/cite5** (status: complete, student sha `e1682fd37a77`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MMFM → Flow2PC | 0.2678 ± 0.0000 | 6.8555 ± 0.0000 | 12.7955 ± 0.0000 |

**mmfm/eb_pca5** (status: complete, student sha `d39f43338a35`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MMFM → Flow2PC | 0.2814 ± 0.0000 | 1.5099 ± 0.0000 | 1.6539 ± 0.0000 |

**mmfm/multi5** (status: complete, student sha `a99074473da1`)

| Source → Reconfiguration | Rel-L2 Velocity ↓ | Trajectory RMSE ↓ | Endpoint RMSE ↓ |
|---|---|---|---|
| MMFM → Flow2PC | 0.1421 ± 0.0000 | 36.9857 ± 0.0000 | 115.4576 ± 0.0000 |

#### e2_1

**mfm/cite5** (status: complete, student sha `28fe62b7a411`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MFM + KDE (1k) | 4.4919 ± 0.0199 | 0.0337 ± 0.0001 | 1.82 ± 0.01× | 0.0032 ± 0.0000 |
| MFM + KDE (10k) | 4.5154 ± 0.0243 | 0.0615 ± 0.0002 | 1.00 ± 0.00× | 0.0298 ± 0.0000 |
| MFM + Flow2PC | 4.4720 ± 0.0157 | 0.0782 ± 0.0017 | 0.79 ± 0.02× | 0.0018 ± 0.0000 |

**mfm/eb5** (status: complete, student sha `ebdeecf3c582`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MFM + KDE (1k) | 2.2435 ± 0.0104 | 0.0361 ± 0.0033 | 1.74 ± 0.13× | 0.0031 ± 0.0000 |
| MFM + KDE (10k) | 2.2675 ± 0.0116 | 0.0622 ± 0.0007 | 1.00 ± 0.00× | 0.0297 ± 0.0000 |
| MFM + Flow2PC | 2.2125 ± 0.0133 | 0.0830 ± 0.0001 | 0.75 ± 0.01× | 0.0016 ± 0.0000 |

**mfm/multi5** (status: complete, student sha `5b0413874c60`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MFM + KDE (1k) | 4.7025 ± 0.0370 | 0.0355 ± 0.0015 | 1.78 ± 0.06× | 0.0032 ± 0.0000 |
| MFM + KDE (10k) | 4.7357 ± 0.0662 | 0.0630 ± 0.0019 | 1.00 ± 0.00× | 0.0299 ± 0.0000 |
| MFM + Flow2PC | 4.4872 ± 0.0256 | 0.0803 ± 0.0026 | 0.79 ± 0.04× | 0.0018 ± 0.0000 |

**mfm/st** (status: complete, student sha `719fa4cc5e49`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MFM + KDE (1k) | 7.4025 ± 0.0105 | 0.0380 ± 0.0014 | 1.64 ± 0.06× | 0.0029 ± 0.0000 |
| MFM + KDE (10k) | 7.3827 ± 0.0066 | 0.0623 ± 0.0006 | 1.00 ± 0.00× | 0.0293 ± 0.0000 |
| MFM + Flow2PC | 7.4007 ± 0.0059 | 0.0529 ± 0.0007 | 1.18 ± 0.02× | 0.0005 ± 0.0000 |

**mmfm/cite5** (status: complete, student sha `e1682fd37a77`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MMFM + KDE (1k) | 4.4730 ± 0.0140 | 0.0281 ± 0.0009 | 2.00 ± 0.10× | 0.0032 ± 0.0000 |
| MMFM + KDE (10k) | 4.4805 ± 0.0193 | 0.0562 ± 0.0024 | 1.00 ± 0.00× | 0.0298 ± 0.0000 |
| MMFM + Flow2PC | 4.4915 ± 0.0160 | 0.0705 ± 0.0023 | 0.80 ± 0.05× | 0.0018 ± 0.0000 |

**mmfm/eb_pca5** (status: complete, student sha `d39f43338a35`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MMFM + KDE (1k) | 2.3835 ± 0.0111 | 0.0282 ± 0.0017 | 1.99 ± 0.15× | 0.0031 ± 0.0000 |
| MMFM + KDE (10k) | 2.3812 ± 0.0109 | 0.0559 ± 0.0031 | 1.00 ± 0.00× | 0.0297 ± 0.0000 |
| MMFM + Flow2PC | 2.3500 ± 0.0123 | 0.0679 ± 0.0003 | 0.82 ± 0.05× | 0.0015 ± 0.0000 |

**mmfm/multi5** (status: complete, student sha `a99074473da1`)

| Method | Marginal NLL ↓ | Latency (ms/q) ↓ | Speedup ↑ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|
| MMFM + KDE (1k) | 4.5625 ± 0.0273 | 0.0274 ± 0.0018 | 1.86 ± 0.13× | 0.0032 ± 0.0000 |
| MMFM + KDE (10k) | 4.5741 ± 0.0285 | 0.0507 ± 0.0009 | 1.00 ± 0.00× | 0.0299 ± 0.0000 |
| MMFM + Flow2PC | 4.5372 ± 0.0245 | 0.0611 ± 0.0013 | 0.83 ± 0.01× | 0.0019 ± 0.0000 |

## 7. Lịch sử các batch (để tra cứu)

| Batch (dưới `outputs/distill/source-nll-direct/`) | Ngày | Preset | Job | Kết quả | Vai trò |
|---|---|---|---|---|---|
| `20261206T181551Z-798daf42` | 12-06 | (initial 8) | 64 | 62 complete, 2 failed | Nguồn promote mfm eb5/multi5/cite5, mmfm multi5/cite5 |
| `tuning-remaining-v2/20261208T022108Z-8f8c8e10` | 12-08 | remaining-v2 | 68 | 68 complete | Nguồn promote mfm/st, mmfm/{eb_pca5, st} |
| `tuning-remaining-v3/20261209T160916Z-51c44389` | 12-09 | remaining-v3 | 27 | 27 complete | Tuning 50/100D |
| `tuning-remaining-v4/20261210T183645Z-df3ab4e4` | 12-10 | remaining-v4 | 27 | 27 complete | Nguồn promote mmfm/multi100 |
| `tuning-remaining-v5/20261212T023245Z-5640a78b` | 12-12 | remaining-v5 | 27 | 27 complete | Nguồn promote 50/100D còn lại |
| `remaining-7/20261214T152400Z-c5b7d62c` | 12-14 | remaining-7 | 56 | 50 complete, 6 failed | Mục 4 |
| `remaining-7/20261216T085848Z-adapter-drift-resume` | 12-16 | remaining-7 | 6 | 6 failed | Resume lỗi provenance |
| `remaining-7/20261217T084009Z-6ba0b683` | 12-17 | remaining-7 | 16 | đang dở | Mục 5.1 |
| `remaining-7-v2/20261216T165751Z-e8e949d3` | 12-16 | remaining-7-v2 | 52 | chưa launch | Mục 5.3 |
| `remaining-7-v3/20261217T120303Z-88dd1777` | 12-17 | remaining-7-v3 | 24 | pending | Mục 5.2 |

Thế hệ cũ hơn (trước source-NLL-direct, giữ làm hồ sơ lịch sử): `outputs/distill/phase 1/`,
`phase2/` (có `main results/promotion_summary.json` riêng), `phase2-nll-only/`, `combine-loss/`,
`mfm-two-phase/cite50/`, `outputs/tuning/mfm-two-phase-source-nll/{cite100,st}/`,
`outputs/pretrain/phase1-reevaluation/`, `outputs/pretrain/non-distill/`. Recipe all-time NLL đã bị
gỡ khỏi code (commit `82c04b0`); không dùng các kết quả này để xếp hạng recipe hiện tại.

## 8. Chạy tiếp trên server mới (khi được phép chạy)

```bash
cd /data/pqhung_group/pdtung/flow2pc          # hoặc symlink tới repo mới
git checkout mmfm && git pull --ff-only origin mmfm
export FLOW2PC_PYTHON=/path/to/python         # nếu khác /data/nvidia/conda_envs/uffm/bin/python
# Kiểm tra teacher sau khi copy (so với bảng 2.1):
find "outputs/pretrain/mfm/main results" "outputs/pretrain/mmfm/main results" \
  \( -name '*.pt' -o -name '*.ckpt' \) -exec sha256sum {} + | cut -c1-12,65-

# 5.1 Resume batch 6ba0b683 (retry job fail/kill, resume từ last.pt):
bash outputs/distill/source-nll-direct/remaining-7/20261217T084009Z-6ba0b683/launch.sh
# 5.2 Chạy batch v3 đã prepare (KHÔNG prepare batch mới):
bash outputs/distill/source-nll-direct/remaining-7-v3/20261217T120303Z-88dd1777/launch.sh
# Tổng hợp:
$FLOW2PC_PYTHON scripts/run_mfm_mmfm_source_nll.py --summarize <BATCH>
```

> [!NOTE]
> Các `launch.sh` hardcode `ROOT`, `BATCH`, `--gpu 1` và budget 16 GB theo policy của server cũ
> (`AGENTS.md`). Sang server mới cần sửa `--gpu`/budget theo policy mới trước khi launch, và
> chỉ chạy **một** launcher mỗi lúc nếu muốn giữ tổng budget 16 GB (lúc snapshot có 2 launcher song
> song: `6ba0b683` workers=8 và v3 workers=4, mỗi cái tự cho budget 16 GB). Còn lại sau đó: chọn
> winner remaining-7 (gộp `c5b7d62c` cho 10 pair không bị ảnh hưởng + `6ba0b683`/v3 cho MFM
> arch/gom/lidar/sphere, không trộn teacher baseline), promote, rồi chạy E1/E2 cho các pair chưa có.

## Phụ lục A. Toàn bộ 56 run của `c5b7d62c`

`Student`/`Teacher` là W2 cho Beijing/GoM và W1 cho dataset khác.

| Method | Dataset | λ | lr | Steps | Status | Ckpt step | Val score | Student | Teacher |
|---|---|---|---|---|---|---|---|---|---|
| mfm | beijing | 0.5 | 0.001 | 40000 | complete | 32000 | 42.52 | 43.03 | 36.4 |
| mfm | beijing | 1.0 | 0.001 | 40000 | complete | 31000 | 44.62 | 44.82 | 36.4 |
| mfm | beijing | 1.5 | 0.001 | 40000 | complete | 24000 | 43.68 | 44.37 | 36.4 |
| mfm | beijing | 2.0 | 0.001 | 40000 | complete | 33000 | 45.2 | 45.15 | 36.4 |
| mfm | cell_tracking | 0.5 | 0.001 | 40000 | complete | 1000 | 73.94 | 73.99 | 64.19 |
| mfm | cell_tracking | 1.0 | 0.001 | 40000 | complete | 1000 | 73 | 73.29 | 64.19 |
| mfm | cell_tracking | 1.5 | 0.001 | 40000 | complete | 1000 | 73.91 | 74.24 | 64.19 |
| mfm | cell_tracking | 2.0 | 0.001 | 40000 | complete | 10000 | 74.82 | 75.02 | 64.19 |
| mfm | gom | 0.5 | 0.001 | 40000 | complete | 1000 | 0.9503 | 0.9997 | 0.1338 |
| mfm | gom | 1.0 | 0.001 | 40000 | complete | 1000 | 1.008 | 1.045 | 0.1338 |
| mfm | gom | 1.5 | 0.001 | 40000 | complete | 4000 | 1.013 | 1.027 | 0.1338 |
| mfm | gom | 2.0 | 0.001 | 40000 | failed | — | — | — | — |
| mfm | knot | 0.5 | 0.001 | 40000 | complete | 1000 | 3.518 | — | — |
| mfm | knot | 1.0 | 0.001 | 40000 | complete | 1000 | 3.621 | — | — |
| mfm | knot | 1.5 | 0.001 | 40000 | complete | 1000 | 3.614 | — | — |
| mfm | knot | 2.0 | 0.001 | 40000 | complete | 1000 | 3.463 | — | — |
| mfm | arch | 0.5 | 0.001 | 40000 | complete | 4000 | 0.07535 | 0.07382 | 0.09741 |
| mfm | arch | 1.0 | 0.001 | 40000 | complete | 5000 | 0.07253 | 0.07156 | 0.09741 |
| mfm | arch | 1.5 | 0.001 | 40000 | complete | 8000 | 0.07653 | 0.0724 | 0.09741 |
| mfm | arch | 2.0 | 0.001 | 40000 | failed | — | — | — | — |
| mfm | lidar | 0.5 | 0.001 | 40000 | complete | 10000 | 1.581 | 1.623 | 0.1723 |
| mfm | lidar | 1.0 | 0.001 | 40000 | complete | 10000 | 1.857 | 1.734 | 0.1723 |
| mfm | lidar | 1.5 | 0.001 | 40000 | failed | — | — | — | — |
| mfm | lidar | 2.0 | 0.001 | 40000 | failed | — | — | — | — |
| mfm | sphere | 0.5 | 0.001 | 40000 | complete | 10000 | 0.6718 | 0.6619 | 0.2753 |
| mfm | sphere | 1.0 | 0.001 | 40000 | complete | 7000 | 0.8531 | 0.8354 | 0.2753 |
| mfm | sphere | 1.5 | 0.001 | 40000 | failed | — | — | — | — |
| mfm | sphere | 2.0 | 0.001 | 40000 | failed | — | — | — | — |
| mmfm | arch | 0.5 | 0.001 | 40000 | complete | 17000 | 0.5714 | 0.5892 | 0.594 |
| mmfm | arch | 1.0 | 0.001 | 40000 | complete | 15000 | 0.5808 | 0.5909 | 0.594 |
| mmfm | arch | 1.5 | 0.001 | 40000 | complete | 9000 | 0.5706 | 0.5946 | 0.594 |
| mmfm | arch | 2.0 | 0.001 | 40000 | complete | 32000 | 0.5749 | 0.586 | 0.594 |
| mmfm | beijing | 0.5 | 0.001 | 40000 | complete | 1000 | 157.9 | 152.5 | 34.44 |
| mmfm | beijing | 1.0 | 0.001 | 40000 | complete | 1000 | 163.6 | 168.3 | 34.44 |
| mmfm | beijing | 1.5 | 0.001 | 40000 | complete | 1000 | 165 | 173.8 | 34.44 |
| mmfm | beijing | 2.0 | 0.001 | 40000 | complete | 1000 | 167.5 | 170.1 | 34.44 |
| mmfm | cell_tracking | 0.5 | 0.001 | 40000 | complete | 1000 | 211.8 | 206.8 | 72.58 |
| mmfm | cell_tracking | 1.0 | 0.001 | 40000 | complete | 1000 | 169.6 | 168.2 | 72.58 |
| mmfm | cell_tracking | 1.5 | 0.001 | 40000 | complete | 1000 | 160 | 160.5 | 72.58 |
| mmfm | cell_tracking | 2.0 | 0.001 | 40000 | complete | 1000 | 166 | 165.8 | 72.58 |
| mmfm | gom | 0.5 | 0.001 | 40000 | complete | 1000 | 1.453 | 1.541 | 0.1838 |
| mmfm | gom | 1.0 | 0.001 | 40000 | complete | 1000 | 1.553 | 1.59 | 0.1838 |
| mmfm | gom | 1.5 | 0.001 | 40000 | complete | 1000 | 1.554 | 1.589 | 0.1838 |
| mmfm | gom | 2.0 | 0.001 | 40000 | complete | 1000 | 1.6 | 1.647 | 0.1838 |
| mmfm | knot | 0.5 | 0.001 | 40000 | complete | 1000 | 7.714 | 8.011 | — |
| mmfm | knot | 1.0 | 0.001 | 40000 | complete | 1000 | 6.03 | 5.886 | — |
| mmfm | knot | 1.5 | 0.001 | 40000 | complete | 1000 | 5.389 | 5.273 | — |
| mmfm | knot | 2.0 | 0.001 | 40000 | complete | 1000 | 5.391 | 5.425 | — |
| mmfm | lidar | 0.5 | 0.001 | 40000 | complete | 24000 | 0.4082 | 0.4271 | 0.1454 |
| mmfm | lidar | 1.0 | 0.001 | 40000 | complete | 25000 | 0.4335 | 0.4334 | 0.1454 |
| mmfm | lidar | 1.5 | 0.001 | 40000 | complete | 38000 | 0.441 | 0.4446 | 0.1454 |
| mmfm | lidar | 2.0 | 0.001 | 40000 | complete | 37000 | 0.6787 | 0.6396 | 0.1454 |
| mmfm | sphere | 0.5 | 0.001 | 40000 | complete | 39000 | 0.6452 | 0.6311 | 0.5094 |
| mmfm | sphere | 1.0 | 0.001 | 40000 | complete | 9000 | 0.7344 | 0.7372 | 0.5094 |
| mmfm | sphere | 1.5 | 0.001 | 40000 | complete | 26000 | 0.7795 | 0.7567 | 0.5094 |
| mmfm | sphere | 2.0 | 0.001 | 40000 | complete | 26000 | 0.8115 | 0.8042 | 0.5094 |
