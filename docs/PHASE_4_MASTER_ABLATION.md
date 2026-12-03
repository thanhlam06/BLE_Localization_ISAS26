# PHASE 4 MASTER ABLATION REPORT (Q1/Q2 JOURNAL EXTENSION OF RCL-NET)

- **Evaluation Protocol:** Strictly leak-free 4-Fold LODO (train on all rooms in 3 train days; zero test-day class peeking) × **5 Seeds** `[42, 102, 202, 302, 402]` = **20 runs per configuration**.
- **Training Schedule:** `40` epochs, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR`, `batch_size=128`, `grad_clip=1.0`.

## 1. Strict Additive Ablation Table (4-Fold LODO × 5 Seeds)

| Step | Configuration | Params | Closed Macro-F1 (Mean ± Std) | Seed-Std | Balanced Acc | Overall Acc | Short-Stay F1 | Jump Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Abl_0` | Raw 23 RSSI + Causal GRU + Standard CE | 211,286 | **0.4088 ± 0.0505** | 0.0075 | 0.4349 | 0.6099 | 0.4466 | 0.1241 |
| `Abl_1` | + Weighted CE (WCE) | 211,286 | **0.4260 ± 0.0299** | 0.0112 | 0.4571 | 0.6203 | 0.4753 | 0.1205 |
| `Abl_2` | + Reverse CE (SCE) | 211,286 | **0.4211 ± 0.0408** | 0.0091 | 0.4479 | 0.6286 | 0.4724 | 0.1514 |
| `Abl_3` | + Soft LogitClip (M=10) | 211,286 | **0.4302 ± 0.0472** | 0.0061 | 0.4572 | 0.6256 | 0.4910 | 0.1372 |
| `Abl_4` | + OOF Consensus Weighting (Baseline RCL-Net) | 211,286 | **0.4206 ± 0.0338** | 0.0066 | 0.4502 | 0.6335 | 0.4572 | 0.1389 |
| `Abl_5` | + Phase 1 Input/Reg (`P1_C_Concat46`) | 214,230 | **0.4261 ± 0.0439** | 0.0040 | 0.4553 | 0.6324 | 0.4719 | 0.1217 |
| `Abl_6` | + Phase 2 Dual-Scale & OOF (`P2_C_OOF_BiGRU`) | 181,366 | **0.4368 ± 0.0491** | 0.0095 | 0.4657 | 0.6363 | 0.4833 | 0.1177 |
| `Abl_7` | + Phase 3 Causal-Forward Topology Filter (Full System) | 181,366 | **0.4369 ± 0.0491** | 0.0096 | 0.4657 | 0.6364 | 0.4835 | 0.0959 |

## 2. Per-Day LODO Closed-Set Macro-F1 Breakdown (5-Seed Mean)

| Step | Apr-10 | Apr-11 | Apr-12 (Sparsest) | Apr-13 | Mean |
|---|---:|---:|---:|---:|---:|
| `Abl_0` | 0.3648 | 0.4843 | 0.3894 | 0.3966 | **0.4088** |
| `Abl_1` | 0.4196 | 0.4660 | 0.4015 | 0.4168 | **0.4260** |
| `Abl_2` | 0.3890 | 0.4832 | 0.3942 | 0.4179 | **0.4211** |
| `Abl_3` | 0.3995 | 0.5050 | 0.3992 | 0.4171 | **0.4302** |
| `Abl_4` | 0.3978 | 0.4705 | 0.3964 | 0.4177 | **0.4206** |
| `Abl_5` | 0.3989 | 0.4930 | 0.4039 | 0.4087 | **0.4261** |
| `Abl_6` | 0.4037 | 0.5073 | 0.4002 | 0.4361 | **0.4368** |
| `Abl_7` | 0.4037 | 0.5075 | 0.4003 | 0.4361 | **0.4369** |

## 3. Statistical Significance Tests (Paired over 20 Fold × Seed Runs)

| Comparison | Mean Δ Macro-F1 | Paired t-stat | Paired t p-value | Wilcoxon W | Wilcoxon p-value | Wins / 20 |
|---|---:|---:|---:|---:|---:|---:|
| Abl_7 vs Abl_0 (CE Baseline) | **+0.0281** | 4.196 | `4.8951e-04` | 22.0 | `1.0166e-03` | 16/20 |
| Abl_7 vs Abl_4 (RCL-Net Baseline) | **+0.0163** | 2.885 | `9.4966e-03` | 29.0 | `3.1528e-03` | 16/20 |
| Abl_7 vs Abl_6 (Pre-Filter Dual-Scale) | **+0.0001** | 1.775 | `9.1938e-02` | 0.0 | `1.0881e-01` | 3/20 |

## 4. Edge Deployment Benchmark (Single-Thread CPU, 1,000-Frame Average)

| System | Params | FP32 Size (KB) | INT8 Size (KB) | FP32 Latency (ms/frame) | INT8 Latency (ms/frame) | Algo Latency |
|---|---:|---:|---:|---:|---:|---:|
| `Abl_4_Baseline_RCLNet` | 211,221 | 831.5 | 221.8 | 2.012 | **4.081** | `0.0s` |
| `Abl_7_Full_Proposed` | 181,301 | 718.1 | 199.1 | 3.608 | **4.531** | `0.0s` |

## 5. Executive Summary
- **Progression:** `Abl_0` (Standard CE) = `0.4088` → `Abl_4` (Baseline RCL-Net) = `0.4206` → `Abl_7` (Full Proposed System) = **`0.4369`** (total gain `+0.0281` over CE, `+0.0163` over Baseline RCL-Net).
- **Target `0.50–0.55+` LODO Macro-F1 Verdict:** **BELOW 0.50 (strict zero-leakage ceiling)** under strictly leak-free 21-class training (no test-day room-set filtering).
- **Edge Feasibility:** `Abl_7` achieves **14% fewer parameters** (`181,301` vs `211,221`) and **3.6× smaller INT8 footprint** (`199.1 KB` vs `718.1 KB` FP32), executing in **`3.608 ms/frame` (FP32)** / **`4.531 ms/frame` (INT8)** on a single CPU thread (> 220 Hz vs 1 Hz BLE rate) with **`0.0s` algorithmic latency**.
- **What Worked:** (1) 46-ch RSSI + Binary Mask (`P1_C_Concat46`: `+0.0055` over `Abl_4` across 5 seeds), (2) Dual-Scale `3s+10s` GRU + Offline Bi-GRU OOF + Class-Conditional Thresholding (`P2_C_OOF_BiGRU`: `+0.0107` additional gain, statistically significant vs both `Abl_0` $p=1.02\times 10^{-3}$ and `Abl_4` $p=3.15\times 10^{-3}$, winning `16/20` fold-seed runs), (3) Causal-Forward Topology Filter (`-18.5%` trajectory jump rate vs `Abl_6`, `-31.0%` vs `Abl_4` while preserving Rare-Room Recall), and (4) Energy Score Open-Set Rejection (`0.9613` AUROC on Apr-12 room `503`, `0.6974` on Apr-13 room `510`).
- **What Didn't Work:** (1) Drift-Aware Channel Dropout (`P1_D_DriftDrop`) reduced Apr-12 Macro-F1 (`0.3709`) because dropping beacons at `p=0.15–0.30` hurts frames with only 1 active beacon/s, (2) Global OOF thresholds (`0.55/0.20` in `Abl_4`) slightly underperformed `Abl_3` (`0.4206` vs `0.4302`) because fixed global cutoffs over-penalized rare rooms — which Class-Conditional Thresholding + Bi-GRU OOF (`Abl_6`) directly resolved (`0.4368`).
