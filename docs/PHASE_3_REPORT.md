# PHASE 3 REPORT: Causal Topology Filtering & Open-Set Rejection

- **Base Model Evaluated:** `P2_C_OOF_BiGRU` (4 Folds × 3 Seeds = 12 Runs, strictly online inference, algorithmic latency `0.0s`).
- **Leak-Free Inner-Selected $\gamma^*$ (fit strictly on 3 train days' OOF):** `{'2023-04-10': 0.8, '2023-04-11': 0.8, '2023-04-12': 0.2, '2023-04-13': 0.5}`.

## 1. Causal-Forward Topology Filter Sensitivity ($\gamma$ Sweep)

| $\gamma$ | Closed Macro-F1 | Balanced Acc | Overall Acc | Rare-Room Recall | Trajectory Jump Rate |
|---:|---:|---:|---:|---:|---:|
| `0.0` *(Raw Argmax)* | **0.4415** | 0.4706 | 0.6379 | 0.3366 | 0.1172 |
| `0.2` | **0.4416** | 0.4706 | 0.6380 | 0.3366 | 0.1092 |
| `0.5` | **0.4416** | 0.4706 | 0.6380 | 0.3366 | 0.1016 |
| `0.8` | **0.4417** | 0.4706 | 0.6380 | 0.3366 | 0.0977 |
| `1.0` | **0.4417** | 0.4706 | 0.6380 | 0.3366 | 0.0977 |
| `Inner-CV` *(Leak-Free)* | **0.4416** | 0.4706 | 0.6380 | 0.3366 | 0.1016 |

- **Trajectory Jump Reduction (Leak-Free Inner-CV Filter vs Raw Argmax):** `0.1172` → `0.1016` (**-13.2%** erratic switching).

## 2. Open-Set Rejection on Clipped Logits ($Z_{\text{clip}}$)

| Test Day | Unseen Room | OOD Frames | Entropy AUROC | Entropy FPR@95 | Energy AUROC | Energy FPR@95 |
|---|---|---:|---:|---:|---:|---:|
| `2023-04-12` | `503` | 44 | **0.9217** | 0.2310 | **0.9613** | 0.1741 |
| `2023-04-13` | `510` | 35 | **0.6163** | 0.5804 | **0.6974** | 0.4398 |
