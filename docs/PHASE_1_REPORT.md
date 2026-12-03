# PHASE 1 REPORT: Input Refactoring & Drift-Aware Regularization

- **Protocol:** Strict 4-Fold LODO (zero test-day class peeking) × 3 Seeds `[42, 102, 202]`, `40` epochs, `batch_size=128`, `AdamW(lr=1e-3)`.
- **Best Base Input Carried to `P1_D_DriftDrop`:** `P1_C_Concat46` (`input_mode=concat46`).
- **Overall Phase 1 Winner Carried to Phase 2:** **`P1_C_Concat46`** (Closed-Set Macro-F1 = **0.4278 ± 0.0347**).

## 1. Summary Table (4 Folds × 3 Seeds = 12 Runs per Config)

| Experiment | Params | Closed Macro-F1 (Mean ± Std) | Seed-Std | Balanced Acc | Overall Acc | Apr-10 F1 | Apr-11 F1 | **Apr-12 F1** | Apr-13 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_A_Raw23` | 211,286 | **0.4220 ± 0.0329** | 0.0050 | 0.4514 | 0.6337 | 0.3921 | 0.4706 | **0.4039** | 0.4216 |
| `P1_B_Mask23` | 211,286 | **0.4096 ± 0.0579** | 0.0019 | 0.4400 | 0.6192 | 0.3833 | 0.5017 | **0.3580** | 0.3956 |
| `P1_C_Concat46` | 214,230 | **0.4278 ± 0.0347** | 0.0040 | 0.4577 | 0.6326 | 0.4088 | 0.4814 | **0.4018** | 0.4193 |
| `P1_D_DriftDrop` | 214,230 | **0.4164 ± 0.0513** | 0.0119 | 0.4496 | 0.6425 | 0.3698 | 0.4733 | **0.3709** | 0.4518 |

## 2. Key Phase 1 Observations
- **Apr-12 Breakdown (sparsest day, median 1 beacon/s):** `P1_A_Raw23` = `0.4039` vs Winner `P1_C_Concat46` = `0.4018` (delta = `-0.0021`).
- **Selected Input Configuration for Phase 2:** `input_mode=concat46`, `use_drift_dropout=False`.
