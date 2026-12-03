# PHASE 2 REPORT: Multi-Scale Causal Architecture & OOF Upgrade

- **Built on Phase 1 Winner:** `P1_C_Concat46` (`input_mode=concat46`, `use_drift_dropout=False`).
- **Parameter Budget Verification (`< 350K`):** Dual-Scale Causal GRU (`short=64, long=96`) = **181,366 params** (PASS).
- **Phase 2 Winner Carried to Phase 3:** **`P2_C_OOF_BiGRU`** (Closed-Set Macro-F1 = **0.4415 ± 0.0572**).

## 1. Comparison vs. Phase 1 Winner (4 Folds × 3 Seeds)

| Experiment | Params | Closed Macro-F1 | Balanced Acc | Overall Acc | Stable Acc | Boundary ±3s Acc | Short-Stay Rooms F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P1_C_Concat46` | 214,230 | **0.4278 ± 0.0347** | 0.4577 | 0.6326 | 0.6543 | 0.4249 | **0.4673** |
| `P2_A_DualScale` | 181,366 | **0.4174 ± 0.0429** | 0.4467 | 0.6357 | 0.6577 | 0.4267 | **0.4551** |
| `P2_B_OOF_ClassCond` | 181,366 | **0.4275 ± 0.0507** | 0.4533 | 0.6369 | 0.6590 | 0.4283 | **0.4767** |
| `P2_C_OOF_BiGRU` | 181,366 | **0.4415 ± 0.0572** | 0.4706 | 0.6379 | 0.6608 | 0.4225 | **0.4927** |

## 2. Per-Day Closed-Set Macro-F1 Breakdown

| Experiment | Apr-10 | Apr-11 | Apr-12 | Apr-13 |
|---|---:|---:|---:|---:|
| `P1_C_Concat46` | 0.4088 | 0.4814 | 0.4018 | 0.4193 |
| `P2_A_DualScale` | 0.3941 | 0.4804 | 0.3919 | 0.4032 |
| `P2_B_OOF_ClassCond` | 0.3794 | 0.4998 | 0.3970 | 0.4341 |
| `P2_C_OOF_BiGRU` | 0.3930 | 0.5266 | 0.4059 | 0.4406 |
