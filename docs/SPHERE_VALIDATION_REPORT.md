# SPHERE 'SMART HOME IN A BOX' — EXTERNAL CROSS-DOMAIN BLE VALIDATION REPORT

- **Protocol:** Strictly leak-free Train = 15 Calibration Sessions (`7,140` 1s frames, `4` gateways, `4` rooms, missing `39.15%`) → Test = Free-Living Session (`5,546` 1s frames, missing `47.34%`, imbalance `4.81×`).
- **Causal Constraint:** Strictly causal 10s window (`0.0s` latency); $\gamma^* = 1.0$ selected via Calibration session-grouped OOF (zero test peeking), exact 1-second timestamps (`datetime64[s]`).

## 1. 5-Seed Performance Summary

| Experiment | Params | Macro-F1 (Mean ± Std) | Balanced Acc | Overall Acc | Boundary ±3s Acc | Jump Rate |
|---|---:|---:|---:|---:|---:|---:|
| `SPH_0_Raw_CE` | 207,684 | **0.8490 ± 0.0086** | 0.8654 | 0.9053 | 0.7134 | **0.0296** |
| `SPH_1_MaskOnly_CE` | 207,684 | **0.6610 ± 0.0018** | 0.6870 | 0.7268 | 0.5473 | **0.0492** |
| `SPH_2_BaseRCL` | 207,684 | **0.8516 ± 0.0098** | 0.8655 | 0.9052 | 0.7423 | **0.0251** |
| `SPH_3_Concat_Dual_OOF` | 174,116 | **0.8481 ± 0.0099** | 0.8653 | 0.9048 | 0.7358 | **0.0277** |
| `SPH_4_Full_CausalFilter` | 174,116 | **0.8429 ± 0.0120** | 0.8594 | 0.9012 | 0.7045 | **0.0200** |

## 2. Paired Statistical Significance Tests (5 Seeds)

| Comparison | Metric | Mean Δ | Paired t | Paired t p-value | Wilcoxon W | Wilcoxon p-value | Wins/5 |
|---|---|---:|---:|---:|---:|---:|---:|
| SPH_4_Full_CausalFilter vs SPH_0_Raw_CE | `macro_f1` | **-0.0061** | -0.692 | `0.5273` | 5.0 | `0.6250` | 2/5 |
| SPH_4_Full_CausalFilter vs SPH_0_Raw_CE | `jump_rate` | **-0.0096** | -16.997 | `0.0001` | 0.0 | `0.0625` | 5/5 |
| SPH_4_Full_CausalFilter vs SPH_2_BaseRCL | `macro_f1` | **-0.0087** | -1.370 | `0.2425` | 3.0 | `0.3125` | 1/5 |
| SPH_4_Full_CausalFilter vs SPH_2_BaseRCL | `jump_rate` | **-0.0051** | -18.526 | `0.0000` | 0.0 | `0.0625` | 5/5 |
| SPH_3_Concat_Dual_OOF vs SPH_2_BaseRCL | `macro_f1` | **-0.0035** | -0.615 | `0.5719` | 5.0 | `0.6250` | 2/5 |
| SPH_3_Concat_Dual_OOF vs SPH_2_BaseRCL | `jump_rate` | **+0.0027** | 4.621 | `0.0099` | 0.0 | `0.0625` | 0/5 |
| SPH_4_Full_CausalFilter vs SPH_3_Concat_Dual_OOF | `macro_f1` | **-0.0052** | -3.521 | `0.0244` | 0.0 | `0.0625` | 0/5 |
| SPH_4_Full_CausalFilter vs SPH_3_Concat_Dual_OOF | `jump_rate` | **-0.0077** | -23.932 | `0.0000` | 0.0 | `0.0625` | 5/5 |
