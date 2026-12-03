# UJIINDOORLOC (520-WAP WI-FI) — CROSS-MODALITY VALIDATION REPORT

- **Sparsity:** `96.54%` missing WAPs in Train (`17.99/520` active), `96.83%` in Official Validation (`16.48/520` active).
- **Task A (Building + Floor, 13 classes):** Official IPIN 2015 split (`Training=19,937` → `Validation=1,111`, imbalance `2.86×`).
- **Task B (SpaceID / Room-Level, 203 aligned spaces):** Because official `validationData.csv` has `SPACEID=0` for 100% of rows (`0/1,111` annotated), Task B uses a strictly leak-free **Global Chronological 80/20 Split by `TIMESTAMP`** inside `trainingData.csv` (`Train=15,949` earlier timestamps → `Test=3,988` later timestamps, `3,860` frames in `203` aligned seen rooms).

## 1. Wi-Fi Information-Theoretic Verification (Proposition 1 on Top-20 Active WAPs)

| Target | $\sum I(Z_{\text{raw}}; Y)$ (bits) | $\sum I(Z_{\text{mask}}; Y)$ (bits) | DPI Retention Ratio | Conditional Drift Reduction | SNR Gain |
|---|---:|---:|---:|---:|---:|
| **Building+Floor** (Split Drift) | `7.3030` | `5.7911` | **`79.30%`** | **`-78.52%`** | **`3.691×`** |
| **SpaceID** (Phone Drift) | `18.3906` | `9.3471` | **`50.83%`** | **`-67.10%`** | **`1.545×`** |

## 2. 5-Seed Performance Summary (Task A & Task B)

| Task | Experiment | Params | Macro-F1 (Mean ± Std) | Balanced Acc | Overall Acc |
|---|---|---:|---:|---:|---:|
| `UJI_TaskA_BuildingFloor` | `UJI_0_Raw520_CE` | 168,717 | **0.8504 ± 0.0153** | 0.8550 | 0.8614 |
| `UJI_TaskA_BuildingFloor` | `UJI_1_Mask520_CE` | 168,717 | **0.8138 ± 0.0044** | 0.8199 | 0.8261 |
| `UJI_TaskA_BuildingFloor` | `UJI_2_Concat1040_CE` | 301,837 | **0.8622 ± 0.0036** | 0.8716 | 0.8735 |
| `UJI_TaskA_BuildingFloor` | `UJI_3_Concat1040_SCE_Clip` | 301,837 | **0.8699 ± 0.0058** | 0.8785 | 0.8805 |
| `UJI_TaskB_SpaceID_Chrono` | `UJI_0_Raw520_CE` | 261,210 | **0.2239 ± 0.0123** | 0.2372 | 0.2538 |
| `UJI_TaskB_SpaceID_Chrono` | `UJI_1_Mask520_CE` | 261,210 | **0.2066 ± 0.0061** | 0.2220 | 0.2435 |
| `UJI_TaskB_SpaceID_Chrono` | `UJI_2_Concat1040_CE` | 394,330 | **0.2404 ± 0.0065** | 0.2553 | 0.2677 |
| `UJI_TaskB_SpaceID_Chrono` | `UJI_3_Concat1040_SCE_Clip` | 394,330 | **0.2323 ± 0.0073** | 0.2484 | 0.2633 |

## 3. Paired Statistical Significance Tests (5 Seeds)

| Task | Comparison | Mean Δ Macro-F1 | Paired t | Paired t p-value | Wilcoxon W | Wilcoxon p-value | Wins/5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `UJI_TaskA_BuildingFloor` | UJI_3_Concat1040_SCE_Clip vs UJI_0_Raw520_CE | **+0.0195** | 2.735 | `0.0522` | 0.0 | `0.0625` | 5/5 |
| `UJI_TaskA_BuildingFloor` | UJI_2_Concat1040_CE vs UJI_0_Raw520_CE | **+0.0117** | 1.626 | `0.1794` | 3.0 | `0.3125` | 3/5 |
| `UJI_TaskA_BuildingFloor` | UJI_1_Mask520_CE vs UJI_0_Raw520_CE | **-0.0367** | -6.662 | `0.0026` | 0.0 | `0.0625` | 0/5 |
| `UJI_TaskB_SpaceID_Chrono` | UJI_3_Concat1040_SCE_Clip vs UJI_0_Raw520_CE | **+0.0084** | 1.031 | `0.3609` | 3.0 | `0.3125` | 3/5 |
| `UJI_TaskB_SpaceID_Chrono` | UJI_2_Concat1040_CE vs UJI_0_Raw520_CE | **+0.0165** | 2.001 | `0.1160` | 2.0 | `0.1875` | 4/5 |
| `UJI_TaskB_SpaceID_Chrono` | UJI_1_Mask520_CE vs UJI_0_Raw520_CE | **-0.0173** | -3.646 | `0.0219` | 0.0 | `0.0625` | 0/5 |
