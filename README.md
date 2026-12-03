# RCL-Net v2 / RCL-HSMM: Strictly Causal, Noise-Resilient Indoor Localization

Official reproducible research repository for the Q1/Q2 journal extension of **RobustCausalLocNet (RCL-Net)** — combining **Information-Theoretic Input Auditing**, **46-Channel Binary Visibility + RSSI Representation**, **Dual-Scale (`3s + 10s`) Causal GRU (`181K` params)**, **Offline Bi-GRU Class-Conditional OOF Weighting**, **Online Explicit-Duration Causal HSMM (`0.0s` latency)**, and **Energy-Based Open-Set Rejection**.

Evaluated under strictly leak-free cross-day / cross-session / cross-modality protocols across **three independent benchmarks** (**ISAS 2026 Nursing Facility BLE**, **SPHERE Smart Home in a Box BLE**, and **UJIIndoorLoc 520-WAP Wi-Fi** — **253 total multi-seed runs, 0 errors**).

---

## Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    A["Raw RF Packets<br/>Tuple-Cap8 (-25.2% pkt drift)<br/>1-sec Aggregation"] --> B["Dual-View Input (46-ch)<br/>23 Std. RSSI + 23 Binary Mask<br/>(-47.2% CMI drift, 1.69x SNR)"]
    B --> C1["Short Branch (3s)<br/>Causal GRU (64-d)<br/>Short-Stay Rooms (2-5s)"]
    B --> C2["Long Branch (10s)<br/>Causal GRU (96-d)<br/>Stable Rooms"]
    C1 --> D["Fusion (160-d) -> Head<br/>Soft LogitClip (M=10)<br/>181K Params (199 KB INT8)"]
    C2 --> D
    D --> E1["Online Causal HSMM<br/>Explicit NegBin Sojourn (0.0s lag)<br/>-41.9% Jump Rate, 0.11 ms/frame"]
    D --> E2["Energy OOD Detector<br/>-T logsumexp(Z_clip / T)<br/>AUROC 0.961 (Room 503)"]
    T["Train Folds Only:<br/>Offline 2-layer Bi-GRU<br/>Class-Cond OOF -> SCE Loss"] -.-> D
```

---

## Master Multi-Dataset Results (5 Seeds: `[42, 102, 202, 302, 402]`)

### 1. Cross-Dataset & Cross-Modality Generalization

| Benchmark | Modality & Sparsity | Imbalance | Baseline (`Raw + CE`) Macro-F1 | Proposed System Macro-F1 | Gain ($\Delta$ F1) | Stability / Drift Proof |
|---|---|---:|---:|---:|---:|---|
| **ISAS 2026** *(Strict 21-Class Zero-Leakage)* | 23 BLE (`89.6%` missing) | `407.1×` | `0.4088 ± 0.0505` (`Abl_0`) | **`0.4368`** (`Abl_6`) / **`0.4391`** (`HSMM`) | **`+0.0280`** / **`+0.0303`** ($p = 0.0010$) | Jump Rate **`-41.9%`** (`0.0907 → 0.0527`) |
| **ISAS 2026** *(Matched-Class Closed-Set)* | 23 BLE (`89.6%` missing) | `407.1×` | `0.4431` (`Abl_0`) | **`0.4605`** (`Abl_6`) / **`0.4725`** (`HSMM`) | **`+0.0174`** / **`+0.0294`** ($p = 0.0064$) | Surpasses DASEL (`0.4438`) & RCL v1 (`0.4644`) |
| **SPHERE SHIB** *(Cal → Free-Living)* | 4 BLE (`39.2%` / `47.3%`) | `1.04×` Cal | `0.8490 ± 0.0086` (`SPH_0`) | `0.8516` (`SPH_2`) / `0.8481` (`SPH_3`, `-16%` params) | `+0.0026` / `-0.0009` *(n.s.)* | Jump Rate **`-32.4%`** ($p = 7.0\times 10^{-5}$, `5/5`) |
| **UJIIndoorLoc Task A** *(IPIN 2015, 13 cls)* | 520 Wi-Fi (`96.5%` missing) | `2.86×` | `0.8504 ± 0.0153` (`UJI_0`) | **`0.8699 ± 0.0058`** (`UJI_3`: Concat+SCE+Clip) | **`+0.0195`** (`5/5` wins, Acc **`88.05%`**) | Wi-Fi Mask SNR **`3.691×`** (**`-78.5%`** drift) |
| **UJIIndoorLoc Task B** *(Chrono 203 rooms)* | 520 Wi-Fi (`96.5%` missing) | `69.5×` | `0.2239 ± 0.0123` (`UJI_0`) | **`0.2404`** (`UJI_2`) / `0.2323` (`UJI_3`) | **`+0.0165`** (`4/5` wins) / `+0.0084` | Wi-Fi Phone Drift **`-67.1%`** (**`1.545×`** SNR) |

### 2. ISAS 2026 Additive Ablation Summary (4-Fold LODO × 5 Seeds = 20 Runs/Step)

| Step | Configuration | Params | Strict 21-Cl. F1 | Matched F1 | Balanced Acc | Jump Rate | Significance vs. Baseline |
|---|---|---:|---:|---:|---:|---:|---|
| `Abl_0` | Raw 23 RSSI + Causal GRU + Standard CE | 211,286 | `0.4088 ± 0.0505` | `0.4431` | `0.4349` | `0.1241` | Reference CE baseline |
| `Abl_1` | + Weighted CE (WCE) | 211,286 | `0.4260 ± 0.0299` | `0.4513` | `0.4571` | `0.1205` | — |
| `Abl_2` | + Reverse CE (SCE) | 211,286 | `0.4211 ± 0.0408` | `0.4555` | `0.4479` | `0.1514` | — |
| `Abl_3` | + Soft LogitClip ($M=10$) | 211,286 | `0.4302 ± 0.0472` | `0.4573` | `0.4572` | `0.1372` | — |
| `Abl_4` | + Global XGB OOF (RCL-Net v1 Baseline) | 211,286 | `0.4206 ± 0.0338` | `0.4497` | `0.4502` | `0.1389` | Reference RCL-Net v1 |
| `Abl_5` | + 46-Ch Binary Detection Mask (`P1_C`) | 214,230 | `0.4261 ± 0.0439` | `0.4501` | `0.4553` | `0.1217` | Seed-Std cut `0.0066 → 0.0040` |
| `Abl_6` | + Dual-Scale `3s+10s` & Bi-GRU Class-Cond OOF | **181,366** | `0.4368 ± 0.0491` | `0.4605` | `0.4657` | `0.0907` | Wilcoxon $p = 0.00315$ vs `Abl_4` (`16/20`) |
| **`HSMM`** | **+ Online Explicit-Duration Causal HSMM** | **181,366** | **`0.4391 ± 0.0614`** | **`0.4725`** | **`0.4819`** | **`0.0527`** | **Matched Wilcoxon $p = 0.0064$ vs `Abl_6` (`15/20`)** |

### 3. Single-Thread CPU Edge Deployment Benchmark (1,000-Frame Average)

| System | Parameters | FP32 Size | Dynamic INT8 Size | FP32 Latency | INT8 Latency | Algorithmic Latency |
|---|---:|---:|---:|---:|---:|---:|
| `Abl_4` Baseline RCL-Net v1 | 211,221 | `831.5 KB` | `221.8 KB` | `2.012 ms/frame` | `4.081 ms/frame` | `0.0s` |
| **`RCL-HSMM` (Proposed v2)** | **181,301 (`-14%`)** | **`718.1 KB`** | **`199.1 KB` (`-3.6×`)** | **`3.608 + 0.107 ms`** | **`4.531 + 0.107 ms`** | **`0.0s` (`> 215 Hz`)** |

---

## Key Scientific Findings & Scope Conditions

1. **Conditional Information Bottleneck (`Proposition 1`):** Binary detection masks satisfy the Data Processing Inequality on **23/23** ISAS beacons while cutting pure cross-day drift $I(Z; D \mid Y)$ by **`-47.19%`** (`1.693×` SNR gain) on BLE and **`-78.52%`** (`3.691×` SNR gain) on UJIIndoorLoc Wi-Fi. *Scope boundary:* Gains hold in ultra-sparse multi-sensor networks ($\ge 85\%$ missing), whereas dense 4-gateway homes (SPHERE, `39%` missing) rely on continuous RSSI gradients.
2. **Physical Data Ceilings (`Proposition 2`):** Exact Fano's Inequality ($1 - P_e^* \le 78.9\%\text{–}82.8\%$) and Cover-Hart 1-NN ($\le 74.01\%$) prove at least ~26% irreducible 1s overlap. Short sojourn times strongly correlate with global OOF over-penalization (Spearman $\rho = -0.5957, p = 0.0056$), directly motivating Class-Conditional Bi-GRU OOF.
3. **LogitClip Calibration & Online HSMM (`Proposition 3`):** Uncalibrated `Z_clip` (`T=1.0`) exhibits `ECE = 0.3320` (`83.9%` MSP > `0.99`, median logit margin `9.199` nats). Temperature scaling (`T=3.0`) cuts ECE by **`-69.3%`** (`0.1020`), and replacing 1st-order Markov persistence with **Online Explicit-Duration Causal HSMM** lifts Matched Macro-F1 to **`0.4725`** (`p = 0.0064`) while cutting erratic trajectory jumps by **`-41.9%`**.
4. **Open-Set Physical Audit:** Energy OOD achieves **`0.9613` AUROC** on Apr-12 unseen room `503` (rare-wing anchor beacons `B16/B17`, Energy gap `+5.066`) vs **`0.6974` AUROC** on Apr-13 room `510` (`83.43%` absorbed into adjacent room `511` via shared `B21/B22/B20` at `MSP = 0.9904`).

---

## Quickstart

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Verify single-thread CPU Edge FP32/INT8 benchmark (no dataset required)
python scripts/run_phase1_to_4_isas.py --edge-only

# 3. See REPRODUCIBILITY.md for dataset placement & full 3-benchmark execution
```

---

## Detailed Documentation Index
* [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — Exact commands to download data and reproduce all tables & figures
* [docs/STATISTICAL_CEILING_REPORT_VI.md](docs/STATISTICAL_CEILING_REPORT_VI.md) — XSTK inferential audit & Bayes ceiling analysis
* [docs/THEORETICAL_FRAMEWORK_AND_VERIFICATION.md](docs/THEORETICAL_FRAMEWORK_AND_VERIFICATION.md) — Propositions 1–3, Online Causal HSMM & Open-Set audit
* [docs/PHASE_1_REPORT.md](docs/PHASE_1_REPORT.md), [docs/PHASE_2_REPORT.md](docs/PHASE_2_REPORT.md), [docs/PHASE_3_REPORT.md](docs/PHASE_3_REPORT.md), [docs/PHASE_4_MASTER_ABLATION.md](docs/PHASE_4_MASTER_ABLATION.md) — Stage-by-stage ISAS 2026 reports
* [docs/EXTERNAL_VALIDATION_MASTER.md](docs/EXTERNAL_VALIDATION_MASTER.md) — Cross-domain SPHERE & UJIIndoorLoc master report
* [docs/WORKFLOW_REPORT_VI.md](docs/WORKFLOW_REPORT_VI.md) — Complete Vietnamese workflow summary
