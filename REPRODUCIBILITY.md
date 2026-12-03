# Reproducibility Guide

This guide provides the exact steps to acquire the datasets (excluded from Git via `.gitignore` for repository hygiene) and reproduce every table, statistical test, and benchmark in the paper.

---

## 1. Environment Setup

Tested on Python 3.11–3.14 (CPU-only x86_64, 8 cores; runs identically on Linux/macOS/Windows):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Windows OpenMP Note:** All scripts automatically set `KMP_DUPLICATE_LIB_OK=TRUE`, `torch.set_num_threads(2)` per worker, and `n_jobs=1` on XGBoost to avoid OpenMP deadlocks between PyTorch and XGBoost on Windows CPU.

---

## 2. Dataset Acquisition (Place Under `/data/`)

### A. ISAS 2026 Nursing Facility BLE Dataset
Place the labeled BLE CSV files (from the Sozolab / ISAS 2026 challenge release) at:
```text
data/isas2026/full_timestamp_labeled_ble.csv
data/isas2026/tuple_cap8_labeled_ble.csv
```
*(To regenerate `tuple_cap8_labeled_ble.csv` from the full-timestamp CSV, invoke `src.data.tuple_cap8.apply_tuple_cap8`.)*

### B. SPHERE "Smart Home in a Box" (Public GitHub)
```bash
git clone --depth 1 https://github.com/rymc/a-dataset-for-indoor-localization-using-a-smart-home-in-a-box data/sphere/repo
```

### C. UJIIndoorLoc (UCI Machine Learning Repository, ID 310)
```bash
python -c "import urllib.request, zipfile, pathlib; d=pathlib.Path('data/uji'); d.mkdir(parents=True, exist_ok=True); z=d/'uji.zip'; urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip', z); zipfile.ZipFile(z).extractall(d)"
```

---

## 3. Reproducing Every Research Stage

### Stage 1–2: XSTK Statistical Audit, Cover-Hart/Fano Bounds & CMI Verification
```bash
python scripts/run_stage1_2_statistical_audit.py \
  --full-csv data/isas2026/full_timestamp_labeled_ble.csv \
  --cap8-csv data/isas2026/tuple_cap8_labeled_ble.csv \
  --out-dir results/isas
```
*Verified outputs stored in:* `results/isas/` and `results/theory_hsmm/prop1_beacon_cmi_dpi.csv`.

### Phase 1–4: ISAS 2026 5-Seed Strict LODO Ablation (`Abl_0` – `Abl_6`)
```bash
python scripts/run_phase1_to_4_isas.py \
  --cap8-csv data/isas2026/tuple_cap8_labeled_ble.csv \
  --epochs 40 --workers 3 --seeds 42 102 202 302 402
```
*Resume-safe:* Already completed `(experiment_id, fold, seed)` rows in `results/isas/all_runs.csv` are automatically skipped.

### Phase 3 & Theory: Online Explicit-Duration Causal HSMM & Energy Open-Set Rejection
```bash
python scripts/run_theory_and_hsmm.py \
  --cap8-csv data/isas2026/tuple_cap8_labeled_ble.csv \
  --pred-dir results/predictions \
  --model-id P2_C_OOF_BiGRU --t-cal 2.0 --eta 0.5 --d-max 120
```
*Verified 20-run Inner-LODO results stored in:* `results/theory_hsmm/task2_hsmm_summary.csv` and `results/theory_hsmm/task2_hsmm_significance.csv`.

### CPU Single-Thread Edge Benchmark (FP32 & Dynamic INT8)
```bash
python scripts/run_phase1_to_4_isas.py --edge-only
```
*Verified outputs stored in:* `results/isas/phase4_edge_benchmark.json`.

### External Cross-Domain & Cross-Modality Validation (SPHERE BLE & UJIIndoorLoc Wi-Fi)
```bash
python scripts/run_external_validation.py \
  --benchmark all \
  --sphere-repo data/sphere/repo \
  --uji-dir data/uji/UJIndoorLoc \
  --seeds 42 102 202 302 402
```
*Verified 65-run outputs stored in:* `results/external/external_runs.csv` and `results/external/stat_tests.csv`.
