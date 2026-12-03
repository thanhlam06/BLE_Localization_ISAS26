# BÁO CÁO WORKFLOW NGHIÊN CỨU & THỰC NGHIỆM TỔNG THỂ (ISAS 26 — RCL-NET Q1/Q2 EXTENSION)

**Cập nhật:** 2026-12-03  
**Phạm vi:** Tổng hợp toàn bộ quy trình từ Kiểm toán Thống kê Suy diễn (XSTK) & Điểm trần Bayes đến hoàn thiện Pipeline Ablation 4 Pha (188 runs), Kiểm định Ý nghĩa Thống kê, Đánh giá Matched-Class vs. Strict Zero-Leakage, và Benchmark Triển khai Edge CPU.

---

## 1. Sơ đồ Luồng Công việc Tổng thể (End-to-End Research Workflow)

```mermaid
flowchart TD
    S0["Stage 0: Dữ liệu Thô & Tiền xử lý<br/>1,099,957 gói FULL → 616,456 gói Tuple-Cap8<br/>23,584 frame 1s | 23 Beacons | 22 Phòng | 4 Ngày"]
    S1["Stage 1: Kiểm toán Thống kê Suy diễn (XSTK)<br/>Shapiro-Wilk, Levene, Kruskal-Wallis, Chi-Square, VIF, PCA"]
    S2["Stage 2: Phân tích Điểm trần Lý thuyết (Ceiling)<br/>MI Signal/Drift, Cover-Hart Bayes Bound, Window 1s-10s"]
    P1["Phase 1: Input Refactoring & Drift Regularization<br/>P1_A Raw23 | P1_B Mask23 | P1_C Concat46 | P1_D DriftDrop<br/>(4-Fold LODO × 3 Seeds = 48 runs)"]
    P2["Phase 2: Multi-Scale Causal GRU & OOF Upgrade<br/>P2_A DualScale | P2_B OOF_ClassCond | P2_C OOF_BiGRU<br/>(4-Fold LODO × 3 Seeds = 36 runs)"]
    P3["Phase 3: Online Topology Filter & Open-Set Rejection<br/>Causal-Forward Markov Filter (Inner-CV γ*)<br/>Energy & Entropy OOD trên Z_clip (503 & 510)"]
    P4["Phase 4: Master 5-Seed Ablation & Verification<br/>Abl_0 → Abl_7 (4 Folds × 5 Seeds = 20 runs/config)<br/>Paired t-test, Wilcoxon, CPU Edge FP32/INT8"]
    P5["Audit Bổ sung: Strict 21-Class vs. Matched-Class<br/>Đánh giá độ lệch không gian lớp giữa Paper gốc & Zero-Leakage"]

    S0 --> S1 --> S2 --> P1
    P1 -->|"Winner: P1_C_Concat46<br/>(F1=0.4278)"| P2
    P2 -->|"Winner: P2_C_OOF_BiGRU<br/>(F1=0.4415, 181K params)"| P3
    P3 -->|"γ* Inner-CV & Energy AUROC=0.9613"| P4
    P4 --> P5
```

---

## 2. Giai đoạn Tiền thực nghiệm: Kiểm toán Thống kê (XSTK) & Điểm trần Input Data

**Thư mục:** `src/analysis/` & `figures/statistical/`  
**Báo cáo nguồn:** [STATISTICAL_CEILING_REPORT_VI.md](./STATISTICAL_CEILING_REPORT_VI.md)

| Hạng mục kiểm toán | Kết quả định lượng | Hàm ý thiết kế mô hình |
|---|---|---|
| **Cấu trúc kênh & Độ thưa** | Thực tế có **23 beacons** (`B01`–`B23`), trung bình chỉ **1.82–2.57 beacons/s** (Apr-12 trung vị = **1 beacon/s**). Tốc độ gói tin `FULL` giảm **6.52×** từ Apr-10 (`80.30`) $\rightarrow$ Apr-13 (`12.31`). | Loại bỏ 2 kênh rỗng thừa (`N_BEACONS: 25 → 23`); tránh drop beacon quá mạnh trên khung hình thưa. |
| **Kiểm định XSTK** | Shapiro-Wilk bác bỏ chuẩn ($p \le 1.71 \times 10^{-20}$); Levene bác bỏ đồng nhất phương sai ($F=105.42, p=8.60 \times 10^{-68}$); Kruskal-Wallis xác nhận trôi ngày ($H=127.13, p=2.24 \times 10^{-27}$); $\chi^2$ `Room×Day` có **Cramér's V = 0.3110**. | Bắt buộc dùng kiểm định phi tham số và chuẩn hóa/chống nhiễu theo ngày trong giao thức LODO. |
| **Đa cộng tuyến (VIF & PCA)** | $\text{VIF}_{\max}=2.186$, $\text{VIF}_{\text{mean}}=1.583$ (`0` beacon > 5); PCA cần **18/23** PC (90%) và **21/23** PC (95%). | Không dùng PCA nén chiều; giữ nguyên toàn bộ 23 beacon vật lý. |
| **Điểm trần Bayes (1s vs 10s)** | 1s Within-Day 1-NN = `55.09%` $\implies$ **Cover-Hart Bayes Acc Ceiling $\le 74.01\%$** (`Within-Day F1 = 0.3737`). 10s Within-Day Oracle = `88.40%` Acc / `0.8773` F1. | Tín hiệu 1s có ít nhất ~26% chồng lấn vật lý (đặc biệt `kitchen` $\leftrightarrow$ `cafeteria` nhầm 30.8%/38.8%); bắt buộc khai thác chuỗi thời gian. |
| **Nghịch lý Cửa sổ Thời gian** | 10+ phòng thiểu số có trung vị lượt ghé thăm chỉ **2–5s** (`515`, `503`, `508`: 2s; `511`: 3s; `523`/`520`/`502`/`501`: 4s). Flat ML 10s tụt F1 so với 5s (`0.2525` vs `0.2696`). | Thiết kế kiến trúc **Dual-Scale Causal GRU (`3s + 10s`)** để vừa giữ ổn định phòng lớn vừa bắt nhanh phòng ghé thăm ngắn. |
| **Tín hiệu Nhị phân & Phân hóa Beacon** | Trên `B14`, **96.9%** Mutual Information phòng nằm ở trạng thái phát hiện `0/1` trong khi độ trôi ngày giảm **4.5×**. Nhóm trôi mạnh: `B08` (`3.29 dB`), `B21` (`2.72 dB`), `B04` (`2.35 dB`), `B18` (`2.32 dB`). | Thử nghiệm ghép **23 kênh Binary Detection Mask (`46ch`)** và **Drift-Aware Channel Dropout** ở Phase 1. |

---

## 3. Thiết kế Kỹ thuật & Kỷ luật Thực nghiệm (`exp_q1_ablation/`)

Toàn bộ hệ thống được modular hóa hoàn chỉnh dưới `src/`, `scripts/`, `configs/`, `results/`, `docs/`:
* **Zero Data Leakage (Strict 4-Fold LODO):** Mỗi fold tách riêng 3 ngày train (`2023-04-10..13`), fit toàn bộ `StandardScaler`, `LabelEncoder` (trên đầy đủ 20–21 phòng có trong 3 ngày train), `class_weights`, `OOF Committee`, và ma trận chuyển trạng thái Markov $T$ **tuyệt đối chỉ trên 3 ngày train**. Cửa sổ trượt 10 giây cô lập hoàn toàn theo ngày.
* **Strict Causality (`0.0s` Algorithmic Latency):** Tại thời điểm $t$, mọi mô hình suy luận chỉ được nhìn $[t-9, \dots, t]$. Riêng Offline 2-layer Bi-GRU OOF ở Phase 2 chỉ chạy trên 3 ngày train để tạo trọng số mẫu $w_i$.
* **CPU Resilience & Reproducibility:** Tối ưu đa tiến trình CPU (`3 workers × 2 OpenMP threads`, `n_jobs=1` cho XGBoost tránh deadlock OpenMP trên Windows), cơ chế Resume/Skip theo `(experiment_id, fold, seed)` trong [all_runs.csv](../results/isas/all_runs.csv), cache OOF trên đĩa (`results/oof_cache/`), lưu toàn bộ logits test (`results/predictions/`) và checkpoint (`results/checkpoints/`). Tổng cộng **188/188 lượt chạy hoàn tất với `0` lỗi**.

---

## 4. Kết quả Từng Pha Thực nghiệm (Phase 1 $\rightarrow$ Phase 4)

### 4.1. Phase 1: Input Refactoring & Drift-Aware Regularization (4 Folds × 3 Seeds = 12 runs/config)
Nguồn: [PHASE_1_REPORT.md](./PHASE_1_REPORT.md)

| Experiment | Input | Params | Closed Macro-F1 (Mean ± Std) | Seed-Std | Bal-Acc | Overall Acc | Apr-12 F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `P1_A_Raw23` | 23 RSSI | 211,286 | 0.4220 ± 0.0329 | 0.0050 | 0.4514 | 0.6337 | 0.4039 |
| `P1_B_Mask23` | 23 Binary Mask | 211,286 | 0.4096 ± 0.0579 | 0.0019 | 0.4400 | 0.6192 | 0.3580 |
| **`P1_C_Concat46`** *(Winner)* | **23 RSSI + 23 Mask** | 214,230 | **0.4278 ± 0.0347** | **0.0040** | **0.4577** | 0.6326 | 0.4018 |
| `P1_D_DriftDrop` | 46ch + Drift Dropout | 214,230 | 0.4164 ± 0.0513 | 0.0119 | 0.4496 | **0.6425** | 0.3709 |

* **Quyết định cổng (Gate 1):** Chọn **`P1_C_Concat46`** (`use_drift_dropout=False`) chuyển tiếp sang Phase 2. Drift-Aware Channel Dropout làm giảm mạnh F1 ngày Apr-12 (`0.3709`) do ngày này trung vị chỉ còn 1 beacon/s.

---

### 4.2. Phase 2: Dual-Scale Causal GRU & OOF Committee Upgrade (4 Folds × 3 Seeds)
Nguồn: [PHASE_2_REPORT.md](./PHASE_2_REPORT.md)

| Experiment | Kiến trúc & OOF | Params (`<350K`) | Closed Macro-F1 | Bal-Acc | Overall Acc | Boundary ±3s Acc | Short-Stay F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `P1_C_Concat46` *(Ref)* | Single-Scale 10s + XGB Global | 214,230 | 0.4278 ± 0.0347 | 0.4577 | 0.6326 | 0.4249 | 0.4673 |
| `P2_A_DualScale` | Dual-Scale `3s(64)+10s(96)` + XGB Global | **181,366** | 0.4174 ± 0.0429 | 0.4467 | 0.6357 | 0.4267 | 0.4551 |
| `P2_B_OOF_ClassCond` | Dual-Scale + XGB **Class-Cond** | **181,366** | 0.4275 ± 0.0507 | 0.4533 | 0.6369 | **0.4283** | 0.4767 |
| **`P2_C_OOF_BiGRU`** *(Winner)* | Dual-Scale + **Offline Bi-GRU Class-Cond** | **181,366** | **0.4415 ± 0.0572** | **0.4706** | **0.6379** | 0.4225 | **0.4927** |

* **Quyết định cổng (Gate 2):** Chọn **`P2_C_OOF_BiGRU`** — nhẹ hơn baseline **14% tham số** (`181K` vs `211K`), nâng Short-Stay Rooms F1 từ `0.4673` lên **`0.4927`**, và tăng Closed Macro-F1 lên **`0.4415`** (`+0.0195` so với `P1_A_Raw23`).

---

### 4.3. Phase 3: Online Causal-Forward Topology Filter & Open-Set Rejection
Nguồn: [PHASE_3_REPORT.md](./PHASE_3_REPORT.md)

* **Causal-Forward Filtering** ($\hat{P}_t \propto P_{\text{model}}(t) \odot (T^\top \hat{P}_{t-1})^\gamma$, chọn $\gamma^*$ không rò rỉ trên OOF tập train: Apr-10 `0.8`, Apr-11 `0.8`, Apr-12 `0.2`, Apr-13 `0.5`):
  * Giảm nhiễu nhảy quỹ đạo (`Jump Rate`) từ `0.1172` $\rightarrow$ `0.1016` (**`-13.2%`** trên 3 seeds; **`-18.5%`** trên 5 seeds `0.1177` $\rightarrow$ `0.0959`) trong khi giữ nguyên tuyệt đối `Rare-Room Recall = 0.3366` và nhích nhẹ `Closed Macro-F1` (`0.4415` $\rightarrow$ `0.4416`).
* **Open-Set Rejection trên $Z_{\text{clip}}$:**

| Test Day | Unseen Room | Số frame OOD | Entropy AUROC | Entropy FPR@95 | **Energy AUROC** | **Energy FPR@95** |
|---|---|---:|---:|---:|---:|---:|
| `2023-04-12` | `503` | 44 | 0.9217 | 0.2310 | **0.9613** | **0.1741** |
| `2023-04-13` | `510` | 35 | 0.6163 | 0.5804 | **0.6974** | **0.4398** |

---

### 4.4. Phase 4: Master 5-Seed Ablation (`[42, 102, 202, 302, 402]`), Kiểm định Thống kê & Edge Benchmark
Nguồn: [PHASE_4_MASTER_ABLATION.md](./PHASE_4_MASTER_ABLATION.md) và [eval_matched_comparison.py](../scripts/eval_matched_comparison.py)

#### Bảng Ablation Cộng dồn 8 Bước (20 runs/cấu hình — Song hành cả Strict 21-Class & Matched-Class)

| Step | Cấu hình | Params | **Strict 21-Class F1** *(Zero-Leakage)* | **Matched-Mask F1** *(Khớp lớp test)* | Strict Bal-Acc | Matched Bal-Acc | Jump Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| `Abl_0` | Raw 23 RSSI + Causal GRU + Standard CE | 211,286 | 0.4088 ± 0.0505 | 0.4431 | 0.4349 | 0.4998 | 0.1241 |
| `Abl_1` | + Weighted CE (WCE) | 211,286 | 0.4260 ± 0.0299 | 0.4513 | 0.4571 | 0.5105 | 0.1205 |
| `Abl_2` | + Reverse CE (SCE) | 211,286 | 0.4211 ± 0.0408 | 0.4555 | 0.4479 | 0.5080 | 0.1514 |
| `Abl_3` | + Soft LogitClip ($M=10$) | 211,286 | 0.4302 ± 0.0472 | 0.4573 | 0.4572 | 0.5140 | 0.1372 |
| `Abl_4` | + Global OOF Weighting (Baseline RCL-Net) | 211,286 | 0.4206 ± 0.0338 | 0.4497 | 0.4502 | 0.5071 | 0.1389 |
| `Abl_5` | + 46-Ch Binary Mask (`P1_C_Concat46`) | 214,230 | 0.4261 ± 0.0439 | 0.4501 | 0.4553 | 0.5079 | 0.1217 |
| `Abl_6` | + Dual-Scale `3s+10s` & Bi-GRU Class-Cond OOF | **181,366** | 0.4368 ± 0.0491 | 0.4605 | 0.4657 | 0.5207 | 0.1177 |
| **`Abl_7`** | **+ Causal-Forward Filter (Full Proposed)** | **181,366** | **0.4369 ± 0.0491** | **0.4606** | **0.4657** | **0.5207** | **0.0959** |

#### Kiểm định Ý nghĩa Thống kê (Paired trên 20 cặp Fold × Seed — Strict 21-Class)
* **`Abl_7` vs `Abl_0` (Standard CE):** $\Delta = \mathbf{+0.0281}$, Paired $t = 4.196$ ($p = 4.90 \times 10^{-4}$), Wilcoxon $W = 22.0$ (**$p = 1.02 \times 10^{-3}$**), thắng **`16/20`** lượt.
* **`Abl_7` vs `Abl_4` (Baseline RCL-Net):** $\Delta = \mathbf{+0.0163}$, Paired $t = 2.885$ ($p = 9.50 \times 10^{-3}$), Wilcoxon $W = 29.0$ (**$p = 3.15 \times 10^{-3}$**), thắng **`16/20`** lượt.

#### Edge Deployment Benchmark (Single-Thread CPU, trung bình 1,000 frames)
* **`Abl_4` (Baseline RCL-Net):** `211,221` params | FP32 = `831.5 KB` (`2.012 ms/frame`) | INT8 = `221.8 KB` (`4.081 ms/frame`) | Algo Latency = `0.0s`.
* **`Abl_7` (Full Proposed System):** **`181,301` params (-14%)** | FP32 = **`718.1 KB`** (`3.608 ms/frame`) | INT8 = **`199.1 KB` (-3.6×)** (`4.531 ms/frame`) | Algo Latency = **`0.0s`** (> 220 Hz so với tốc độ mẫu BLE 1 Hz).

---

## 5. Tổng hợp Bài học Cốt lõi & Lộ trình Tiếp theo

### Những phát hiện khoa học có giá trị đăng báo Q1/Q2
1. **Giải mã sự đánh đổi giữa Protocol nghiêm ngặt và Protocol cũ:** Việc train trên đủ 20–21 lớp (không lọc trước `common_rooms` theo tập test) làm giảm điểm danh nghĩa `~0.024–0.034` F1 so với việc khớp lớp (`0.4369` vs `0.4606`), nhưng loại bỏ hoàn toàn nguy cơ bị phản biện bắt lỗi *test-set label-space leakage* và mở khóa khả năng đánh giá **Open-Set Rejection (`0.9613` AUROC)**.
2. **Vì sao Global OOF (`0.55/0.20`) bị hụt hơi ở `Abl_4` và được giải cứu bởi `Abl_6`:** Trên 21 lớp cực kỳ mất cân bằng, ngưỡng toàn cục vô tình phạt nặng các phòng thiểu số (khiến `Abl_4 = 0.4206` thấp hơn `Abl_3 = 0.4302`). Chuyển sang **Offline Bi-GRU OOF + Class-Conditional Thresholding** kết hợp **Dual-Scale `3s+10s`** lập tức khắc phục triệt để (`0.4368` Strict / `0.4605` Matched, $p = 0.00315$).
3. **Training Loss `~0.9–1.3` là Sàn Nhiễu Bayes:** `Abl_0` (CE) ép train loss xuống `0.05–0.09` nhưng LODO F1 thấp nhất (`0.4088`), chứng minh không nên tối ưu giảm sâu training loss trên dữ liệu BLE nhiều chồng lấn không gian.

### Các bước tiếp theo khuyến nghị (Next Actions)
1. *(Tùy chọn đối chiếu 1-1 paper cũ)* Chạy nhánh **Matched-Class Retrain** (lọc `common_rooms` trước khi train) cho `Abl_4` vs `Abl_7` (5 seeds) để bổ sung bảng phụ lục so sánh trực tiếp với mốc `0.4644` của paper tiền nhiệm.
2. *(Tối ưu hậu xử lý nhẹ)* Kiểm tra **Temperature Scaling ($T_{\text{cal}} > 1$)** trước khi đưa vào `Causal-Forward Filter` (do `Z_clip = 10·tanh(z/10)` tạo xác suất softmax sắc nhọn nên bộ lọc hiện chủ yếu giảm Jump Rate `-31%` mà ít lật nhãn ở các frame biên).
3. *(Viết bài báo)* Chuyển trực tiếp 4 bảng Markdown trong [PHASE_4_MASTER_ABLATION.md](./PHASE_4_MASTER_ABLATION.md) và 4 biểu đồ trong `Statistical_Ceiling_Analysis/` vào bản thảo LaTeX.
