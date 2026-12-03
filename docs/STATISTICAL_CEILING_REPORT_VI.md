# BÁO CÁO PHÂN TÍCH THỐNG KÊ TOÀN DIỆN & ĐIỂM TRẦN KHAI THÁC INPUT DATA (INDOOR LOCALIZATION — ISAS 26)

*Phương pháp luận kế thừa và mở rộng từ quy trình Thống kê Mô tả – Thống kê Suy diễn (XSTK) kết hợp Lý thuyết Thông tin & Cận lỗi Bayes.*

---

## 1. Tổng quan Dữ liệu & Kiểm toán Cấu trúc (Data Lineage & Structural Audit)

Phân tích được thực hiện trên toàn bộ dữ liệu gốc [full_timestamp_labeled_ble.csv](../data/isas2026/full_timestamp_labeled_ble.csv) và tập chuẩn hóa [tuple_cap8_labeled_ble.csv](../data/isas2026/tuple_cap8_labeled_ble.csv):

| Chỉ số | Giá trị đo đạc | Ý nghĩa thống kê |
|---|---:|---|
| Tổng gói tin thô (`FULL`) | **1,099,957** | Dữ liệu thô trước khi kiểm soát packet-rate |
| Tổng gói tin `Tuple-Cap8` | **616,456** (giữ **56.04%**) | Giảm bias tốc độ phát giữa các ngày |
| Số frame 1-giây duy nhất | **23,584** | Mỗi giây có đúng 1 nhãn phòng (0 xung đột nhãn trong 1s) |
| Số Beacon thực tế | **23** (`B01`–`B23`) | *Phát hiện:* Pipeline cũ khai báo `N_BEACONS=25` thừa 2 kênh rỗng |
| Số Phòng (Classes) | **22** (20 phòng seen + 2 open-set) | `503` (44s ở Apr 12) & `510` (35s ở Apr 13) chỉ xuất hiện 1 ngày |
| Tổng số lượt ghé thăm (`Visits`) | **663** | Trung vị thời lượng = **11.0s** (IQR = **27.5s**, min = 1s, max = 1,112s) |
| Phân phối RSSI thô (`FULL`) | Mean = **-93.05 dBm**, SD = **4.22 dB** | Median = **-94.0 dBm**, IQR = **5.0 dB**, range `[-106, -74]` |

---

## 2. Thống kê Mô tả & Kiểm định Giả định theo Chuẩn XSTK

### 2.1. Phân phối theo Ngày & Khoảng tin cậy 95% (CI 95%)
Từ [02_day_descriptive_ci.csv](../results/isas/02_day_descriptive_ci.csv):

| Ngày | Số frame 1s | Số phòng | Số visits | Packet/s (`FULL`, CI 95%) | Packet/s (`Cap8`, CI 95%) | Active Beacons/s (CI 95%) | RSSI Mean (dBm, CI 95%) |
|---|---:|---:|---:|---|---|---|---|
| **2023-04-10** | 7,353 | 12 | 169 | **80.30** `[78.98, 81.62]` | 34.49 `[33.93, 35.05]` | **2.57** `[2.53, 2.61]` (Med=2) | -93.81 `[-93.88, -93.74]` |
| **2023-04-11** | 7,739 | 15 | 137 | **43.09** `[42.44, 43.75]` | 31.61 `[31.14, 32.09]` | **2.23** `[2.20, 2.27]` (Med=2) | -93.59 `[-93.65, -93.53]` |
| **2023-04-12** | 5,976 | 19 | 238 | **24.27** `[23.57, 24.96]` | 14.64 `[14.29, 14.98]` | **1.82** `[1.79, 1.85]` (**Med=1**) | -93.10 `[-93.20, -93.01]` |
| **2023-04-13** | 2,516 | 14 | 119 | **12.31** `[11.99, 12.63]` | 12.22 `[11.90, 12.54]` | **1.96** `[1.91, 2.01]` (Med=2) | -93.53 `[-93.65, -93.41]` |

**Insight 1 (Suy giảm mật độ & Độ thưa cực hạn):**
- Tốc độ gói tin `FULL` giảm **6.52 lần** từ ngày 10/04 (80.30 pkt/s) xuống ngày 13/04 (12.31 pkt/s).
- Số beacon bắt được trung bình mỗi giây chỉ từ **1.82 đến 2.57 / 23 beacons** (~90% ma trận đầu vào ở trạng thái missing `-110 dBm`). Riêng ngày 12/04, **trung vị chỉ là 1 beacon/giây**.

### 2.2. Kiểm định Phân phối chuẩn, Phương sai & Độc lập ($\chi^2$, Levene, Kruskal-Wallis)
1. **Kiểm định phân phối chuẩn ([04_normality_tests_by_day.csv](../results/isas/04_normality_tests_by_day.csv)):**
   - Cả 4 ngày đều lệch phải dương (Skewness = `0.562`–`0.826`, Kurtosis = `1.002`–`1.352`).
   - Shapiro-Wilk ($W \in [0.9627, 0.9803]$, $p \le 1.71 \times 10^{-20}$) và D'Agostino-Pearson ($K^2 \in [209.24, 706.24]$, $p \le 3.67 \times 10^{-46}$) **bác bỏ hoàn toàn giả thuyết phân phối chuẩn**.
2. **Kiểm định đồng nhất phương sai (Levene's Test):**
   - $F = 105.42$, $p = 8.60 \times 10^{-68} \ll 0.05$ $\rightarrow$ **Phương sai RSSI khác biệt cực mạnh giữa các ngày** (ngày 12/04 có $SD = 3.637$ dB vs ngày 11/04 có $SD = 2.786$ dB).
3. **Kiểm định phi tham số Kruskal-Wallis theo Ngày:**
   - $H = 127.13$, $p = 2.24 \times 10^{-27}$ $\rightarrow$ Tín hiệu RSSI có dịch chuyển phân phối có ý nghĩa thống kê giữa các ngày.
4. **Kiểm định Chi-bình phương (`Room` $\times$ `Day`):**
   - $\chi^2 = 6,841.38$, $df = 63$, $p \approx 0.0$, **Cramér's V = 0.3110** $\rightarrow$ Sự phân bố phòng phụ thuộc rất mạnh vào ngày thu thập (class-day confounding nghiêm trọng).

### 2.3. Kiểm định Đa cộng tuyến (VIF) & Chiều nội tại (PCA)
Từ [06_beacon_vif.csv](../results/isas/06_beacon_vif.csv) và [07_pca_intrinsic_dim.csv](../results/isas/07_pca_intrinsic_dim.csv):
- **VIF tối đa = 2.186** (`B20`), VIF trung bình = **1.583**, **0 beacon nào có VIF > 5**. Chỉ số điều kiện ma trận tương quan $\kappa = 12.10 < 30$.
- **PCA:** Cần **18/23** thành phần chính để đạt 90% phương sai và **21/23** thành phần để đạt 95% phương sai.
- **Insight 2:** 23 beacon **gần như trực giao và không đa cộng tuyến**. Việc cắt bỏ beacon bằng PCA hay Feature Selection thô bạo sẽ làm mất thông tin không gian thực sự.

![PCA và Biểu diễn đầu vào](../figures/statistical/fig3_input_representation_and_pca.png)

---

## 3. Phân hoạch Beacon: Tín hiệu Phòng vs. Nhiễu Trôi theo Ngày

Từ [05_beacon_inferential_audit.csv](../results/isas/05_beacon_inferential_audit.csv) và [08_mutual_information_signal_vs_shortcut.csv](../results/isas/08_mutual_information_signal_vs_shortcut.csv):

- **Nhóm Beacon Neo (High Room Signal, Low Day Drift):**
  - `B14`: Tỷ lệ bắt được `26.99%`, $\epsilon^2_{\text{room}} = 0.4397$, Cramér's V (Room) = `0.6719`, độ trôi theo ngày có điều kiện phòng chỉ `0.77 dB`, **Signal-to-Drift Ratio = 87.71**, $MI_{\text{room}} = 0.2630$ nats vs $MI_{\text{day}} = 0.0270$ nats.
  - `B23` ($\epsilon^2_{\text{room}} = 0.3803$, ratio `21.12`), `B15` (ratio `337k` / $MI_{\text{ratio}} = 116.5$), `B16` (ratio `75.69`), `B12` (ratio `37.86`). Các beacon hiếm (`B15`, `B16`, `B03`, `B02`, detection ~1–1.2%) đóng vai trò **"proximity anchor"** cực kỳ đặc hiệu cho một số phòng nhất định.
- **Nhóm Beacon Trôi mạnh (High Drift / Low Specificity):**
  - `B08` (độ trôi trung vị theo ngày lên tới **3.29 dB**, $W_1 = 2.21$ dB, ratio = `4.03`), `B21` (trôi **2.72 dB**, ratio = `3.10`), `B04` (xuất hiện nhiều nhất `44.36%` nhưng $\epsilon^2_{\text{room}}$ chỉ `0.1155`, trôi **2.35 dB**, $MI_{\text{ratio}} = 1.97$), `B18` (trôi **2.32 dB**, ratio = `3.66`).

![Tín hiệu Phòng vs Độ trôi theo Ngày của 23 Beacons](../figures/statistical/fig1_beacon_signal_vs_drift.png)

---

## 4. Xác định "Điểm Trần" (Theoretical & Empirical Ceilings) trong Khai thác Input Data

Từ [09_bayes_and_model_ceilings_1s.csv](../results/isas/09_bayes_and_model_ceilings_1s.csv), [10_input_representation_ceilings.csv](../results/isas/10_input_representation_ceilings.csv), và [11_temporal_window_ceilings.csv](../results/isas/11_temporal_window_ceilings.csv):

### 4.1. Điểm trần Lý thuyết Bayes ở độ phân giải 1 giây (Cover-Hart Bound)
- Entropy nhãn phòng: $H(Y) = \mathbf{2.545}$ bits (thấp hơn nhiều so với $\log_2(22) = 4.459$ bits do mất cân bằng lớp: `nurse station` 39.7%, `kitchen` 21.93%, `cafeteria` 20.62% chiếm **82.25%** dữ liệu).
- Với vector RSSI 1 giây (`23` beacons), kiểm định **1-NN trong ngày (Zero Domain Shift)** đạt Accuracy = **55.09%**. Theo định lý **Cover & Hart (1967)**, **Điểm trần Độ chính xác Bayes Tối ưu ($1 - R^*$)** là:
  $$\text{Bayes Accuracy Ceiling (1s)} \le \mathbf{74.01\%}$$
  Nói cách khác, **ít nhất 25.99% số frame 1-giây bị chồng lấn không thể phân tách về mặt vật lý** ngay cả khi không có domain shift giữa các ngày!
- Điểm trần **Within-Day Macro-F1 (1s)** của các bộ phân loại phi tuyến mạnh (`ExtraTrees-300`) là **0.3737** (Acc = **60.78%**).
- Khi chuyển sang **LODO (Cross-Day)** ở 1 giây: Macro-F1 tụt xuống còn **0.1845–0.1889** (Acc = **51.92%–53.18%**). Loại bỏ 79 frame open-set (`Closed-Set LODO`) chỉ tăng Macro-F1 thêm `+0.005` (`0.1896`), chứng minh **domain shift và độ thưa 1s mới là rào cản chính**, không phải open-set (open-set chỉ hạ trần tối đa từ `1.000` xuống `0.9690`).

### 4.2. Nghịch lý Biểu diễn Đầu vào (Detection Mask vs. Raw RSSI vs. Row-Normalization)
- **Chỉ dùng mặt nạ phát hiện nhị phân (`2_Detection_Mask_Only`, 0/1)** đạt LODO Accuracy **54.67%** (cao hơn cả `1_Raw_RSSI` **51.86%**) và LODO Macro-F1 **0.1818** (xấp xỉ `0.1848` của Raw RSSI)!
  - *Lý do từ MI:* Với `B14`, $MI_{\text{det}}(\text{room}) = 0.2548$ gần bằng $MI_{\text{rssi}}(\text{room}) = 0.2630$ (**96.9% thông tin nằm ở việc có bắt được beacon hay không**), trong khi nhiễu ngày $MI_{\text{day}}$ giảm **4.5 lần** (`0.0270` $\to$ `0.0060`).
- **Chuẩn hóa theo hàng (`Row-Centered` / `Within-Frame Rank`) làm GIẢM hiệu năng LODO** (`Macro-F1 = 0.1695` và `0.1675` < `0.1848`), vì trung vị chỉ có **1–2 beacon/giây** nên phép trừ max/mean theo hàng làm triệt tiêu thông tin khoảng cách tuyệt đối trên các frame chỉ có 1 beacon!

### 4.3. Nghịch lý Cửa sổ Thời gian (1s $\to$ 5s $\to$ 10s) & Điểm trần Biên Chuyển phòng
| Cửa sổ | Within-Day Acc (Oracle) | Within-Day Macro-F1 | LODO Acc (All) | LODO Macro-F1 (All) | LODO Acc (Stable 92.3%) | LODO Acc (Boundary $\pm 3\text{s}$, 7.7%) |
|---:|---:|---:|---:|---:|---:|---:|
| **1s** | 0.6081 | 0.3732 | 0.5186 | 0.1848 | 0.5333 | 0.3422 |
| **3s** | 0.7181 | 0.5850 | 0.5944 | 0.2411 | 0.6105 | 0.4019 |
| **5s** | 0.7877 | 0.7394 | 0.6166 | **0.2696** | 0.6344 | **0.4089** |
| **10s** | **0.8840** | **0.8773** | **0.6409** | 0.2525 | **0.6641** | 0.3808 |

**Insight 3 (Tại sao 10s phẳng tụt Macro-F1 nhưng Causal GRU 10s lại đạt 0.4644):**
- Tính liên tục theo thời gian rất cao (xác suất tự chuyển trạng thái Markov $P(Y_t = Y_{t-1}) = \mathbf{0.9865}$), nên trong điều kiện lý tưởng (Within-Day), mở rộng cửa sổ lên 10s đẩy trần lên **0.8773** Macro-F1.
- Nhưng dưới **LODO với đặc trưng tổng hợp phẳng (`mean/std/delta`)**, cửa sổ **5s** đạt đỉnh Macro-F1 (`0.2696`) và Accuracy tại vùng biên (`0.4089`), còn **10s bị tụt Macro-F1 xuống `0.2525`** vì **10+ phòng thiểu số có trung vị thời gian ghé thăm chỉ 2–5 giây** (`515`: 2s, `503`: 2s, `508`: 2s, `511`: 3s, `523`/`520`/`502`/`501`: 4s). Cửa sổ 10s phẳng làm nhòe tín hiệu các phòng ngắn này bởi phòng trước đó!
- Điều này giải thích chính xác về mặt toán học vì sao kiến trúc **Causal GRU (`RobustCausalLocNet`, neo tại thời điểm cuối $t=10$)** kết hợp **Consensus-Weighted SCE Loss** có thể vượt qua trần ML phẳng (`0.2696`) để đạt **0.4644 LODO Macro-F1** — vì GRU giữ được sự tập trung nhân quả tại giây hiện tại $t$ thay vì lấy trung bình làm nhòe 10 giây quá khứ.

![Điểm trần theo Cửa sổ thời gian và Hiệu ứng vùng biên](../figures/statistical/fig2_bayes_and_window_ceilings.png)

### 4.4. Nút thắt Chồng lấn Không gian theo Từng Phòng ([12_per_room_bayes_ceiling.csv](../results/isas/12_per_room_bayes_ceiling.csv))
Ngay cả với **5-NN trong cùng ngày (không có domain shift)**:
- **Nhóm phòng bất khả thi ở 1s (Bayes F1 $\le 0.10$):** `518` (**0.000**, nhầm 51.4% sang `nurse station`), `508` (**0.085**, nhầm 52.3% sang `nurse station`), `517` (**0.089**), `510` (**0.100**).
- **Cặp không gian mở lớn nhất:** `cafeteria` (4,862s) và `kitchen` (5,173s) nhầm lẫn chéo cực mạnh (**38.77%** `cafeteria` $\to$ `kitchen`; **30.76%** `kitchen` $\to$ `cafeteria`), tạo ra ngưỡng lỗi không thể triệt tiêu chỉ bằng RSSI 1s.
- **Vùng đệm `nurse station`:** Hút phần lớn nhầm lẫn từ `cleaning` (39.1%), `hallway` (34.7%), `520` (33.8%), `511` (26.8%).

![Điểm trần F1 theo từng phòng và cặp nhầm lẫn lớn nhất](../figures/statistical/fig4_per_room_ceiling_and_visit_duration.png)

---

## 5. Kết luận & Hàm ý Hành động (Actionable Insights để Chạm Trần)

1. **Xác lập Điểm trần Thực tế cho Input Data hiện tại:**
   - **Trần 1-giây (Zero Drift):** Accuracy $\le \mathbf{74.01\%}$ (Cover-Hart), Macro-F1 $\approx \mathbf{0.37}$ (do chồng lấn vật lý `kitchen`/`cafeteria` và độ thưa 1–2 beacon/s).
   - **Trần Chuỗi 10-giây (Zero Drift / Oracle):** Accuracy $\approx \mathbf{88.4\%}$, Macro-F1 $\approx \mathbf{0.877}$.
   - **Trần LODO Thực tế (Cross-Day):** Flat ML chạm trần ở **0.270 Macro-F1** (cửa sổ 5s); kiến trúc nhân quả chuỗi + xử lý nhiễu nhãn (`RobustCausalLocNet`) đã đẩy lên **0.4644**, vẫn còn dư địa tăng trưởng tới khoảng **0.55–0.65** (trần thực tế khi trừ đi 2 lớp open-set và 4 phòng có $N < 45$ giây).
2. **3 Đòn bẩy Khai thác Input Data chưa được tận dụng tối đa:**
   - **Tách kênh Binary Detection Mask (`0/1`) làm nhánh đặc trưng song song với RSSI:** Do 96.9% thông tin phòng ở `B14` nằm ở việc có bắt được sóng hay không và giảm **4.5×** độ trôi theo ngày, việc đưa thêm 23 kênh mask nhị phân (ít nhạy cảm với cross-day RSSI shift) vào input của GRU/ML là hướng nâng cấp trực tiếp và an toàn nhất.
   - **Loại bỏ 2 kênh đệm thừa (`N_BEACONS`: $25 \to 23$) và gắn trọng số/chuẩn hóa theo độ tin cậy Beacon:** Các beacon có `Signal-to-Drift Ratio` thấp (`B08`, `B21`, `B04`, trôi 2.3–3.3 dB) cần được dropout hoặc domain-adversarial regularize mạnh hơn các beacon neo (`B14`, `B23`, `B15`).
   - **Xử lý Đa thang thời gian (Multi-scale 3s + 10s) thay vì 10s đơn lẻ:** Do các phòng thiểu số có thời lượng ghé thăm trung vị chỉ 2–5 giây, việc kết hợp đặc trưng ngắn hạn (3s) để bắt các phòng lướt nhanh và dài hạn (10s) để ổn định `nurse station`/`kitchen`/`cafeteria` sẽ giải quyết trực tiếp nút thắt tụt F1 ở vùng biên chuyển phòng.
