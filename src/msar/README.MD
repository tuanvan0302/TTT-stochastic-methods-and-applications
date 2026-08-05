# PHÂN HỆ MS-AR: PHÁT HIỆN TRẠNG THÁI THỊ TRƯỜNG BẰNG MÔ HÌNH MARKOV-SWITCHING AUTOREGRESSION

Dự án nghiên cứu và áp dụng mô hình **Markov-Switching Autoregression (MS-AR)** để phân đoạn và phát hiện các chế độ thị trường tài chính ẩn (Market Regimes) từ dữ liệu giao dịch theo thời gian. Mô hình kết hợp động lực tự hồi quy giá (Autoregressive dynamics) và chuỗi chuyển trạng thái Markov (Hidden Markov Chain) nhằm phân tách các mức độ rủi ro của thị trường.

---

## 📌 TỔNG QUAN PHẦN VIỆC ĐÃ THỰC HIỆN

Trong dự án nhóm, phân hệ này đảm nhận vai trò mô hình hóa chuỗi thời gian có phụ thuộc thời gian (Time-dependent Regime Switching Model). Các nội dung đã hoàn thành bao gồm:

1. **Thiết kế kiến trúc Pipeline mô hình MS-AR hoàn chỉnh**:
   * Quản lý cấu hình linh hoạt thông qua Dataclass (`MSARConfig`).
   * Đóng gói mô hình `statsmodels.tsa.MarkovAutoregression` giúp huấn luyện bằng phương pháp Cực đại hóa Khả năng (Maximum Likelihood Estimation - MLE).
   * Tự động chuẩn hóa và sắp xếp nhãn trạng thái (0, 1, 2) theo thứ tự Độ biến động (Variance) tăng dần để đảm bảo tính nhất quán.
2. **Đánh giá ngoài mẫu chuẩn mực (Out-of-Sample Evaluation)**:
   * Áp dụng thuật toán làm trơn Kim Smoother / Hamilton Filter trên tập **Validation** (1,695 dòng) và **Test** (1,695 dòng) bằng bộ tham số đã học từ tập **Train** (7,909 dòng) nhằm tránh rò rỉ dữ liệu (Data Leakage).
3. **Thực nghiệm So sánh Mô hình (Model Comparison)**:
   * So sánh giữa mô hình **MS-AR Thuần túy (Pure)** và **MS-AR Mở rộng (Enhanced)** có kết hợp biến ngoại sinh (`Sentiment_z`, `RSI_z`, `volume_zscore_20_z`).
4. **Tự động hóa Báo cáo, Ghi Log & Trực quan hóa**:
   * Xây dựng hệ thống ghi log song song (`DualLogger`) tự động xuất kết quả ra màn hình và lưu file `.log`.
   * Tạo module vẽ biểu đồ (`MSARVisualizer`) tự động lưu ảnh đồ họa 300 DPI vào thư mục tương đối của dự án.
   * Tự động bóc tách và phân tích diễn giải ý nghĩa tài chính của từng Regime.

---

## 📁 CẤU TRÚC THƯ MỤC & CÔNG DỤNG TỪNG FILE

Phân hệ bao gồm 3 file Python chính nằm trong cùng một thư mục:

```text
msar/
├── config.py         # Quản lý tập trung các siêu tham số mô hình & cấu hình đầu vào
├── msar.py           # Pipeline huấn luyện, suy luận xác suất, trích xuất ma trận & đánh giá
├── run.py            # Script thực thi chính: Chạy thử nghiệm, ghi log & tạo biểu đồ
└── reports/          # Thư mục sản phẩm đầu ra (tự động tạo khi chạy run.py)
    ├── figures/
    │   └── msar/     # Chứa 4 file ảnh biểu đồ xuất ra (.png)
    └── logs/
        └── msar_experiment.log  # File ghi nhật ký toàn bộ kết quả thực nghiệm
```

### Chi tiết vai trò từng file code:

### 1. `config.py`
* **Công dụng**: Định nghĩa class `MSARConfig` chứa toàn bộ cấu hình bài toán.
* **Các tham số chính**:
  * `target_col`: Chuỗi thời gian mục tiêu (dùng `log_return_z`).
  * `exog_cols`: Danh sách các biến ngoại sinh (`None` hoặc `['Sentiment_z', 'RSI_z', 'volume_zscore_20_z']`).
  * `k_regimes`: Số lượng trạng thái ẩn (mặc định $k=3$).
  * `order`: Bậc trễ tự hồi quy AR($p$) (mặc định $p=1$).
  * `switching_trend`, `switching_ar`, `switching_variance`: Cấu hình cho phép Trung bình, Hệ số trễ và Phương sai thay đổi theo trạng thái.
  * `sort_by_variance`: Tự động sắp xếp nhãn trạng thái theo độ biến động tăng dần.

### 2. `msar.py`
* **Công dụng**: Chứa class `MSARPipeline` đóng vai trò là bộ não xử lý tính toán.
* **Các phương thức chính**:
  * `fit(df_train)`: Huấn luyện mô hình trên tập Train bằng MLE, xử lý lỗi không hội tụ bằng thuật toán dự phòng (`powell`).
  * `get_transition_matrix()`: Trích xuất Ma trận xác suất chuyển trạng thái $P_{ij}$.
  * `get_expected_durations()`: Tính thời gian lưu trú kỳ vọng ở mỗi trạng thái $E[D_i] = \frac{1}{1 - p_{ii}}$.
  * `transform(df_data)`: Suy luận xác suất `filtered` và `smoothed` cho tập Validation/Test bằng bộ tham số đã học.
  * `evaluate_out_of_sample()`: Tính toán Log-Likelihood, AIC, BIC ngoài mẫu.
  * `get_regime_statistics()`: Thống kê chỉ số tài chính ($Mean, Std, RSI, Sentiment$) theo từng Regime.

### 3. `run.py`
* **Công dụng**: Script điều khiển luồng thực thi chính (Execution Script).
* **Các chức năng chính**:
  * `setup_directories()`: Định vị đường dẫn tuyệt đối của file script để tự động tạo thư mục `reports/figures/msar/` và `reports/logs/`.
  * `DualLogger`: Bắt luồng `sys.stdout` để ghi dữ liệu ra cả Console và file `msar_experiment.log`.
  * `run_all_experiments()`: Quản lý lặp qua các Config để so sánh.
  * `print_regime_interpretations()`: Phân tích tự động đặc tính tài chính và chẩn đoán ý nghĩa từng Regime.
  * `MSARVisualizer`: Xuất 4 bộ biểu đồ so sánh chất lượng mô hình, ma trận chuyển trạng thái, hồ sơ rủi ro và chuỗi thời gian tô màu Regime.

---

## 🚀 HƯỚNG DẪN CHẠY MÔ HÌNH

### 1. Yêu cầu môi trường (Prerequisites)
Đảm bảo đã cài đặt các thư viện Python sau:
```bash
pip install numpy pandas matplotlib seaborn statsmodels
```

### 2. Thực thi chương trình
Đảm bảo file dữ liệu `market_features.csv` đã được tiền xử lý và nằm đúng đường dẫn. 

Chạy file `run.py` trực tiếp từ Terminal hoặc IDE:

```bash
python run.py
```

Mọi biểu đồ sẽ được tự động xuất vào thư mục `reports/figures/msar/` và toàn bộ kết quả văn bản được lưu tại `reports/logs/msar_experiment.log`.

---

## 📊 KẾT QUẢ THỰC NGHIỆM & PHÂN TÍCH

### 1. Bảng So sánh Chỉ số Mô hình (Model Selection Metrics)

Thử nghiệm so sánh giữa mô hình **MS-AR Thuần túy (Pure)** và **MS-AR Mở rộng (Enhanced)** trên 11,299 dòng dữ liệu:

| Mô hình | Tập dữ liệu | Số dòng ($N$) | Log-Likelihood | AIC Score | BIC Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MS-AR Thuần túy (Pure)** | **Train** | 7,908 | 1,187.53 | -2,345.07 | -2,240.43 |
| **MS-AR Thuần túy (Pure)** | **Validation** | 1,694 | -480.58 | 991.17 | **1,072.69** |
| **MS-AR Thuần túy (Pure)** | **Test (Out-of-Sample)** | 1,694 | **-2,365.47** | **4,760.94** | **4,842.46** |
| MS-AR Mở rộng (Enhanced) | Train | 7,908 | 1,376.13 | -2,716.25 | -2,590.69 |
| MS-AR Mở rộng (Enhanced) | Validation | 1,694 | -472.45 | **980.91** | 1,078.74 |
| MS-AR Mở rộng (Enhanced) | Test (Out-of-Sample) | 1,694 | -2,421.07 | 4,878.14 | 4,975.97 |

📌 **Kết luận**: **MS-AR Thuần túy (Pure) thắng thế hoàn toàn trên tập Test ngoài mẫu** với AIC (4,760.94) và BIC (4,842.46) thấp hơn đáng kể so với MS-AR Enhanced. Mô hình Enhanced bị hiện tượng **Overfitting** do các biến chỉ báo ngoại sinh (`RSI`, `Sentiment`) mang nhiều nhiễu ngắn hạn.

---

### 2. Bóc tách Ý nghĩa Tài chính của các Trạng thái (Regime Diagnostics)

Mô hình **MS-AR Pure** đã phân tách thị trường thành 3 chế độ rủi ro rõ rệt và nhất quán trên cả tập In-Sample và Out-of-Sample:

```text
REGIME 0: BÌNH ỔN / ĐI NGANG (Low Volatility / Calm)
  • Đánh giá chung  : Rủi ro rất thấp. Thị trường tích lũy biến động nhỏ.
  • Độ biến động (Std) trung bình : 0.0128 (~1.28%/ngày)
  • Phân bổ        : Train chiếm 57.46% (4,544 ngày) | Validation chiếm 2.60% (44 ngày)

REGIME 1: BIẾN ĐỘNG VỪA (Moderate Volatility / Normal)
  • Đánh giá chung  : Rủi ro trung bình. Thị trường xuất hiện sóng tăng/giảm ngắn hạn.
  • Độ biến động (Std) trung bình : 0.0355 (~3.55%/ngày)
  • Phân bổ        : Train (28.79%) | Validation (93.98%) | Test (67.18% - 1,138 ngày)

REGIME 2: HOẢNG LOẠN / KHỦNG HOẢNG (High Volatility / Crisis)
  • Đánh giá chung  : Rủi ro CỰC CAO. Giá cổ phiếu dao động giật cục với biên độ lớn.
  • Độ biến động (Std) trung bình : 0.2784 (~27.84%/ngày)
  • Phân bổ        : Train (13.75%) | Validation (3.42%) | Test (32.82% - 556 ngày)
```

---

### 3. Ma trận Chuyển trạng thái & Thời gian Lưu trú

Ma trận chuyển trạng thái ($P$) cho thấy cơ cấu dịch chuyển thị trường tuân theo tính chất phân cấp mượt mà, không bị nhảy cóc:

$$\begin{pmatrix} 
P_{00}=0.998 & P_{01}=0.003 & P_{02}=0.000 \\ 
P_{10}=0.002 & P_{11}=0.985 & P_{12}=0.025 \\ 
P_{20}=0.000 & P_{21}=0.012 & P_{22}=0.975 
\end{pmatrix}$$

* **Thời gian lưu trú kỳ vọng (Expected Duration)**:
  * **Regime 0 (Bình ổn)**: Kéo dài trung bình **~596 ngày giao dịch** (~2.3 năm).
  * **Regime 1 (Biến động vừa)**: Kéo dài trung bình **~65 ngày giao dịch**.
  * **Regime 2 (Khủng hoảng)**: Kéo dài trung bình **~40 ngày giao dịch**.

---

## 🖼️ SẢN PHẨM ĐẦU RA (OUTPUT ARTIFACTS)

Sau khi chạy `python run.py`, hệ thống tự động xuất các tập tin sau:

1. **File Log chi tiết**: `reports/logs/msar_experiment.log`
2. **4 File Biểu đồ chất lượng cao**:
   * `reports/figures/msar/01_model_metric_comparison.png`: Biểu đồ cột so sánh AIC/BIC/LogLikelihood giữa các mô hình.
   * `reports/figures/msar/02_transition_matrices.png`: Heatmap biểu diễn ma trận chuyển trạng thái.
   * `reports/figures/msar/03_out_of_sample_volatility.png`: Biểu đồ so sánh độ biến động trích xuất được trên tập Test.
   * `reports/figures/msar/04_regimes_over_time_test.png`: Biểu đồ chuỗi thời gian lợi suất được tô màu nền theo 3 trạng thái thị trường.