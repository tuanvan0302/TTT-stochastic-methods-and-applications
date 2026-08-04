# Phát hiện trạng thái thị trường bằng Gaussian HMM

Dự án sử dụng **Mô hình Markov ẩn Gaussian** (*Gaussian Hidden Markov Model – Gaussian HMM*) để phát hiện và đánh giá các trạng thái ẩn của thị trường tài chính từ dữ liệu giá cổ phiếu. Mục tiêu là nhận diện các chế độ thị trường như tăng trưởng, suy giảm, đi ngang hoặc biến động mạnh.

## Thông tin đề tài

| Hạng mục | Nội dung |
| --- | --- |
| Tên đề tài | Phát hiện và đánh giá các trạng thái ẩn của thị trường tài chính bằng mô hình Markov ẩn Gaussian |
| Bộ dữ liệu | Stock Market Dataset for Predictive Analysis – Kaggle |
| Code tham khảo | [hidden-regime/hidden-regime](https://github.com/hidden-regime/hidden-regime), [hmmlearn/hmmlearn](https://github.com/hmmlearn/hmmlearn) |
| Độ khó | Khá đến nâng cao – 4/5 |

## Mô tả bài toán

Bài toán hướng tới việc **phát hiện và đánh giá các trạng thái ẩn của thị trường tài chính** từ dữ liệu giao dịch theo thời gian bằng mô hình **Markov ẩn Gaussian** (*Gaussian Hidden Markov Model – Gaussian HMM*).

Trong thực tế, thị trường có thể ở nhiều chế độ như tăng trưởng, suy giảm, đi ngang hoặc biến động mạnh. Những chế độ này không được ghi nhận trực tiếp và không có nhãn sẵn; thay vào đó, dữ liệu chỉ chứa các đại lượng quan sát như giá mở cửa, giá cao nhất, giá thấp nhất, giá đóng cửa, khối lượng giao dịch, chỉ báo kỹ thuật và điểm tâm lý thị trường.

Bài toán vì vậy thuộc nhóm **học máy không giám sát trên dữ liệu chuỗi thời gian**. Gaussian HMM được dùng để suy luận trạng thái thị trường ở từng thời điểm, đồng thời mô hình hóa cách thị trường chuyển đổi giữa các trạng thái đó.

## Mục tiêu

- Tiền xử lý dữ liệu giao dịch và xây dựng bộ đặc trưng tài chính phù hợp.
- Huấn luyện Gaussian HMM với các số lượng trạng thái khác nhau.
- Suy luận trạng thái thị trường tại mỗi thời điểm bằng chuỗi Viterbi và xác suất hậu nghiệm.
- Lựa chọn số trạng thái tối ưu bằng AIC, BIC và tính khả diễn giải tài chính.
- Phân tích lợi suất, rủi ro, ma trận chuyển trạng thái và thời gian lưu trú của từng chế độ.
- Kiểm tra độ ổn định và khả năng tổng quát hóa bằng walk-forward validation.
- So sánh Gaussian HMM với Markov-Switching AR và các mô hình nền GMM, Time-Series K-means.
- Trực quan hóa các trạng thái trên biểu đồ giá và chuỗi thời gian.

## Dữ liệu và đặc trưng đầu vào

Bộ dữ liệu **Stock Market Dataset for Predictive Analysis** trên Kaggle được sử dụng làm nguồn dữ liệu chính. Tùy các cột sẵn có, bộ đặc trưng có thể gồm:

- lợi suất giá cổ phiếu, ưu tiên log return;
- độ biến động của lợi suất theo cửa sổ thời gian;
- biên độ dao động giá trong ngày;
- mức thay đổi khối lượng giao dịch;
- các chỉ báo kỹ thuật như RSI và MACD;
- điểm tâm lý thị trường (nếu bộ dữ liệu có cung cấp).

Mỗi quan sát là một vector đặc trưng tại một thời điểm. Gaussian HMM giả định rằng vector này được sinh ra từ một phân phối Gaussian riêng, tương ứng với trạng thái thị trường ẩn tại thời điểm đó.

## Mô hình

Quan sát tại thời điểm \(t\), ký hiệu \(X_t\), được sinh ra từ trạng thái ẩn \(Z_t\). Chuỗi trạng thái tuân theo chuỗi Markov, còn phân phối quan sát của mỗi trạng thái là Gaussian đa biến:

```text
P(Zₜ | Zₜ₋₁), với Xₜ | Zₜ = k ~ N(μₖ, Σₖ)
```

| Trạng thái | Diễn giải dự kiến |
| --- | --- |
| 0 | Thị trường tăng: lợi suất dương, biến động thấp đến vừa |
| 1 | Thị trường giảm: lợi suất âm, biến động cao |
| 2 | Thị trường đi ngang hoặc biến động bất thường |

Số trạng thái và ý nghĩa thực tế sẽ được xác định từ dữ liệu, không ấn định cố định từ đầu.

## Phương pháp và phân công nhóm

> **Phạm vi riêng:** tiền xử lý dữ liệu và xây dựng đặc trưng đầu vào được thực hiện riêng. Sau đó, cả ba thành viên dùng cùng bộ dữ liệu, cùng tập đặc trưng, cùng khoảng thời gian và cùng cách chia walk-forward để bảo đảm kết quả có thể so sánh công bằng.

Công việc được chia theo thuật toán. Mỗi thành viên tự chịu trách nhiệm **toàn bộ quy trình thực nghiệm** của phần mình: cấu hình, huấn luyện, chọn siêu tham số, suy luận/phân cụm, đánh giá walk-forward, trực quan hóa và nhận xét.

| Thành viên | Thuật toán phụ trách | Lý do cân bằng |
| --- | --- | --- |
| Người 1 | Gaussian Hidden Markov Model (Gaussian HMM) | Mô hình chính, phát hiện trạng thái ẩn và mô hình hóa chuyển tiếp theo thời gian |
| Người 2 | Markov-Switching Autoregression (MS-AR) | Mô hình chế độ thị trường có phụ thuộc thời gian, độ sâu tương đương HMM |
| Người 3 | Gaussian Mixture Model (GMM) + Time-Series K-means với DTW | Hai mô hình nền được gộp để cân bằng khối lượng với hai mô hình chuỗi thời gian |

### Quy trình bắt buộc cho tất cả thành viên

1. Nhận dữ liệu đặc trưng đã tiền xử lý; giữ cùng tập huấn luyện/kiểm tra và các cửa sổ walk-forward.
2. Thử nhiều cấu hình, số trạng thái/cụm và nhiều lần khởi tạo khi phù hợp.
3. Huấn luyện mô hình, lưu tham số, nhãn/xác suất và log kết quả thí nghiệm.
4. Chọn cấu hình tốt nhất bằng tiêu chí phù hợp với thuật toán.
5. Đánh giá ngoài mẫu bằng walk-forward validation.
6. Phân tích lợi suất, biến động, khối lượng và khả năng diễn giải tài chính của trạng thái/cụm.
7. Trực quan hóa kết quả theo thời gian; viết nhận xét về ưu điểm và hạn chế của thuật toán.

### Người 1 — Gaussian Hidden Markov Model (Gaussian HMM)

**Mục tiêu:** phát hiện trạng thái ẩn của thị trường và mô hình hóa xác suất chuyển đổi giữa các trạng thái theo thời gian.

1. Huấn luyện Gaussian HMM bằng **Baum–Welch** với 2–5 trạng thái và nhiều lần khởi tạo.
2. Chọn số trạng thái bằng **AIC/BIC**, log-likelihood và khả năng diễn giải.
3. Dùng **Viterbi** để tìm chuỗi trạng thái có xác suất cao nhất.
4. Dùng **Forward–Backward** để tính xác suất hậu nghiệm của từng trạng thái.
5. Phân tích ma trận chuyển trạng thái, xác suất duy trì và thời gian lưu trú kỳ vọng.
6. Đánh giá walk-forward, thống kê lợi suất/biến động theo trạng thái và trực quan hóa kết quả.

Với xác suất tự chuyển `pᵢᵢ`, thời gian lưu trú kỳ vọng là:

```text
E[Dᵢ] = 1 / (1 − pᵢᵢ)
```

**Bàn giao:** mô hình HMM tốt nhất, bảng AIC/BIC, chuỗi Viterbi, xác suất hậu nghiệm, ma trận chuyển, kết quả walk-forward và biểu đồ.

### Người 2 — Markov-Switching Autoregression (MS-AR)

**Mục tiêu:** mô hình hóa lợi suất như một chuỗi tự hồi quy, trong đó các tham số thay đổi theo chế độ thị trường ẩn.

1. Xây dựng các mô hình MS-AR với 2–5 chế độ và các bậc trễ khác nhau.
2. Thử cấu hình có/không thay đổi trung bình, phương sai hoặc hệ số tự hồi quy giữa các chế độ.
3. Chọn cấu hình bằng **AIC/BIC**, log-likelihood, kiểm tra hội tụ và khả năng diễn giải.
4. Trích xuất xác suất lọc (*filtered probability*) và xác suất làm trơn (*smoothed probability*) của từng chế độ.
5. Phân tích ma trận chuyển tiếp, mức lợi suất, độ biến động và tính bền vững của mỗi chế độ.
6. Đánh giá walk-forward; trực quan hóa chế độ theo thời gian và so sánh với Gaussian HMM.

**Bàn giao:** cấu hình MS-AR tốt nhất, bảng AIC/BIC, xác suất chế độ, ma trận chuyển, kết quả walk-forward và biểu đồ.

### Người 3 — Gaussian Mixture Model (GMM) và Time-Series K-means với DTW

**Mục tiêu:** xây dựng hai mô hình nền phân cụm để kiểm tra mức độ cần thiết của mô hình xác suất và phụ thuộc thời gian trong Gaussian HMM/MS-AR.

1. Huấn luyện **GMM** với 2–5 thành phần Gaussian, nhiều lần khởi tạo và các kiểu hiệp phương sai khác nhau.
2. Chọn GMM bằng AIC/BIC, log-likelihood, độ ổn định và tính diễn giải của cụm; xuất nhãn và xác suất thuộc cụm.
3. Chia chuỗi dữ liệu thành các cửa sổ thời gian phù hợp để tạo đầu vào cho **Time-Series K-means**.
4. Huấn luyện Time-Series K-means với khoảng cách **Dynamic Time Warping (DTW)**, thử nhiều số cụm và nhiều lần khởi tạo.
5. Chọn số cụm bằng inertia, silhouette score, độ ổn định và khả năng diễn giải của mẫu hình thời gian.
6. Đánh giá riêng GMM và Time-Series K-means bằng walk-forward; phân tích lợi suất, biến động và độ ổn định của cụm.
7. Trực quan hóa cụm, tâm/mẫu chuỗi đại diện và so sánh hai baseline với Gaussian HMM và MS-AR.

**Bàn giao:** cấu hình GMM và Time-Series K-means tốt nhất, bảng AIC/BIC/inertia/silhouette, nhãn/xác suất, kết quả walk-forward và biểu đồ.

### Nguyên tắc tổng hợp kết quả

Cả nhóm dùng chung các chỉ số mô tả cho từng trạng thái/cụm: lợi suất trung bình, độ biến động, khối lượng, tỷ lệ xuất hiện và độ ổn định ngoài mẫu. Báo cáo cuối cùng so sánh Gaussian HMM, MS-AR, GMM và Time-Series K-means theo:

- chất lượng và độ ổn định của trạng thái/cụm;
- khả năng diễn giải các chế độ thị trường;
- khả năng biểu diễn phụ thuộc và chuyển đổi theo thời gian;
- kết quả walk-forward validation;
- độ phức tạp, ưu điểm và hạn chế của từng thuật toán.
## Đầu ra mong đợi

- Chuỗi trạng thái thị trường theo thời gian.
- Xác suất thuộc về từng trạng thái tại mỗi thời điểm.
- Ma trận xác suất chuyển trạng thái.
- Thời gian lưu trú kỳ vọng của từng trạng thái.
- Thống kê mô tả (lợi suất, biến động, khối lượng) cho từng chế độ thị trường.
- Biểu đồ giá được tô màu theo trạng thái và bảng so sánh các mô hình.

## Câu hỏi nghiên cứu

- Thị trường có thể được phân chia thành bao nhiêu trạng thái hợp lý?
- Mỗi trạng thái khác nhau như thế nào về lợi suất và mức độ rủi ro?
- Trạng thái nào có xu hướng duy trì lâu nhất?
- Khi thị trường đang ở một trạng thái, xác suất chuyển sang trạng thái khác là bao nhiêu?
- Các trạng thái được phát hiện có ý nghĩa về mặt tài chính hay không?
## Công nghệ dự kiến

- Python
- `pandas`, `numpy`, `scikit-learn`
- `hmmlearn`, `statsmodels`, `tslearn`
- `matplotlib`, `seaborn`
- Jupyter Notebook

## Cấu trúc dự án đề xuất

Cấu trúc được tách theo thuật toán để mỗi thành viên sở hữu một vùng mã nguồn độc lập. Nhờ vậy, các thành viên không cần cùng sửa một file huấn luyện, đánh giá hoặc trực quan hóa.

```text
.
├── data/
│   ├── raw/                              # Dữ liệu gốc từ Kaggle
│   └── processed/                        # Dữ liệu/đặc trưng đã tiền xử lý (dùng chung, chỉ đọc)
├── configs/
│   ├── hmm.yaml                          # Cấu hình thí nghiệm Gaussian HMM — Người 1
│   ├── msar.yaml                         # Cấu hình thí nghiệm MS-AR — Người 2
│   └── baselines.yaml                    # Cấu hình GMM, Time-Series K-means — Người 3
├── src/
│   ├── gaussian_hmm/                     # Người 1 sở hữu hoàn toàn
│   │   ├── train.py                      # Baum–Welch, chọn số trạng thái
│   │   ├── inference.py                  # Viterbi, Forward–Backward
│   │   ├── evaluate.py                   # Walk-forward và thống kê trạng thái
│   │   └── visualize.py                  # Biểu đồ trạng thái, chuyển tiếp
│   ├── msar/                             # Người 2 sở hữu hoàn toàn
│   │   ├── train.py                      # Huấn luyện Markov-Switching AR
│   │   ├── inference.py                  # Xác suất filtered/smoothed
│   │   ├── evaluate.py                   # Walk-forward và phân tích chế độ
│   │   └── visualize.py                  # Biểu đồ chế độ, xác suất
│   ├── baselines/                        # Người 3 sở hữu hoàn toàn
│   │   ├── gmm.py                        # Huấn luyện, chọn GMM, đánh giá
│   │   ├── ts_kmeans.py                  # Time-Series K-means với DTW
│   │   ├── evaluate.py                   # Walk-forward và độ ổn định cụm
│   │   └── visualize.py                  # Biểu đồ cụm và mẫu chuỗi
│   └── shared/                           # Tiện ích dùng chung, hạn chế chỉnh sửa
│       ├── data_io.py                    # Đọc dữ liệu đã xử lý
│       ├── splits.py                     # Quy tắc chia cửa sổ walk-forward
│       └── metrics.py                    # Các chỉ số/bảng thống kê dùng chung
├── notebooks/
│   ├── 01_gaussian_hmm.ipynb             # Người 1
│   ├── 02_msar.ipynb                     # Người 2
│   └── 03_baselines.ipynb                # Người 3
├── models/
│   ├── gaussian_hmm/
│   ├── msar/
│   └── baselines/
├── reports/
│   ├── figures/
│   │   ├── gaussian_hmm/
│   │   ├── msar/
│   │   └── baselines/
│   └── tables/
├── tests/
│   ├── gaussian_hmm/
│   ├── msar/
│   └── baselines/
├── requirements.txt
└── README.md
```

### Quy ước làm việc nhóm

- Mỗi người chỉ chỉnh sửa thư mục thuật toán mình phụ trách trong `src/`, `configs/`, `notebooks/`, `models/`, `reports/figures/` và `tests/` tương ứng.
- `data/processed/` là đầu vào dùng chung sau tiền xử lý; không ghi đè dữ liệu của nhau.
- Các tệp trong `src/shared/` là “hợp đồng dùng chung”: chỉ thay đổi khi cả nhóm thống nhất để tránh làm hỏng mã của thành viên khác.
- Mỗi thuật toán có file `evaluate.py` riêng, nhưng đều dùng cùng quy tắc walk-forward trong `src/shared/splits.py`.
- Mỗi kết quả, mô hình và biểu đồ phải lưu vào thư mục con của đúng thuật toán; không lưu trực tiếp ở thư mục gốc.
## Lộ trình

| Giai đoạn | Kết quả cần đạt |
| --- | --- |
| Khám phá dữ liệu | Xác định mã cổ phiếu, giai đoạn và chất lượng dữ liệu |
| Tiền xử lý | Bộ đặc trưng sẵn sàng huấn luyện |
| Huấn luyện | Gaussian HMM thử nghiệm từ 2 đến 5 trạng thái |
| Đánh giá | BIC, walk-forward validation, ma trận chuyển trạng thái |
| Diễn giải | Ý nghĩa trạng thái, thời gian lưu trú, biểu đồ giá |
| Báo cáo | Kết luận, hạn chế và hướng mở rộng |

## Tiêu chí đánh giá

- BIC/AIC theo số trạng thái và độ ổn định giữa các lần khởi tạo.
- Khả năng diễn giải lợi suất và biến động của mỗi trạng thái.
- Tính hợp lý của ma trận chuyển trạng thái và thời gian lưu trú.
- Kết quả ngoài mẫu theo walk-forward validation.
- Chất lượng trực quan hóa và liên hệ với các giai đoạn thị trường thực tế.

## Lưu ý

Kết quả chỉ phục vụ mục đích nghiên cứu và học thuật, không phải khuyến nghị đầu tư. Thị trường tài chính có rủi ro; trạng thái suy luận từ dữ liệu quá khứ không bảo đảm dự báo chính xác trong tương lai.

## Nhận xét độ khó

Đề tài ở mức **khá đến nâng cao (4/5)**, cân bằng giữa lý thuyết, lập trình và trực quan hóa. Dữ liệu và mã nguồn nền tương đối đầy đủ, phù hợp để xây dựng dự án có chiều sâu với rủi ro triển khai vừa phải.







