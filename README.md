# Phát hiện trạng thái thị trường bằng Gaussian HMM

Dự án sử dụng **Mô hình Markov ẩn Gaussian** (*Gaussian Hidden Markov Model – Gaussian HMM*) để phát hiện và đánh giá các trạng thái ẩn của thị trường tài chính từ dữ liệu giá cổ phiếu. Mục tiêu là nhận diện các chế độ thị trường như tăng trưởng, suy giảm, đi ngang hoặc biến động mạnh.

## Thông tin đề tài

| Hạng mục | Nội dung |
| --- | --- |
| Tên đề tài | Phát hiện và đánh giá các trạng thái ẩn của thị trường tài chính bằng mô hình Markov ẩn Gaussian |
| Bộ dữ liệu | Stock Market Dataset for Predictive Analysis – Kaggle |
| Code tham khảo | [hidden-regime/hidden-regime](https://github.com/hidden-regime/hidden-regime), [hmmlearn/hmmlearn](https://github.com/hmmlearn/hmmlearn) |
| Độ khó | Khá đến nâng cao – 4/5 |

## Mục tiêu

- Xây dựng đặc trưng thị trường: log return, biến động cuộn, biên độ giá và thay đổi khối lượng.
- Huấn luyện Gaussian HMM để suy luận trạng thái ẩn theo thời gian.
- Diễn giải các trạng thái bằng lợi suất, biến động và xác suất chuyển trạng thái.
- Chọn số trạng thái phù hợp bằng BIC.
- Đánh giá độ ổn định bằng walk-forward validation.
- Trực quan hóa trạng thái trên biểu đồ giá.

## Mô hình

Quan sát tại thời điểm \(t\), ký hiệu \(X_t\), được sinh ra từ trạng thái ẩn \(Z_t\). Chuỗi trạng thái tuân theo chuỗi Markov, còn phân phối quan sát của mỗi trạng thái là Gaussian đa biến:

\[
P(Z_t \mid Z_{t-1}), \qquad X_t \mid Z_t = k \sim \mathcal{N}(\mu_k, \Sigma_k)
\]

| Trạng thái | Diễn giải dự kiến |
| --- | --- |
| 0 | Thị trường tăng: lợi suất dương, biến động thấp đến vừa |
| 1 | Thị trường giảm: lợi suất âm, biến động cao |
| 2 | Thị trường đi ngang hoặc biến động bất thường |

Số trạng thái và ý nghĩa thực tế sẽ được xác định từ dữ liệu, không ấn định cố định từ đầu.

## Phương pháp thực hiện

1. Làm sạch dữ liệu: chuẩn hóa thời gian, sắp xếp theo ngày, xử lý giá trị thiếu và ngoại lệ.
2. Tạo đặc trưng và chuẩn hóa dựa trên tập huấn luyện.
3. Huấn luyện Gaussian HMM bằng thuật toán **Baum–Welch**.
4. Dùng **Forward–Backward** để tính xác suất hậu nghiệm của trạng thái.
5. Dùng **Viterbi** để tìm chuỗi trạng thái có khả năng cao nhất.
6. So sánh các mô hình 2–5 trạng thái bằng **BIC**.
7. Kiểm tra ngoài mẫu bằng **walk-forward validation**.
8. Phân tích ma trận chuyển trạng thái và thời gian lưu trú kỳ vọng.

Với xác suất tự chuyển \(p_{ii}\), thời gian lưu trú kỳ vọng của trạng thái \(i\) là:

\[
E[D_i] = \frac{1}{1 - p_{ii}}
\]

## Công nghệ dự kiến

- Python
- `pandas`, `numpy`, `scikit-learn`
- `hmmlearn`
- `matplotlib`, `seaborn`
- Jupyter Notebook

## Cấu trúc dự án đề xuất

```text
.
├── data/
│   ├── raw/                 # Dữ liệu gốc từ Kaggle
│   └── processed/           # Dữ liệu đã làm sạch và tạo đặc trưng
├── notebooks/               # Khám phá dữ liệu, thử nghiệm mô hình
├── src/
│   ├── data_processing.py   # Đọc, làm sạch, tạo đặc trưng
│   ├── train_hmm.py         # Huấn luyện và chọn mô hình
│   ├── evaluate.py          # Walk-forward validation
│   └── visualize.py         # Trực quan hóa kết quả
├── models/                  # Mô hình đã huấn luyện
├── reports/                 # Biểu đồ, bảng kết quả, báo cáo
├── requirements.txt
└── README.md
```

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
