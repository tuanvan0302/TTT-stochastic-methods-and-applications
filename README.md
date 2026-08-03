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
- So sánh Gaussian HMM với các phương pháp nền đơn giản hơn, như K-means hoặc Gaussian Mixture Model (GMM).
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

## Phương pháp thực hiện

1. Làm sạch dữ liệu: chuẩn hóa thời gian, sắp xếp theo ngày, xử lý giá trị thiếu và ngoại lệ.
2. Tạo đặc trưng và chuẩn hóa dựa trên tập huấn luyện.
3. Huấn luyện Gaussian HMM bằng thuật toán **Baum–Welch**.
4. Dùng **Forward–Backward** để tính xác suất hậu nghiệm của trạng thái.
5. Dùng **Viterbi** để tìm chuỗi trạng thái có khả năng cao nhất.
6. So sánh các mô hình 2–5 trạng thái bằng **BIC**.
7. Kiểm tra ngoài mẫu bằng **walk-forward validation**.
8. Phân tích ma trận chuyển trạng thái và thời gian lưu trú kỳ vọng.
9. So sánh với K-means hoặc GMM để làm rõ lợi ích của việc mô hình hóa phụ thuộc theo thời gian.

Với xác suất tự chuyển \(p_{ii}\), thời gian lưu trú kỳ vọng của trạng thái \(i\) là:

```text
E[Dᵢ] = 1 / (1 − pᵢᵢ)
```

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


