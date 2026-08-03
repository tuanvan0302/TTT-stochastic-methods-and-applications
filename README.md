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

## Phương pháp và phân công nhóm

> **Phạm vi riêng:** tiền xử lý dữ liệu và xây dựng đặc trưng đầu vào được thực hiện riêng. Sau đó, cả ba thành viên dùng **cùng một bộ dữ liệu đặc trưng, cùng khoảng thời gian và cùng cách chia dữ liệu theo thời gian** để kết quả có thể so sánh công bằng.

Công việc được chia theo **thuật toán**, không chia theo từng bước. Vì vậy, mỗi người chịu trách nhiệm toàn bộ quy trình thực nghiệm của thuật toán mình phụ trách: thiết lập thí nghiệm, huấn luyện, chọn siêu tham số, suy luận/phân cụm, đánh giá và trực quan hóa.

| Thành viên | Thuật toán phụ trách | Vai trò trong đề tài |
| --- | --- | --- |
| Người 1 | Gaussian Hidden Markov Model (Gaussian HMM) | Mô hình chính để phát hiện trạng thái ẩn và sự chuyển đổi theo thời gian |
| Người 2 | Gaussian Mixture Model (GMM) | Mô hình nền xác suất, không mô hình hóa phụ thuộc thời gian |
| Người 3 | K-means | Mô hình nền phân cụm đơn giản, dùng làm mốc so sánh |

### Quy trình thực nghiệm chung cho mỗi người

Mỗi thành viên phải hoàn thành đầy đủ các bước sau cho thuật toán được giao:

1. Nhận bộ dữ liệu đặc trưng đã tiền xử lý và xác định cấu hình thí nghiệm.
2. Thử nhiều giá trị siêu tham số, đặc biệt là số trạng thái/cụm từ 2 đến 5.
3. Huấn luyện thuật toán với nhiều lần khởi tạo khi phù hợp.
4. Chọn cấu hình tốt nhất bằng tiêu chí phù hợp với thuật toán.
5. Sinh nhãn trạng thái/cụm và các xác suất liên quan nếu mô hình hỗ trợ.
6. Đánh giá kết quả trên dữ liệu theo thời gian, bao gồm tính ổn định, khả năng diễn giải tài chính và kiểm tra walk-forward.
7. Trực quan hóa trạng thái/cụm trên biểu đồ giá, lợi suất và các đặc trưng.
8. Viết nhận xét về ưu điểm, hạn chế và ý nghĩa tài chính của kết quả.

### Người 1 — Gaussian Hidden Markov Model (Gaussian HMM)

**Mục tiêu:** phát hiện trạng thái ẩn của thị trường và mô hình hóa xác suất chuyển đổi giữa các trạng thái theo thời gian.

1. Huấn luyện Gaussian HMM bằng thuật toán **Baum–Welch** với 2–5 trạng thái.
2. Chọn số trạng thái bằng **AIC/BIC**, log-likelihood và khả năng diễn giải.
3. Dùng **Viterbi** để tìm chuỗi trạng thái có xác suất cao nhất.
4. Dùng **Forward–Backward** để tính xác suất hậu nghiệm của từng trạng thái.
5. Phân tích ma trận chuyển trạng thái, xác suất duy trì và thời gian lưu trú kỳ vọng.
6. Đánh giá bằng walk-forward validation; phân tích lợi suất, biến động và mức độ ổn định của từng trạng thái.
7. Trực quan hóa chuỗi trạng thái, xác suất hậu nghiệm, ma trận chuyển và đặc trưng theo trạng thái.

Với xác suất tự chuyển `pᵢᵢ`, thời gian lưu trú kỳ vọng là:

```text
E[Dᵢ] = 1 / (1 − pᵢᵢ)
```

**Bàn giao:** mô hình HMM tốt nhất, bảng AIC/BIC, chuỗi Viterbi, xác suất hậu nghiệm, ma trận chuyển, kết quả đánh giá và biểu đồ.

### Người 2 — Gaussian Mixture Model (GMM)

**Mục tiêu:** phân cụm các chế độ thị trường dựa trên phân phối Gaussian hỗn hợp, làm mô hình nền xác suất để so sánh với HMM.

1. Huấn luyện GMM với 2–5 thành phần Gaussian bằng thuật toán **Expectation–Maximization (EM)**.
2. Thử các kiểu ma trận hiệp phương sai (`full`, `tied`, `diag`, `spherical`) và nhiều lần khởi tạo.
3. Chọn cấu hình bằng **AIC/BIC**, log-likelihood và tính ổn định của các cụm.
4. Sinh nhãn cụm và xác suất thuộc cụm của từng quan sát.
5. Phân tích thống kê lợi suất, biến động và các đặc trưng theo từng cụm; diễn giải cụm như các chế độ thị trường.
6. Đánh giá bằng walk-forward validation và so sánh mức độ ổn định với HMM, lưu ý rằng GMM không mô hình hóa chuyển tiếp theo thời gian.
7. Trực quan hóa cụm theo thời gian, phân phối đặc trưng và xác suất thuộc cụm.

**Bàn giao:** cấu hình GMM tốt nhất, bảng AIC/BIC, nhãn cụm, xác suất thuộc cụm, kết quả đánh giá và biểu đồ.

### Người 3 — K-means

**Mục tiêu:** xây dựng mốc phân cụm đơn giản để kiểm tra mức độ cần thiết của mô hình xác suất và cấu trúc thời gian trong HMM.

1. Huấn luyện K-means với số cụm từ 2 đến 5 và nhiều random seed.
2. Chọn số cụm bằng **inertia**, **silhouette score** và tính diễn giải của cụm.
3. Sinh nhãn cụm cho toàn bộ chuỗi dữ liệu.
4. Phân tích tâm cụm và thống kê lợi suất, biến động, khối lượng theo từng cụm.
5. Đánh giá bằng walk-forward validation, kiểm tra độ ổn định của cụm qua các cửa sổ thời gian.
6. So sánh kết quả với HMM và GMM về độ rõ ràng của chế độ thị trường, tính ổn định và khả năng diễn giải.
7. Trực quan hóa cụm theo thời gian, tâm cụm và phân phối các đặc trưng.

**Bàn giao:** cấu hình K-means tốt nhất, bảng inertia/silhouette score, nhãn cụm, kết quả đánh giá và biểu đồ.

### Nguyên tắc tổng hợp kết quả

Cả nhóm sử dụng cùng bộ chỉ số mô tả cho từng trạng thái/cụm: lợi suất trung bình, độ biến động, khối lượng và tỷ lệ xuất hiện. Phần kết luận sẽ so sánh Gaussian HMM, GMM và K-means theo các tiêu chí:

- chất lượng phân tách và tính ổn định của trạng thái/cụm;
- khả năng diễn giải các chế độ thị trường;
- khả năng biểu diễn sự liên tục theo thời gian;
- kết quả trong walk-forward validation;
- ưu điểm và hạn chế của từng thuật toán.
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





