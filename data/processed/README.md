# Dữ liệu đã tiền xử lý

File chính: `market_features.csv`

Nguồn dữ liệu: `data/raw/stock_market_data_large.csv`

Mục đích: cung cấp một bộ đặc trưng dùng chung cho 3 hướng thực nghiệm: Gaussian HMM, MS-AR, GMM và Time-Series K-means.

## Nội dung

- Dữ liệu được sắp xếp theo `Date` tăng dần.
- Các dòng có giá hoặc khối lượng không dương bị loại vì không tính được log return hợp lệ.
- Các dòng không đủ dữ liệu quá khứ cho lag và rolling window 20 phiên bị loại.
- Các cột gốc quan trọng được giữ lại: `Open`, `High`, `Low`, `Close`, `Volume`, `Target`.
- Cột `ohlc_consistent` cho biết dòng dữ liệu có thỏa quan hệ OHLC chuẩn hay không; dữ liệu không bị loại chỉ vì cờ này bằng 0.
- Các đặc trưng tài chính được thêm vào: `log_return`, `simple_return`, `intraday_return`, `intraday_range`, `volume_log_change`, `volatility_5`, `volatility_20`, `return_mean_5`, `volume_zscore_20`, `RSI`, `MACD`, `Sentiment`.
- Mỗi đặc trưng có thêm bản chuẩn hóa hậu tố `_z`, ví dụ `log_return_z`.
- Chuẩn hóa dùng mean/std tính từ tập `train` để tránh rò rỉ dữ liệu.
- Cột `split` chia dữ liệu theo thời gian thành `train`, `validation`, `test`.
- Cột `walk_forward_fold` đánh số fold ngoài mẫu cho validation/test.

## Cách tạo lại dữ liệu

Chạy từ thư mục gốc dự án:

```bash
python src/shared/preprocess_data.py
```

Script sẽ ghi:

- `data/processed/market_features.csv`
- `data/processed/market_features_metadata.json`

Các thành viên nên dùng cùng file `market_features.csv`, cùng các cột feature chuẩn hóa `_z`, cùng `split` và `walk_forward_fold` để kết quả giữa các mô hình có thể so sánh công bằng.