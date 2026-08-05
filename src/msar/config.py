from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

# =====================================================================
# 1. CLASS CONFIGURATION
# =====================================================================
@dataclass
class MSARConfig:
    """Class cấu hình trung tâm (Central Configuration) cho mô hình Markov-Switching Autoregression (MS-AR).

    Class này chịu trách nhiệm lưu trữ và quản lý toàn bộ các tham số đầu vào, siêu tham số mô hình,
    cấu hình chuyển trạng thái và các thiết lập cho thuật toán tối ưu hóa Maximum Likelihood Estimation (MLE).

    Attributes:
        target_col (str): Tên cột chứa chuỗi thời gian nội sinh (endogenous variable) cần mô hình hóa.
            Thường là chuỗi Lợi suất log ('log_return') hoặc Lợi suất đã chuẩn hóa ('log_return_z').
            Mặc định: "log_return".

        exog_cols (Optional[List[str]]): Danh sách các cột chứa biến ngoại sinh (exogenous variables) 
            bổ sung vào phương trình hồi quy (vd: ['RSI_z', 'Sentiment_z']). Nếu là None, mô hình 
            chỉ sử dụng biến nội sinh và các độ trễ AR.
            Mặc định: None.

        date_col (str): Tên cột chứa thông tin thời gian/ngày giao dịch (Timestamp).
            Mặc định: "Date".

        split_col (str): Tên cột phân chia tập dữ liệu thành các phân đoạn 'train', 'validation', 'test'.
            Mặc định: "split".

        fold_col (str): Tên cột đánh số thứ tự fold cho kỹ thuật Walk-Forward Validation ngoài mẫu.
            Mặc định: "walk_forward_fold".

        k_regimes (int): Số lượng trạng thái ẩn (hidden market regimes) cần phát hiện.
            - k = 2: Thường đại diện cho [Tăng trưởng (Bull), Suy giảm (Bear)].
            - k = 3: Thường đại diện cho [Tăng trưởng (Bull), Đi ngang (Sideways), Khủng hoảng (Panic)].
            - k = 4, 5: Các trạng thái biến động chuyên sâu hơn.
            Mặc định: 3.

        order (int): Bậc trễ tự hồi quy AR(p). Xác định số lượng ngày quá khứ (y_{t-1}, ..., y_{t-p}) 
            được dùng để giải thích cho giá trị hiện tại y_t.
            - p = 1: Giá hôm nay phụ thuộc trực tiếp vào giá ngày hôm qua.
            - p = 2: Phụ thuộc vào 2 ngày trước đó.
            Mặc định: 1.

        trend (str): Quy định hằng số/xu hướng trong phương trình tự hồi quy.
            - 'c': Bao gồm hằng số/trung bình (Intercept / Constant term).
            - 'nc': Không bao gồm hằng số (No constant).
            - 't': Xu hướng tuyến tính theo thời gian (Linear trend).
            - 'ct': Bao gồm cả hằng số và xu hướng tuyến tính.
            Mặc định: "c".

        switching_trend (bool): Cho biết hằng số/trung bình (Intercept \mu) có thay đổi theo trạng thái ẩn hay không.
            - True: Mỗi trạng thái k có một mức lợi suất trung bình riêng (\mu_{S_t}).
            - False: Tất cả trạng thái dùng chung một mức lợi suất trung bình cố định.
            Mặc định: True.

        switching_ar (bool): Cho biết các hệ số trễ tự hồi quy (\phi_1, ..., \phi_p) có thay đổi theo trạng thái hay không.
            - True: Quán tính/động lực giá thay đổi theo từng trạng thái (vd: Bull có quán tính tăng mạnh hơn Bear).
            - False: Tất cả trạng thái dùng chung một bộ hệ số AR.
            Mặc định: True.

        switching_variance (bool): Cho biết phương sai sai số (\sigma^2 - đại diện cho Độ biến động/Rủi ro) 
            có thay đổi theo trạng thái hay không.
            - True: Mỗi trạng thái k có mức độ rủi ro riêng (\sigma^2_{S_t}). Cực kỳ quan trọng trong tài chính.
            - False: Tất cả trạng thái dùng chung một mức phương sai.
            Mặc định: True.

        method (str): Thuật toán tối ưu hóa số học dùng để giải bài toán Cực đại hóa Khả năng (Maximum Likelihood Estimation).
            - 'bfgs': Broyden-Fletcher-Goldfarb-Shanno (Nhanh và chính xác cho bài toán mượt).
            - 'powell': Thuật toán tìm kiếm hướng Powell (Rất mạnh khi gradient bị mất ổn định).
            - 'cg': Conjugate Gradient.
            - 'kim': Thuật toán lọc Kim chuyên dụng cho Markov Switching.
            Mặc định: "bfgs".

        maxiter (int): Số lượng vòng lặp tối đa cho thuật toán tối ưu hóa hội tụ.
            Mặc định: 500.

        sort_by_variance (bool): Có tự động sắp xếp lại nhãn trạng thái (0, 1, 2) theo thứ tự Độ biến động (\sigma^2) 
            tăng dần hay không.
            - True: Đảm bảo Regime 0 luôn là trạng thái "Biến động thấp nhất" và Regime k-1 là "Biến động cao nhất", 
              giúp kết quả nhất quán giữa các lần chạy và giữa các tập train/val/test.
            - False: Giữ nguyên thứ tự ngẫu nhiên do thuật toán tự gán.
            Mặc định: True.
    """
    target_col: str = "log_return"
    exog_cols: Optional[List[str]] = None
    date_col: str = "Date"
    split_col: str = "split"
    fold_col: str = "walk_forward_fold"

    k_regimes: int = 3
    order: int = 1                        # Bậc trễ AR(p)
    trend: str = "c"
    
    switching_trend: bool = True
    switching_ar: bool = True
    switching_variance: bool = True
    
    method: str = "bfgs"
    maxiter: int = 500
    sort_by_variance: bool = True
