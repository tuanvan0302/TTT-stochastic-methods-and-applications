from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from config import MSARConfig


# =====================================================================
# 2. CLASS PIPELINE MS-AR (ĐÃ SỬA LỖI LỆCH ĐỘ DÀI LAG)
# =====================================================================
class MSARPipeline:

    def __init__(self, config: MSARConfig):
        self.config = config
        self.model: Optional[MarkovAutoregression] = None
        self.results: Optional[Any] = None
        self.is_fitted: bool = False
        self._regime_order_map: Dict[int, int] = {}

    def fit(self, df_train: pd.DataFrame) -> "MSARPipeline":
        endog = df_train[self.config.target_col]
        exog = df_train[self.config.exog_cols] if self.config.exog_cols else None

        self.model = MarkovAutoregression(
            endog=endog,
            k_regimes=self.config.k_regimes,
            order=self.config.order,
            trend=self.config.trend,
            exog=exog,
            switching_ar=self.config.switching_ar,
            switching_trend=self.config.switching_trend,
            switching_variance=self.config.switching_variance
        )

        try:
            self.results = self.model.fit(
                method=self.config.method,
                maxiter=self.config.maxiter,
                disp=False
            )
        except Exception as e:
            print(f"[Cảnh báo] Thuật toán {self.config.method} thất bại: {e}. Thử lại với 'powell'...")
            self.results = self.model.fit(method="powell", maxiter=self.config.maxiter, disp=False)

        self.is_fitted = True
        
        # Sắp xếp nhãn theo Phương sai (sigma2)
        if self.config.sort_by_variance:
            variances = [self.results.params[f'sigma2[{i}]'] for i in range(self.config.k_regimes)]
            sorted_indices = np.argsort(variances)
            self._regime_order_map = {old: new for new, old in enumerate(sorted_indices)}
        else:
            self._regime_order_map = {i: i for i in range(self.config.k_regimes)}

        return self

    def get_transition_matrix(self) -> pd.DataFrame:
        self._check_is_fitted()
        raw_p = self.model.regime_transition_matrix(self.results.params)
        if raw_p.ndim == 3:
            raw_p = raw_p[:, :, 0]
        
        k = self.config.k_regimes
        p_matrix = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                new_i = self._regime_order_map.get(i, i)
                new_j = self._regime_order_map.get(j, j)
                p_matrix[new_i, new_j] = raw_p[i, j]

        labels = [f"Regime_{i}" for i in range(k)]
        return pd.DataFrame(p_matrix, index=labels, columns=labels)

    def get_expected_durations(self) -> pd.Series:
        p_df = self.get_transition_matrix()
        durations = {}
        for idx in p_df.index:
            p_ii = p_df.loc[idx, idx]
            durations[idx] = 1.0 / (1.0 - p_ii) if p_ii < 1.0 else np.nan
        return pd.Series(durations, name="Expected_Duration_Days")

    def transform(self, df_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Suy luận xác suất có bù trừ độ lệch order/lag."""
        self._check_is_fitted()
        endog = df_data[self.config.target_col]
        exog = df_data[self.config.exog_cols] if self.config.exog_cols else None

        eval_model = MarkovAutoregression(
            endog=endog,
            k_regimes=self.config.k_regimes,
            order=self.config.order,
            trend=self.config.trend,
            exog=exog,
            switching_ar=self.config.switching_ar,
            switching_trend=self.config.switching_trend,
            switching_variance=self.config.switching_variance
        )
        
        smooth_res = eval_model.smooth(self.results.params)
        filt_probs = smooth_res.filtered_marginal_probabilities
        smooth_probs = smooth_res.smoothed_marginal_probabilities
        
        # FIX LỖI: Cắt index gốc bỏ qua p hàng đầu tiên do trễ AR(p)
        p = self.config.order
        valid_index = df_data.iloc[p:].index
        
        k = self.config.k_regimes
        cols_filtered = {}
        cols_smoothed = {}
        for orig_k in range(k):
            new_k = self._regime_order_map.get(orig_k, orig_k)
            cols_filtered[f"filtered_prob_regime_{new_k}"] = filt_probs.iloc[:, orig_k].values
            cols_smoothed[f"smoothed_prob_regime_{new_k}"] = smooth_probs.iloc[:, orig_k].values

        df_filt = pd.DataFrame(cols_filtered, index=valid_index)
        df_smooth = pd.DataFrame(cols_smoothed, index=valid_index)
        
        return df_filt, df_smooth

    def predict_regimes(self, df_data: pd.DataFrame) -> pd.Series:
        """Phân loại trạng thái cứng (Hard Regime) cho các quan sát từ t = order đến hết."""
        _, df_smooth = self.transform(df_data)
        hard_regimes = df_smooth.idxmax(axis=1).apply(lambda x: int(x.split("_")[-1]))
        return pd.Series(hard_regimes, index=df_smooth.index, name="predicted_regime")

    def evaluate_out_of_sample(self, df_data: pd.DataFrame, split_name: str = "Validation") -> Dict[str, Any]:
        """Đánh giá chất lượng mô hình trên Out-of-Sample."""
        self._check_is_fitted()
        endog = df_data[self.config.target_col]
        exog = df_data[self.config.exog_cols] if self.config.exog_cols else None

        eval_model = MarkovAutoregression(
            endog=endog,
            k_regimes=self.config.k_regimes,
            order=self.config.order,
            trend=self.config.trend,
            exog=exog,
            switching_ar=self.config.switching_ar,
            switching_trend=self.config.switching_trend,
            switching_variance=self.config.switching_variance
        )
        
        llf_obs = eval_model.loglikeobs(self.results.params)
        total_llf = float(np.sum(llf_obs))
        nobs = len(llf_obs) # Số dòng thực tế sau khi đã trừ đi p dòng trễ
        num_params = len(self.results.params)
        
        aic_out = 2 * num_params - 2 * total_llf
        bic_out = num_params * np.log(nobs) - 2 * total_llf
        
        regimes = self.predict_regimes(df_data)
        
        # Cắt df_data để khớp với độ dài của regimes
        p = self.config.order
        df_temp = df_data.iloc[p:].copy()
        df_temp["Regime"] = regimes

        regime_counts = df_temp["Regime"].value_counts(normalize=True).to_dict()

        return {
            "Split": split_name,
            "N_Rows": nobs,
            "Log_Likelihood": total_llf,
            "AIC": aic_out,
            "BIC": bic_out,
            "Regime_Distribution": {f"Regime_{k}": round(v, 4) for k, v in sorted(regime_counts.items())}
        }

    def get_regime_statistics(self, df_data: pd.DataFrame, split_name: str = "Train") -> pd.DataFrame:
        """Thống kê chỉ số tài chính khớp đúng chỉ số sau khi cắt trễ."""
        p = self.config.order
        regimes = self.predict_regimes(df_data)
        
        df_temp = df_data.iloc[p:].copy()
        df_temp["Regime"] = regimes

        stats = df_temp.groupby("Regime").agg(
            Count=("log_return", "count"),
            Mean_Log_Return=("log_return", "mean"),
            Std_Log_Return=("log_return", "std"),
            Mean_Volatility_20=("volatility_20", "mean"),
            Mean_RSI=("RSI", "mean"),
            Mean_Sentiment=("Sentiment", "mean")
        )
        stats["Pct_Days"] = (stats["Count"] / len(df_temp)) * 100
        stats.index = [f"{split_name}_Regime_{i}" for i in stats.index]
        return stats

    def _check_is_fitted(self):
        if not self.is_fitted or self.results is None:
            raise ValueError("Mô hình chưa được huấn luyện! Hãy gọi hàm `.fit(df_train)` trước.")



# =====================================================================
# 3. KỊCH BẢN CHẠY THỰC NGHIỆM ĐẦY ĐỦ
# =====================================================================
if __name__ == "__main__":
    import os
    

    # data_path = "~/TTT-stochastic-methods-and-applications/data/processed/market_features.csv"
    data_path = os.path.expanduser(
        "~/TTT-stochastic-methods-and-applications/data/processed/market_features.csv"
    )
    if not os.path.exists(data_path):
        print(f"File {data_path} chưa tồn tại.")
        exit()

    df = pd.read_csv(data_path)
    
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "validation"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print("=========================================================")
    print(f"Kích thước tập Train     : {len(df_train)} dòng")
    print(f"Kích thước tập Validation: {len(df_val)} dòng")
    print(f"Kích thước tập Test      : {len(df_test)} dòng")
    print("=========================================================\n")

    # 1. Khởi tạo Cấu hình Mô hình MS-AR
    config = MSARConfig(
        target_col="log_return",
        k_regimes=3,
        order=1,
        switching_trend=True,
        switching_ar=True,
        switching_variance=True,
        method="bfgs",
        maxiter=300
    )

    # 2. Huấn luyện
    pipeline = MSARPipeline(config)
    print("Đang huấn luyện mô hình MS-AR trên tập Train...")
    pipeline.fit(df_train)
    print("-> Huấn luyện hoàn tất!\n")

    # 3. In Ma trận Chuyển Trạng thái & Thời gian lưu trú
    print("--- Ma trận Xác suất Chuyển trạng thái (Transition Matrix) ---")
    p_df = pipeline.get_transition_matrix()
    print(p_df.to_string())
    
    print("\n--- Thời gian Lưu trú Kỳ vọng (Expected Duration in Days) ---")
    print(pipeline.get_expected_durations().to_string())

    # 4. ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH TRÊN CẢ 3 TẬP
    print("\n=========================================================")
    print("     SO SÁNH ĐÁNH GIÁ MÔ HÌNH (IN-SAMPLE VS OUT-OF-SAMPLE)")
    print("=========================================================")
    
    eval_train = pipeline.evaluate_out_of_sample(df_train, split_name="Train")
    eval_val = pipeline.evaluate_out_of_sample(df_val, split_name="Validation")
    eval_test = pipeline.evaluate_out_of_sample(df_test, split_name="Test")

    df_eval_summary = pd.DataFrame([eval_train, eval_val, eval_test])
    print(df_eval_summary[["Split", "N_Rows", "Log_Likelihood", "AIC", "BIC", "Regime_Distribution"]].to_string(index=False))

    # 5. THỐNG KÊ ĐẶC TÍNH TÀI CHÍNH THEO TRẠNG THÁI (TRAIN / VAL / TEST)
    print("\n=========================================================")
    print("   THỐNG KÊ ĐẶC TÍNH TÀI CHÍNH THEO TRẠNG THÁI (OUT-OF-SAMPLE)")
    print("=========================================================")
    
    stats_train = pipeline.get_regime_statistics(df_train, split_name="Train")
    stats_val = pipeline.get_regime_statistics(df_val, split_name="Validation")
    stats_test = pipeline.get_regime_statistics(df_test, split_name="Test")

    df_all_stats = pd.concat([stats_train, stats_val, stats_test])
    print(df_all_stats.to_string())