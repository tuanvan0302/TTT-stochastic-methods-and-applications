import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple

from config import MSARConfig
from msar import MSARPipeline

# Cấu hình giao diện biểu đồ
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# =====================================================================
# 0. HỆ THỐNG GHI LOG VÀ DUAL LOGGER
# =====================================================================
class DualLogger:
    """Tự động xuất văn bản ra màn hình Console đồng thời lưu vào File Log."""
    def __init__(self, filepath: str):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


def setup_directories(output_dir: str = "reports") -> Tuple[str, str]:
    """
    Tạo các thư mục lưu ảnh và lưu log nằm trực tiếp trong thư mục 
    chứa file Python đang chạy (thay vì thư mục gốc của Terminal).
    """
    try:
        # Lấy đường dẫn tuyệt đối đến thư mục chứa file .py đang thực thi
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        # Dự phòng nếu chạy trên Jupyter Notebook / Interactive Shell (khi __file__ không tồn tại)
        script_dir = os.path.abspath("")

    # Ghép đường dẫn để thư mục output_dir nằm trong thư mục của script
    base_dir = os.path.join(script_dir, output_dir)
    
    fig_dir = os.path.join(base_dir, "figures", "msar")
    log_dir = os.path.join(base_dir, "logs")
    
    # Tạo thư mục nếu chưa có
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    return fig_dir, log_dir


# =====================================================================
# 1. HÀM THỰC THI ĐƠN LẺ VÀ TRẢ VỀ KẾT QUẢ
# =====================================================================
def run_single_experiment(
    model_name: str, 
    config: MSARConfig, 
    df_train: pd.DataFrame, 
    df_val: pd.DataFrame, 
    df_test: pd.DataFrame
) -> Dict[str, Any]:
    """Huấn luyện 1 cấu hình mô hình MS-AR và đóng gói toàn bộ kết quả trả về."""
    print(f"=========================================================")
    print(f"   ĐANG CHẠY CẤU HÌNH: {model_name}")
    print(f"=========================================================")

    # 1. Huấn luyện
    pipeline = MSARPipeline(config)
    pipeline.fit(df_train)

    # 2. Đánh giá chất lượng mô hình (In-Sample & Out-of-Sample)
    eval_train = pipeline.evaluate_out_of_sample(df_train, split_name="Train")
    eval_val = pipeline.evaluate_out_of_sample(df_val, split_name="Validation")
    eval_test = pipeline.evaluate_out_of_sample(df_test, split_name="Test")

    for ev in [eval_train, eval_val, eval_test]:
        ev["Model"] = model_name

    eval_df = pd.DataFrame([eval_train, eval_val, eval_test])

    # 3. Thống kê đặc tính tài chính theo Regime
    stats_train = pipeline.get_regime_statistics(df_train, split_name="Train")
    stats_val = pipeline.get_regime_statistics(df_val, split_name="Validation")
    stats_test = pipeline.get_regime_statistics(df_test, split_name="Test")

    stats_df = pd.concat([stats_train, stats_val, stats_test])
    stats_df["Model"] = model_name

    # 4. Trích xuất Ma trận chuyển trạng thái
    transition_df = pipeline.get_transition_matrix()

    print(f"-> Hoàn tất {model_name}! AIC (Test): {eval_test['AIC']:.2f} | LogLik (Test): {eval_test['Log_Likelihood']:.2f}\n")

    return {
        "model_name": model_name,
        "config": config,
        "pipeline": pipeline,
        "eval_df": eval_df,
        "stats_df": stats_df,
        "transition_matrix": transition_df
    }


# =====================================================================
# 2. HÀM CHẠY NHIỀU CONFIG VÀ TỔNG HỢP BÁO CÁO
# =====================================================================
def run_all_experiments(
    configs_dict: Dict[str, MSARConfig], 
    data_path: str = "market_features.csv"
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc dữ liệu, chạy lần lượt các Config và trả về các Bảng Tổng hợp để so sánh."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File {data_path} không tồn tại.")

    df = pd.read_csv(data_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "validation"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print("=========================================================")
    print(f"  BẮT ĐẦU CHUỖI THỬ NGHIỆM MS-AR ({len(configs_dict)} Mô hình)")
    print(f"  Kích thước Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")
    print("=========================================================\n")

    results_dict = {}
    all_eval_list = []
    all_stats_list = []

    for name, cfg in configs_dict.items():
        res = run_single_experiment(name, cfg, df_train, df_val, df_test)
        results_dict[name] = res
        all_eval_list.append(res["eval_df"])
        all_stats_list.append(res["stats_df"])

    summary_eval_df = pd.concat(all_eval_list, ignore_index=True)
    summary_stats_df = pd.concat(all_stats_list)

    return results_dict, summary_eval_df, summary_stats_df, df_train, df_val, df_test


# =====================================================================
# 3. BỔ SUNG: PHÂN TÍCH & GIẢI THÍCH CHI TIẾT CÁC REGIME
# =====================================================================
def print_regime_interpretations(summary_stats_df: pd.DataFrame):
    """Phân tích chuyên sâu đặc tính tài chính và đưa ra diễn giải bằng văn bản cho từng Regime."""
    print("\n=========================================================")
    print("   PHÂN TÍCH & BÓC TÁCH Ý NGHĨA CÁC TRẠNG THÁI (REGIME DIAGNOSTICS)")
    print("=========================================================")
    
    models = summary_stats_df["Model"].unique()
    
    for model_name in models:
        print(f"\n MÔ HÌNH: [{model_name}]")
        print("-" * 65)
        
        df_m = summary_stats_df[summary_stats_df["Model"] == model_name].copy()
        
        # Lấy danh sách các số hiệu Regime hiện có (0, 1, 2)
        regime_indices = sorted(list(set([int(idx.split("_")[-1]) for idx in df_m.index])))
        
        for r_idx in regime_indices:
            # Lọc thông tin của r_idx trên cả Train, Val, Test
            df_r = df_m[df_m.index.str.endswith(f"Regime_{r_idx}")]
            
            avg_std = df_r["Std_Log_Return"].mean()
            avg_ret = df_r["Mean_Log_Return"].mean()
            avg_rsi = df_r["Mean_RSI"].mean()
            avg_sent = df_r["Mean_Sentiment"].mean()
            
            # Đặt tên gọi tài chính dựa vào đặc tính độ biến động
            if avg_std < 0.02:
                regime_tag = "BÌNH ỔN / ĐI NGANG (Low Volatility / Calm)"
                risk_desc = "Rủi ro rất thấp. Thị trường tích lũy biến động nhỏ."
            elif avg_std < 0.08:
                regime_tag = "BIẾN ĐỘNG VỪA (Moderate Volatility / Normal)"
                risk_desc = "Rủi ro trung bình. Thị trường xuất hiện sóng tăng/giảm ngắn hạn."
            else:
                regime_tag = "HOẢNG LOẠN / KHỦNG HOẢNG (High Volatility / Crisis)"
                risk_desc = "Rủi ro CỰC CAO. Giá cổ phiếu dao động giật cục với biên độ lớn."

            print(f"\n REGIME {r_idx}: {regime_tag}")
            print(f"   • Đánh giá chung  : {risk_desc}")
            print(f"   • Độ biến động (Std) trung bình : {avg_std:.4f} (~{avg_std*100:.2f}%/ngày)")
            print(f"   • Lợi suất trung bình           : {avg_ret:.6f}")
            print(f"   • Chỉ số RSI trung bình        : {avg_rsi:.2f}")
            print(f"   • Điểm Sentiment trung bình    : {avg_sent:.4f}")
            print(f"   • Chi tiết phân bổ theo tập dữ liệu:")
            
            for split_idx in df_r.index:
                row = df_r.loc[split_idx]
                split_label = split_idx.split("_")[0]
                print(f"     - Tập [{split_label:10s}]: {row['Count']:5d} ngày ({row['Pct_Days']:6.2f}%) | Std: {row['Std_Log_Return']:.4f} | Vol20: {row['Mean_Volatility_20']:.4f}")


# =====================================================================
# 4. CLASS TRỰC QUAN HÓA & TỰ ĐỘNG LƯU ẢNH (NO SHOW, SAVE TO FILE)
# =====================================================================
class MSARVisualizer:
    """Tập hợp các hàm vẽ biểu đồ và LƯU ẢNH trực tiếp vào thư mục chỉ định."""

    @staticmethod
    def plot_metric_comparison(summary_eval_df: pd.DataFrame, save_dir: str):
        """Vẽ và lưu biểu đồ so sánh AIC, BIC và Log-Likelihood giữa các mô hình."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 1. So sánh Log-Likelihood
        sns.barplot(
            data=summary_eval_df, x="Split", y="Log_Likelihood", hue="Model", 
            ax=axes[0], palette="Blues_d"
        )
        axes[0].set_title("Log-Likelihood (Cao hơn = Tốt hơn)", fontsize=12, fontweight='bold')
        axes[0].set_ylabel("Log-Likelihood")

        # 2. So sánh AIC
        sns.barplot(
            data=summary_eval_df, x="Split", y="AIC", hue="Model", 
            ax=axes[1], palette="Reds_d"
        )
        axes[1].set_title("AIC (Nhỏ/Âm hơn = Tốt hơn)", fontsize=12, fontweight='bold')
        axes[1].set_ylabel("AIC Score")

        # 3. So sánh BIC
        sns.barplot(
            data=summary_eval_df, x="Split", y="BIC", hue="Model", 
            ax=axes[2], palette="Oranges_d"
        )
        axes[2].set_title("BIC (Nhỏ/Âm hơn = Tốt hơn)", fontsize=12, fontweight='bold')
        axes[2].set_ylabel("BIC Score")

        plt.suptitle("SO SÁNH CHỈ SỐ ĐÁNH GIÁ MÔ HÌNH TRÊN CÁC TẬP DỮ LIỆU", fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        out_path = os.path.join(save_dir, "01_model_metric_comparison.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> Đã lưu ảnh: {out_path}")

    @staticmethod
    def plot_transition_heatmaps(results_dict: Dict[str, Any], save_dir: str):
        """Vẽ và lưu Heatmap Ma trận Chuyển trạng thái."""
        n_models = len(results_dict)
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
        if n_models == 1:
            axes = [axes]

        for idx, (name, res) in enumerate(results_dict.items()):
            p_matrix = res["transition_matrix"]
            sns.heatmap(
                p_matrix, annot=True, fmt=".3f", cmap="YlGnBu", 
                cbar=False, ax=axes[idx], vmin=0, vmax=1, annot_kws={"size": 11, "weight": "bold"}
            )
            axes[idx].set_title(f"Ma trận Chuyển Trạng thái\n[{name}]", fontsize=12, fontweight='bold')
            axes[idx].set_xlabel("Chuyển sang (Next Regime)")
            axes[idx].set_ylabel("Từ (Current Regime)")

        plt.tight_layout()
        out_path = os.path.join(save_dir, "02_transition_matrices.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> Đã lưu ảnh: {out_path}")

    @staticmethod
    def plot_volatility_profile(summary_stats_df: pd.DataFrame, save_dir: str):
        """Vẽ và lưu biểu đồ so sánh độ biến động (Volatility) trên tập Test."""
        df_reset = summary_stats_df.reset_index().rename(columns={"index": "Regime_Split"})
        
        df_test_stats = df_reset[df_reset["Regime_Split"].str.startswith("Test")].copy()
        df_test_stats["Regime_Name"] = df_test_stats["Regime_Split"].apply(lambda x: x.replace("Test_", ""))

        plt.figure(figsize=(10, 5))
        sns.barplot(
            data=df_test_stats, x="Regime_Name", y="Std_Log_Return", hue="Model", palette="viridis"
        )
        plt.title("SO SÁNH ĐỘ BIẾN ĐỘNG (STD LOG RETURN) TRÊN TẬP TEST NGOÀI MẪU", fontsize=13, fontweight='bold')
        plt.xlabel("Trạng thái Thị trường")
        plt.ylabel("Độ biến động (Standard Deviation)")
        plt.legend(title="Mô hình")
        plt.tight_layout()
        
        out_path = os.path.join(save_dir, "03_out_of_sample_volatility.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> Đã lưu ảnh: {out_path}")

    @staticmethod
    def plot_regimes_over_time(
        df_split: pd.DataFrame, 
        results_dict: Dict[str, Any], 
        save_dir: str,
        split_name: str = "Test",
        max_display_days: int = 500
    ):
        """Vẽ và lưu biểu đồ chuỗi thời gian tô màu theo Regime."""
        n_models = len(results_dict)
        fig, axes = plt.subplots(n_models, 1, figsize=(15, 4 * n_models), sharex=True)
        if n_models == 1:
            axes = [axes]

        colors = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6', '#34495e']

        for idx, (name, res) in enumerate(results_dict.items()):
            pipeline = res["pipeline"]
            p = pipeline.config.order
            
            df_plot = df_split.tail(max_display_days).copy() if len(df_split) > max_display_days else df_split.copy()
            
            regimes = pipeline.predict_regimes(df_plot)
            valid_index = df_plot.iloc[p:].index
            returns = df_plot.iloc[p:][pipeline.config.target_col].values
            
            ax = axes[idx]
            ax.plot(valid_index, returns, color='black', alpha=0.5, linewidth=0.8, label="Log Return (Z-score)")
            
            unique_regimes = sorted(regimes.unique())
            for r in unique_regimes:
                mask = (regimes == r)
                ax.fill_between(
                    valid_index, returns.min(), returns.max(), where=mask, 
                    color=colors[r % len(colors)], alpha=0.3, label=f"Regime {r}"
                )
            
            ax.set_title(f"Dự báo Trạng thái Thị trường theo Thời gian trên tập [{split_name}] - Mô hình: {name}", fontsize=11, fontweight='bold')
            ax.set_ylabel("Log Return (Z)")
            ax.legend(loc="upper right", frameon=True)

        plt.xlabel("Chỉ số Ngày (Index)")
        plt.tight_layout()
        
        out_path = os.path.join(save_dir, f"04_regimes_over_time_{split_name.lower()}.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> Đã lưu ảnh: {out_path}")


# =====================================================================
# 5. CHƯƠNG TRÌNH CHẠY CHÍNH (MAIN EXECUTION SCRIPT)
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

    # 1. Tạo các thư mục lưu trữ sản phẩm đầu ra (Figures & Logs)
    fig_dir, log_dir = setup_directories(output_dir="reports")
    log_file_path = os.path.join(log_dir, "msar_experiment.log")

    # 2. Bắt đầu kích hoạt DualLogger (Ghi đồng thời ra Console và File Log)
    sys.stdout = DualLogger(log_file_path)

    print(f"Thư mục lưu Ảnh biểu đồ : {fig_dir}")
    print(f"Thư mục lưu File Log   : {log_file_path}\n")

    # 3. Định nghĩa danh sách các Config cần so sánh
    configs = {
        "MS-AR Thuần túy (Pure)": MSARConfig(
            target_col="log_return_z",
            exog_cols=None,
            k_regimes=3,
            order=1,
            switching_trend=True,
            switching_ar=True,
            switching_variance=True,
            method="bfgs"
        ),
        "MS-AR Mở rộng (Enhanced)": MSARConfig(
            target_col="log_return_z",
            exog_cols=["Sentiment_z", "RSI_z", "volume_zscore_20_z"],
            k_regimes=3,
            order=1,
            switching_trend=True,
            switching_ar=True,
            switching_variance=True,
            method="bfgs"
        )
    }

    # 4. Chạy thử nghiệm toàn bộ các Config
    results_dict, summary_eval_df, summary_stats_df, df_train, df_val, df_test = run_all_experiments(
        configs_dict=configs,
        data_path="market_features.csv"
    )

    # 5. IN BẢNG SO SÁNH AIC / BIC / LOG-LIKELIHOOD CHUNG
    print("=========================================================")
    print("        BẢNG SO SÁNH AIC / BIC / LOG-LIKELIHOOD CHUNG")
    print("=========================================================")
    print(summary_eval_df[["Model", "Split", "N_Rows", "Log_Likelihood", "AIC", "BIC"]].to_string(index=False))

    # 6. IN THỐNG KÊ ĐẶC TÍNH TÀI CHÍNH ĐẦY ĐỦ (TRAIN / VALIDATION / TEST)
    print("\n=========================================================")
    print("   THỐNG KÊ ĐẶC TÍNH TÀI CHÍNH THEO TRẠNG THÁI (OUT-OF-SAMPLE & IN-SAMPLE)")
    print("=========================================================")
    print(summary_stats_df[["Model", "Count", "Pct_Days", "Mean_Log_Return", "Std_Log_Return", "Mean_Volatility_20", "Mean_RSI", "Mean_Sentiment"]].to_string())

    # 7. IN PHÂN TÍCH DIỄN GIẢI Ý NGHĨA CỦA TỪNG REGIME
    print_regime_interpretations(summary_stats_df)

    # 8. THỰC HIỆN VẼ VÀ LƯU TẤT CẢ BIỂU ĐỒ VÀO THƯ MỤC
    print("\n=========================================================")
    print("          ĐANG TẠO VÀ LƯU CÁC BIỂU ĐỒ HÌNH ẢNH")
    print("=========================================================")
    
    MSARVisualizer.plot_metric_comparison(summary_eval_df, save_dir=fig_dir)
    MSARVisualizer.plot_transition_heatmaps(results_dict, save_dir=fig_dir)
    MSARVisualizer.plot_volatility_profile(summary_stats_df, save_dir=fig_dir)
    MSARVisualizer.plot_regimes_over_time(df_test, results_dict, save_dir=fig_dir, split_name="Test", max_display_days=400)

    print("\n=========================================================")
    print("   THỰC NGHIỆM HOÀN TẤT THÀNH CÔNG!")
    print(f"   - File Báo cáo chi tiết  : {log_file_path}")
    print(f"   - Tất cả Biểu đồ (4 ảnh) : {fig_dir}")
    print("=========================================================")