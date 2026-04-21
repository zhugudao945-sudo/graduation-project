from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train proposal-aligned optimized deep forecasting models.")
    parser.add_argument("--data", required=True, help="CSV/XLSX data file")
    parser.add_argument("--time-col", default=None, help="Optional time column for stable sorting")
    parser.add_argument("--feature-cols", default=None, help="Comma separated feature columns; default uses all numeric columns except time")
    parser.add_argument("--target-cols", default=None, help="Comma separated target columns; default equals feature columns")
    parser.add_argument("--history-steps", type=int, default=10, help="Number of samples before t; current t is included automatically")
    parser.add_argument("--forecast-horizon", type=int, default=1, help="Forecast horizon")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Chronological train ratio")
    parser.add_argument("--val-ratio-within-train", type=float, default=0.1, help="Validation ratio taken from the tail of the training segment")
    parser.add_argument("--epochs", type=int, default=160, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker processes. Default: 0 on Windows, 4 on non-Windows with CUDA, else 0.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Training device. auto defaults to CPU on Windows for stability, otherwise CUDA when available.",
    )
    parser.add_argument("--output-dir", default="forecast_outputs_proposal_opt", help="Output directory")
    parser.add_argument("--model", default=None, help="Specify model type to train (e.g., simple_lstm, simple_gru, simple_cnn, bp, cnn_lstm)")
    parser.add_argument("--scaler", default="robust", choices=["standard", "robust", "power", "log_standard"],
                        help="Scaler method: standard (StandardScaler), robust (RobustScaler, better for outliers), power (PowerTransformer, handles skewed distributions), log_standard (log transform + StandardScaler)")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_cuda_optimizations() -> None:
    """启用PyTorch CUDA优化以提高GPU利用率和训练速度"""
    if torch.cuda.is_available():
        # 允许TF32精度计算（Ampere+架构GPU有显著加速）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # 启用cudnn自动调优，为当前硬件选择最优卷积算法
        torch.backends.cudnn.benchmark = True


def parse_cols(value: str | None) -> List[str] | None:
    if not value:
        return None
    cols = [item.strip() for item in value.split(",") if item.strip()]
    return cols or None


def load_dataframe(path: Path, time_col: str | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk", "mbcs"]
        df = None
        last_error = None
        for encoding in encodings:
            try:
                df = pd.read_csv(path, encoding=encoding)
                break
            except (UnicodeDecodeError, LookupError) as exc:
                last_error = exc
        if df is None:
            raise ValueError(f"Cannot decode csv: {path}") from last_error
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError("Only CSV/XLSX/XLS are supported.")

    if time_col:
        if time_col not in df.columns:
            raise ValueError(f"time column not found: {time_col}")
        df = df.sort_values(time_col, kind="stable").reset_index(drop=True)

    return df


def resolve_columns(df: pd.DataFrame, time_col: str | None, feature_cols: List[str] | None, target_cols: List[str] | None) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in numeric_cols:
        numeric_cols.remove(time_col)
    if feature_cols is None:
        feature_cols = list(numeric_cols)
    if target_cols is None:
        target_cols = list(feature_cols)
    return feature_cols, target_cols


def clean_raw_dataframe(df: pd.DataFrame, value_cols: Sequence[str]) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.loc[:, value_cols] = cleaned.loc[:, value_cols].apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned.loc[:, value_cols] = cleaned.loc[:, value_cols].interpolate(method="linear", limit_direction="both")
    cleaned.loc[:, value_cols] = cleaned.loc[:, value_cols].ffill().bfill()
    if cleaned.loc[:, value_cols].isna().any().any():
        bad = cleaned.loc[:, value_cols].columns[cleaned.loc[:, value_cols].isna().any()].tolist()
        raise ValueError(f"NaN remains in columns: {bad}")
    return cleaned


def build_engineered_features(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """
    改进的特征工程函数，专门针对气体浓度预测优化
    为气体浓度变量添加专门的特征处理方法，提高预测精度
    """
    base = df.loc[:, feature_cols].copy()

    # 基础特征（原始值）
    features = [base]

    # 1. 差分特征（捕捉趋势）
    diff1 = base.diff().fillna(0.0).add_prefix("diff1__")
    features.append(diff1)

    # 针对气体浓度的二阶差分特征
    gas_vars = [col for col in feature_cols if 'CO' in col or 'C2H4' in col]
    for col in gas_vars:
        diff2_col = base[col].diff(2).fillna(0.0).rename(f"diff2__{col}")
        features.append(diff2_col)

    # 2. 滚动统计特征（捕捉局部趋势和波动）
    temp_vars = [col for col in feature_cols if '温度测点' in col]

    # 气体浓度变量使用专门优化的窗口
    for col in gas_vars:
        # 移动平均
        mean3_col = base[col].rolling(window=3, min_periods=1).mean().rename(f"mean3__{col}")
        mean7_col = base[col].rolling(window=7, min_periods=1).mean().rename(f"mean7__{col}")
        mean10_col = base[col].rolling(window=10, min_periods=1).mean().rename(f"mean10__{col}")
        features.extend([mean3_col, mean7_col, mean10_col])
        # 移动标准差
        std5_col = base[col].rolling(window=5, min_periods=1).std().fillna(0.0).rename(f"std5__{col}")
        std10_col = base[col].rolling(window=10, min_periods=1).std().fillna(0.0).rename(f"std10__{col}")
        features.extend([std5_col, std10_col])
        # 移动中位数
        median5_col = base[col].rolling(window=5, min_periods=1).median().rename(f"median5__{col}")
        features.append(median5_col)

    # 温度变量使用较小窗口
    for col in temp_vars:
        # 移动平均
        mean3_col = base[col].rolling(window=3, min_periods=1).mean().rename(f"mean3__{col}")
        features.append(mean3_col)
        # 移动标准差
        std3_col = base[col].rolling(window=3, min_periods=1).std().fillna(0.0).rename(f"std3__{col}")
        features.append(std3_col)

    # 3. 气体浓度专门化统计特征（捕捉整体分布特性）
    for col in gas_vars:
        # 相对变化率
        pct_change = base[col].pct_change().fillna(0.0).rename(f"pct_change__{col}")
        features.append(pct_change)
        # 与移动平均的偏差
        ma5_bias = (base[col] - base[col].rolling(window=5, min_periods=1).mean()).rename(f"ma5_bias__{col}")
        features.append(ma5_bias)
        # 累积和特征
        cumulative_sum = base[col].cumsum().rename(f"cumulative_sum__{col}")
        features.append(cumulative_sum)
        # 累积百分比变化
        cumulative_pct = (base[col] / base[col].expanding().mean()).fillna(0.0).rename(f"cumulative_pct__{col}")
        features.append(cumulative_pct)
        # 指数移动平均
        ema5_col = base[col].ewm(span=5, adjust=False).mean().rename(f"ema5__{col}")
        features.append(ema5_col)

    # 4. 交叉变量特征（捕捉变量间关系）
    # 只保留最相关的交互特征
    selected_temp_gas_pairs = [
        ('温度测点1', '1-CO'),
        ('温度测点2', '1-CO'),
        ('温度测点3', '1-CO'),
        ('温度测点1', '1-C2H4'),
        ('温度测点2', '1-C2H4'),
        ('温度测点3', '1-C2H4'),
    ]

    for temp_col, gas_col in selected_temp_gas_pairs:
        # 温度与气体浓度的乘积
        product_col = (base[temp_col] * base[gas_col]).rename(f"product__{temp_col}x{gas_col}")
        features.append(product_col)
        # 温度与气体浓度的比值
        ratio_col = (base[temp_col] / (base[gas_col] + 1e-8)).rename(f"ratio__{temp_col}x{gas_col}")
        features.append(ratio_col)

    # 气体浓度间的交叉特征
    for i in range(len(gas_vars)):
        for j in range(i + 1, len(gas_vars)):
            col1, col2 = gas_vars[i], gas_vars[j]
            # 气体浓度比值
            ratio_col = (base[col1] / (base[col2] + 1e-8)).rename(f"ratio__{col1}x{col2}")
            features.append(ratio_col)
            # 气体浓度乘积
            product_col = (base[col1] * base[col2]).rename(f"product__{col1}x{col2}")
            features.append(product_col)

    # 合并所有特征
    engineered = pd.concat(features, axis=1)

    # 处理可能的无穷大值和缺失值
    engineered = engineered.replace([np.inf, -np.inf], np.nan)
    engineered = engineered.fillna(0.0)
    engineered = engineered.clip(lower=-1e4, upper=1e4)  # 限制极端值

    print(f"特征工程完成: {len(base.columns)} -> {len(engineered.columns)} 个特征")
    return engineered


@dataclass
class Windowed:
    x_seq: np.ndarray
    baseline_raw: np.ndarray
    y_raw: np.ndarray
    meta: pd.DataFrame


def build_windows(
    df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    target_cols: Sequence[str],
    history_steps: int,
    forecast_horizon: int,
    time_col: str | None,
) -> Windowed:
    x_values = feature_frame.to_numpy(dtype=np.float32)
    target_values = df.loc[:, target_cols].to_numpy(dtype=np.float32)

    x_seq: List[np.ndarray] = []
    baseline_raw: List[np.ndarray] = []
    y_raw: List[np.ndarray] = []
    meta_rows: List[Dict[str, object]] = []

    for t in range(history_steps, len(df) - forecast_horizon):
        x_seq.append(x_values[t - history_steps : t + 1])
        baseline_raw.append(target_values[t])
        y_raw.append(target_values[t + forecast_horizon])
        row: Dict[str, object] = {"current_index_t": int(t), "target_index": int(t + forecast_horizon)}
        if time_col:
            row["current_time_t"] = df.loc[t, time_col]
            row["target_time"] = df.loc[t + forecast_horizon, time_col]
        meta_rows.append(row)

    return Windowed(
        x_seq=np.asarray(x_seq, dtype=np.float32),
        baseline_raw=np.asarray(baseline_raw, dtype=np.float32),
        y_raw=np.asarray(y_raw, dtype=np.float32),
        meta=pd.DataFrame(meta_rows),
    )


def split_windowed(windowed: Windowed, train_ratio: float, val_ratio_within_train: float) -> Dict[str, np.ndarray | pd.DataFrame]:
    n = len(windowed.x_seq)
    train_end = max(2, int(n * train_ratio))
    train_end = min(train_end, n - 1)
    val_size = max(1, int(train_end * val_ratio_within_train))
    fit_end = train_end - val_size
    if fit_end < 1:
        raise ValueError("Not enough samples after train/val split.")

    return {
        "x_fit": windowed.x_seq[:fit_end],
        "x_val": windowed.x_seq[fit_end:train_end],
        "x_test": windowed.x_seq[train_end:],
        "base_fit": windowed.baseline_raw[:fit_end],
        "base_val": windowed.baseline_raw[fit_end:train_end],
        "base_test": windowed.baseline_raw[train_end:],
        "y_fit": windowed.y_raw[:fit_end],
        "y_val": windowed.y_raw[fit_end:train_end],
        "y_test": windowed.y_raw[train_end:],
        "meta_test": windowed.meta.iloc[train_end:].reset_index(drop=True),
    }


def fit_scalers(x_fit: np.ndarray, y_fit: np.ndarray, use_robust: bool = False, use_power_transform: bool = False, use_log_transform: bool = False) -> Tuple[object, object]:
    """
    拟合数据标准化器，支持多种标准化方法

    参数:
        x_fit: 特征数据
        y_fit: 目标数据
        use_robust: 是否使用RobustScaler（对异常值更鲁棒）
        use_power_transform: 是否使用PowerTransformer（处理非线性分布）
        use_log_transform: 是否使用对数变换（处理小值数据）

    返回:
        特征数据标准化器, 目标数据标准化器
    """
    # 对数变换处理，确保数据为非负值
    if use_log_transform:
        # 添加一个小的常数，确保所有值都是正数
        eps = 1e-8
        x_fit = np.log1p(np.abs(x_fit) + eps) * np.sign(x_fit)
        y_fit = np.log1p(np.abs(y_fit) + eps) * np.sign(y_fit)

    if use_robust:
        x_scaler = RobustScaler()
        y_scaler = RobustScaler()
    elif use_power_transform:
        x_scaler = PowerTransformer(method='yeo-johnson')
        y_scaler = PowerTransformer(method='yeo-johnson')
    else:
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()

    x_scaler.fit(x_fit.reshape(-1, x_fit.shape[-1]))
    y_scaler.fit(y_fit)

    # 保存对数变换标志
    x_scaler.use_log_transform = use_log_transform
    y_scaler.use_log_transform = use_log_transform
    return x_scaler, y_scaler


def transform_sequence(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """
    转换序列数据，支持对数变换
    """
    if hasattr(scaler, 'use_log_transform') and scaler.use_log_transform:
        eps = 1e-8
        x = np.log1p(np.abs(x) + eps) * np.sign(x)
    shape = x.shape
    out = scaler.transform(x.reshape(-1, shape[-1])).reshape(shape)
    return out.astype(np.float32)


def transform_target_like(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """
    转换目标数据，支持对数变换
    """
    if hasattr(scaler, 'use_log_transform') and scaler.use_log_transform:
        eps = 1e-8
        x = np.log1p(np.abs(x) + eps) * np.sign(x)
    return scaler.transform(x).astype(np.float32)


def inverse_targets(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """
    逆转换目标数据，支持对数变换
    """
    x = scaler.inverse_transform(x)
    if hasattr(scaler, 'use_log_transform') and scaler.use_log_transform:
        x = np.expm1(np.abs(x)) * np.sign(x)
    return x


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100.0)


def safe_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    对称平均绝对百分比误差 (Symmetric MAPE)
    避免了MAPE在值接近零时的问题
    """
    mask = np.abs(y_true) + np.abs(y_pred) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / (np.abs(y_true[mask]) + np.abs(y_pred[mask]))) * 100.0)


def safe_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    归一化均方根误差 (Normalized RMSE)
    使用标准差归一化
    """
    rmse = math.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))
    std = np.std(y_true.reshape(-1))
    if std < 1e-8:
        return float("nan")
    return float(rmse / std)


def safe_msle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    均方对数误差 (Mean Squared Log Error)
    对小值预测更敏感
    """
    # 避免取对数时出现负数值
    y_true_clipped = np.clip(y_true, 1e-8, None)
    y_pred_clipped = np.clip(y_pred, 1e-8, None)
    return float(mean_squared_error(np.log(y_true_clipped), np.log(y_pred_clipped)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    改进的评估指标函数，专门针对气体浓度预测优化
    添加了SMAPE、NRMSE和MSLE等更适合气体浓度预测的指标
    """
    return {
        "mse": float(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "rmse": float(math.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))),
        "mae": float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "mape": safe_mape(y_true.reshape(-1), y_pred.reshape(-1)),
        "smape": safe_smape(y_true.reshape(-1), y_pred.reshape(-1)),
        "nrmse": safe_nrmse(y_true.reshape(-1), y_pred.reshape(-1)),
        "msle": safe_msle(y_true.reshape(-1), y_pred.reshape(-1)),
    }


class ForecastDataset(Dataset):
    def __init__(self, x_seq: np.ndarray, baseline_scaled: np.ndarray, y_scaled: np.ndarray) -> None:
        self.x_seq = torch.as_tensor(x_seq, dtype=torch.float32)
        self.baseline_scaled = torch.as_tensor(baseline_scaled, dtype=torch.float32)
        self.y_scaled = torch.as_tensor(y_scaled, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x_seq.shape[0])

    def __getitem__(self, idx: int):
        return self.x_seq[idx], self.baseline_scaled[idx], self.y_scaled[idx]


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = torch.tanh(self.proj(x))
        weights = torch.softmax(self.score(attn), dim=1)
        return torch.sum(weights * x, dim=1)


class ConvFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, conv_channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.transpose(1, 2)


class CNNOnlyResidual(nn.Module):
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.extractor = ConvFeatureExtractor(input_dim, conv_channels, dropout)
        self.pool = AttentionPooling(conv_channels)
        self.skip = nn.Linear(input_dim * seq_len, output_dim)
        self.head = nn.Sequential(
            nn.Linear(conv_channels, conv_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(conv_channels * 2, conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(conv_channels, output_dim),
        )

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        feat = self.extractor(x_seq)
        ctx = self.pool(feat)
        skip = self.skip(x_seq.reshape(x_seq.shape[0], -1))
        delta = self.head(ctx)
        return baseline_scaled + skip + delta


class CNNLSTMAttentionResidual(nn.Module):
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 64, hidden_size: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.extractor = ConvFeatureExtractor(input_dim, conv_channels, dropout)
        self.lstm = nn.LSTM(conv_channels, hidden_size, num_layers=2, batch_first=True, dropout=dropout)
        self.pool = AttentionPooling(hidden_size)
        self.skip = nn.Linear(input_dim * seq_len, output_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        feat = self.extractor(x_seq)
        out, _ = self.lstm(feat)
        ctx = self.pool(out)
        skip = self.skip(x_seq.reshape(x_seq.shape[0], -1))
        delta = self.head(ctx)
        return baseline_scaled + skip + delta


class CNNBiGRUAttentionResidual(nn.Module):
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 64, hidden_size: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.extractor = ConvFeatureExtractor(input_dim, conv_channels, dropout)
        self.gru = nn.GRU(conv_channels, hidden_size, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True)
        self.pool = AttentionPooling(hidden_size * 2)
        self.skip = nn.Linear(input_dim * seq_len, output_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        feat = self.extractor(x_seq)
        out, _ = self.gru(feat)
        ctx = self.pool(out)
        skip = self.skip(x_seq.reshape(x_seq.shape[0], -1))
        delta = self.head(ctx)
        return baseline_scaled + skip + delta


class GasConcentrationSpecializedModel(nn.Module):
    """
    专门针对气体浓度预测优化的模型架构
    """
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 64, hidden_size: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        # 针对气体浓度变量优化的特征提取器
        self.extractor = nn.Sequential(
            ConvFeatureExtractor(input_dim, conv_channels, dropout),
            nn.LayerNorm([seq_len, conv_channels]),
        )

        # 双向 LSTM 用于捕捉长短期依赖
        self.lstm = nn.LSTM(conv_channels, hidden_size, num_layers=2, batch_first=True,
                          dropout=dropout, bidirectional=True)

        # 多尺度注意力池化
        self.attention1 = AttentionPooling(hidden_size * 2)
        self.attention2 = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        self.skip = nn.Linear(input_dim * seq_len, output_dim)

        # 深层全连接层，专门针对气体浓度预测优化
        # 正确计算输入维度：双向 LSTM 输出是 hidden_size*2，加上平均池化是 hidden_size*3
        lstm_output_dim = hidden_size * 2
        self.head = nn.Sequential(
            nn.Linear(lstm_output_dim * 3, lstm_output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(lstm_output_dim * 2),
            nn.Linear(lstm_output_dim * 2, lstm_output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(lstm_output_dim),
            nn.Linear(lstm_output_dim, output_dim),
        )

        # 针对气体浓度变量的专门输出层
        self.gas_output = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        # 特征提取
        feat = self.extractor(x_seq)

        # 序列建模
        out, _ = self.lstm(feat)

        # 多尺度注意力
        attn1 = self.attention1(out)

        # 第二个注意力机制
        attn2 = torch.softmax(self.attention2(out).squeeze(-1), dim=1)
        attn2 = torch.sum(out * attn2.unsqueeze(-1), dim=1)

        # 合并注意力输出
        combined_attn = torch.cat([attn1, attn2, torch.mean(out, dim=1)], dim=-1)

        # 跳跃连接
        skip = self.skip(x_seq.reshape(x_seq.shape[0], -1))

        # 输出预测
        delta = self.head(combined_attn)
        prediction = baseline_scaled + skip + delta

        # 专门针对气体浓度变量的处理
        return self.gas_output(prediction)


class SimpleLSTM(nn.Module):
    """简单的LSTM模型，与老师算法中的LSTM模型架构一致"""
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, hidden_size: int = 50, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout2 = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x_seq)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        x = self.dense(x[:, -1, :])  # 只取最后一个时间步的输出
        return x


class SimpleGRU(nn.Module):
    """简单的GRU模型，与老师算法中的GRU模型架构一致"""
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, hidden_size: int = 50, dropout: float = 0.2) -> None:
        super().__init__()
        self.gru1 = nn.GRU(input_dim, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout2 = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        x, _ = self.gru1(x_seq)
        x = self.dropout1(x)
        x, _ = self.gru2(x)
        x = self.dropout2(x)
        x = self.dense(x[:, -1, :])  # 只取最后一个时间步的输出
        return x


class SimpleCNN(nn.Module):
    """简单的CNN模型，与老师算法中的CNN模型架构一致"""
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 32, hidden_size: int = 100, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, conv_channels, kernel_size=1, padding='same')
        self.maxpool1 = nn.MaxPool1d(kernel_size=1)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=1, padding='same')
        self.maxpool2 = nn.MaxPool1d(kernel_size=1)
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(conv_channels * seq_len, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.dense2 = nn.Linear(hidden_size, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        x = x_seq.transpose(1, 2)
        x = nn.functional.relu(self.conv1(x))
        x = self.maxpool1(x)
        x = nn.functional.relu(self.conv2(x))
        x = self.maxpool2(x)
        x = self.flatten(x)
        x = nn.functional.relu(self.dense1(x))
        x = self.dropout(x)
        x = self.dense2(x)
        return x


class BPModel(nn.Module):
    """简单的BP模型（前馈神经网络），与老师算法中的BP模型架构一致"""
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, hidden_size: int = 50, dropout: float = 0.2) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.dense1 = nn.Linear(input_dim * seq_len, hidden_size)
        self.dropout1 = nn.Dropout(dropout)
        self.dense2 = nn.Linear(hidden_size, hidden_size)
        self.dropout2 = nn.Dropout(dropout)
        self.dense3 = nn.Linear(hidden_size, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x_seq)
        x = nn.functional.relu(self.dense1(x))
        x = self.dropout1(x)
        x = nn.functional.relu(self.dense2(x))
        x = self.dropout2(x)
        x = self.dense3(x)
        return x


class CNNLSTMModel(nn.Module):
    """CNN-LSTM模型，与老师算法中的CNN-LSTM模型架构一致"""
    def __init__(self, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 32, hidden_size: int = 50, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, conv_channels, kernel_size=1, padding='same')
        self.maxpool1 = nn.MaxPool1d(kernel_size=1)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=1, padding='same')
        self.maxpool2 = nn.MaxPool1d(kernel_size=1)
        self.lstm1 = nn.LSTM(conv_channels, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True, dropout=0.0, bidirectional=False)
        self.dropout2 = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        x = x_seq.transpose(1, 2)
        x = nn.functional.relu(self.conv1(x))
        x = self.maxpool1(x)
        x = nn.functional.relu(self.conv2(x))
        x = self.maxpool2(x)
        x = x.transpose(1, 2)  # 重新调整形状以符合 LSTM 输入要求
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        x = self.dense(x[:, -1, :])  # 只取最后一个时间步的输出
        return x


class TemporalBlock(nn.Module):
    """TCN 的时序块 - 膨胀卷积 + 残差连接"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                              dilation=dilation, padding='same')
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                              dilation=dilation, padding='same')
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(out + x)


class TCN(nn.Module):
    """
    Temporal Convolutional Network (TCN) 时序卷积网络
    使用膨胀卷积捕捉长距离依赖，比RNN更高效并行
    """
    def __init__(self, input_dim: int, seq_len: int, output_dim: int,
                 num_channels: List[int] = [64, 64, 128, 128], kernel_size: int = 3,
                 dropout: float = 0.2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len

        # 构建 TCN 网络
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers.append(TemporalBlock(in_channels, out_channels, kernel_size,
                                       dilation_size, dropout))

        self.tcn_layers = nn.Sequential(*layers)

        # 全局池化 + 输出头
        self.final_channels = num_channels[-1]
        self.attention_pool = AttentionPooling(self.final_channels)
        self.head = nn.Sequential(
            nn.Linear(self.final_channels, self.final_channels // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.final_channels // 2, output_dim),
        )

        # 跳跃连接
        self.skip = nn.Linear(input_dim * seq_len, output_dim)

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        # x_seq shape: (batch, seq_len, input_dim)
        x = x_seq.transpose(1, 2)  # -> (batch, input_dim, seq_len)
        x = self.tcn_layers(x)
        x = x.transpose(1, 2)  # -> (batch, seq_len, final_channels)

        # 对序列维度进行注意力池化
        x = self.attention_pool(x)
        delta = self.head(x)
        skip = self.skip(x_seq.reshape(x_seq.shape[0], -1))
        return baseline_scaled + skip + delta


class TCNCNNBiGRUAttention(nn.Module):
    """
    混合模型: TCN + CNN + BiGRU + Attention
    结合 TCN 的并行优势和 BiGRU 的序列建模能力
    """
    def __init__(self, input_dim: int, seq_len: int, output_dim: int,
                 conv_channels: int = 64, hidden_size: int = 128,
                 dropout: float = 0.2) -> None:
        super().__init__()

        # TCN 特征提取
        self.tcn = TCN(input_dim, seq_len, conv_channels,
                      num_channels=[conv_channels, conv_channels],
                      kernel_size=3, dropout=dropout)

        # CNN 进一步提取局部特征
        self.conv_extractor = ConvFeatureExtractor(conv_channels, conv_channels, dropout)

        # BiGRU 序列建模
        self.gru = nn.GRU(conv_channels, hidden_size, num_layers=2,
                         batch_first=True, dropout=dropout, bidirectional=True)

        # 注意力池化
        self.pool = AttentionPooling(hidden_size * 2)

        # 输出头
        self.skip = nn.Linear(input_dim * seq_len, output_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x_seq: torch.Tensor, baseline_scaled: torch.Tensor) -> torch.Tensor:
        batch_size = x_seq.shape[0]

        # TCN 特征提取
        x = x_seq  # (batch, seq_len, input_dim)
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        x = self.tcn.tcn_layers(x)  # (batch, conv_channels, seq_len)
        x = x.transpose(1, 2)  # (batch, seq_len, conv_channels)

        # CNN 进一步提取
        feat = self.conv_extractor(x)

        # BiGRU
        out, _ = self.gru(feat)

        # 注意力池化
        ctx = self.pool(out)

        # 输出
        skip = self.skip(x_seq.reshape(batch_size, -1))
        delta = self.head(ctx)
        return baseline_scaled + skip + delta


def build_model(name: str, input_dim: int, seq_len: int, output_dim: int, conv_channels: int = 32, hidden_size: int = 50, dropout: float = 0.2) -> nn.Module:
    if name == "cnn":
        return CNNOnlyResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, dropout=dropout)
    if name == "cnn_lstm_attention":
        return CNNLSTMAttentionResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    if name == "cnn_bigru_attention":
        return CNNBiGRUAttentionResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    if name == "gas_specialized":
        return GasConcentrationSpecializedModel(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    if name == "simple_lstm":
        return SimpleLSTM(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, hidden_size=hidden_size, dropout=dropout)
    if name == "simple_gru":
        return SimpleGRU(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, hidden_size=hidden_size, dropout=dropout)
    if name == "simple_cnn":
        return SimpleCNN(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=100, dropout=dropout)
    if name == "bp":
        return BPModel(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, hidden_size=hidden_size, dropout=dropout)
    if name == "cnn_lstm":
        return CNNLSTMModel(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    if name == "tcn":
        return TCN(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim,
                  num_channels=[conv_channels, conv_channels*2, conv_channels*2],
                  kernel_size=3, dropout=dropout)
    if name == "tcn_bigru_attention":
        return TCNCNNBiGRUAttention(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim,
                                  conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    raise ValueError(name)


def evaluate_scaled(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for x_seq, baseline_scaled, y_scaled in loader:
            x_seq = x_seq.to(device)
            baseline_scaled = baseline_scaled.to(device)
            y_scaled = y_scaled.to(device)
            pred = model(x_seq, baseline_scaled)
            loss = criterion(pred, y_scaled)
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(model: nn.Module, x_seq: np.ndarray, baseline_scaled: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_seq), batch_size):
            end = start + batch_size
            xb = torch.as_tensor(x_seq[start:end], dtype=torch.float32, device=device)
            bb = torch.as_tensor(baseline_scaled[start:end], dtype=torch.float32, device=device)
            pred = model(xb, bb).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0)


def save_model(model: nn.Module, path: Path, model_name: str, config: Dict[str, object], input_dim: int, seq_len: int, output_dim: int) -> None:
    """保存模型及其配置"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_name': model_name,
        'config': config,
        'input_dim': input_dim,
        'seq_len': seq_len,
        'output_dim': output_dim
    }, path)

def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")

    # auto mode: use GPU if available
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def select_num_workers(requested_num_workers: int | None, use_cuda: bool) -> int:
    if requested_num_workers is not None:
        return max(0, int(requested_num_workers))
    # Default to 4 workers on all platforms when GPU is used (Windows safe with spawn)
    return 4 if use_cuda else 0


def build_dataloaders_with_fallback(
    splits: Dict[str, np.ndarray | pd.DataFrame],
    batch_size: int,
    requested_num_workers: int | None,
    use_cuda: bool,
) -> Tuple[DataLoader, DataLoader, int]:
    num_workers = select_num_workers(requested_num_workers, use_cuda=use_cuda)
    pin_memory = use_cuda

    def _make_loaders(worker_count: int) -> Tuple[DataLoader, DataLoader]:
        kwargs = {
            "batch_size": batch_size,
            "num_workers": worker_count,
            "pin_memory": pin_memory,
        }
        if worker_count > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2
        train_loader_local = DataLoader(
            ForecastDataset(splits["x_fit"], splits["base_fit_scaled"], splits["y_fit_scaled"]),
            shuffle=True,
            **kwargs,
        )
        val_loader_local = DataLoader(
            ForecastDataset(splits["x_val"], splits["base_val_scaled"], splits["y_val_scaled"]),
            shuffle=False,
            **kwargs,
        )
        return train_loader_local, val_loader_local

    try:
        return (*_make_loaders(num_workers), num_workers)
    except (PermissionError, OSError) as exc:
        error_text = str(exc).lower()
        access_denied = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) == 5 or "winerror 5" in error_text or "access is denied" in error_text or "拒绝访问" in error_text
        if num_workers > 0 and access_denied:
            print(f"DataLoader workers={num_workers} failed ({exc}); fallback to num_workers=0.")
            return (*_make_loaders(0), 0)
        raise


def train_one_config(
    model_name: str,
    config: Dict[str, float | int],
    splits: Dict[str, np.ndarray | pd.DataFrame],
    y_scaler: StandardScaler,
    batch_size: int,
    epochs: int,
    seed: int,
    out_dir: Path,
    device: torch.device,
    num_workers: int | None,
) -> Tuple[float, Dict[str, object]]:
    set_seed(seed)
    use_cuda = device.type == "cuda"

    # 优化DataLoader以提高GPU利用率
    # 使用num_workers进行并行数据加载，pin_memory加速数据传输到GPU
    train_loader, val_loader, used_num_workers = build_dataloaders_with_fallback(
        splits=splits,
        batch_size=batch_size,
        requested_num_workers=num_workers,
        use_cuda=use_cuda,
    )

    model = build_model(
        model_name,
        input_dim=splits["x_fit"].shape[-1],
        seq_len=splits["x_fit"].shape[1],
        output_dim=splits["y_fit"].shape[-1],
        conv_channels=int(config["conv_channels"]),
        hidden_size=int(config["hidden_size"]),
        dropout=float(config["dropout"]),
    ).to(device)

    # 优化训练策略
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]),
                               weight_decay=float(config["weight_decay"]),
                               eps=1e-8)

    # 使用ReduceLROnPlateau学习率调度器，减小patience加快学习率调整
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                         factor=0.1,
                                                         patience=15,
                                                         mode='min',
                                                         eps=0.0001,
                                                         cooldown=0,
                                                         min_lr=0.00001)

    criterion = nn.SmoothL1Loss()

    best_state = None
    best_val = float("inf")
    patience = 20  # 验证损失不改善20个epoch即停止，减少冗余训练，加快训练完成
    wait = 0

    # 模型保存路径
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / f"{model_name}_best_model.pt"

    # 混合精度训练
    scaler = torch.amp.GradScaler('cuda') if use_cuda else None

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        for x_seq, baseline_scaled, y_scaled in train_loader:
            x_seq = x_seq.to(device)
            baseline_scaled = baseline_scaled.to(device)
            y_scaled = y_scaled.to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    pred = model(x_seq, baseline_scaled)
                    loss = criterion(pred, y_scaled)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                if not (torch.isnan(grad_norm) or torch.isinf(grad_norm)):
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.zero_grad()
            else:
                pred = model(x_seq, baseline_scaled)
                loss = criterion(pred, y_scaled)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                if not (torch.isnan(grad_norm) or torch.isinf(grad_norm)):
                    optimizer.step()
                else:
                    optimizer.zero_grad()

            if not (torch.isnan(loss) or torch.isinf(loss)):
                epoch_losses.append(float(loss.item()))

        # 如果整个epoch所有batch都产生了NaN，停止训练 - 这个配置不稳定
        if len(epoch_losses) == 0:
            print(f"Epoch {epoch+1}: 所有batch都产生NaN/Inf梯度，停止训练，该配置不稳定")
            return float('inf'), {}

        # 验证
        val_loss = evaluate_scaled(model, val_loader, criterion, device)

        # 如果验证损失是NaN，停止 - 配置不稳定
        if np.isnan(val_loss) or np.isinf(val_loss):
            print(f"验证损失为NaN/Inf，停止训练，该配置不稳定")
            return float('inf'), {}

        # 学习率调度器
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
            # 保存最佳模型
            save_model(
                model,
                best_model_path,
                model_name,
                config,
                splits["x_fit"].shape[-1],
                splits["x_fit"].shape[1],
                splits["y_fit"].shape[-1]
            )
            print(f"最佳模型已保存到: {best_model_path}")
        else:
            wait += 1
            if wait >= patience:
                print(f"验证损失在 {patience} 个epoch内未改善，停止训练")
                break

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {np.mean(epoch_losses):.6f} - Val Loss: {val_loss:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # 保存训练好的模型
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(
        model,
        model_dir / f"{model_name}.pt",
        model_name,
        config,
        splits["x_fit"].shape[-1],
        splits["x_fit"].shape[1],
        splits["y_fit"].shape[-1]
    )

    pred_scaled = predict(model, splits["x_test"], splits["base_test_scaled"], batch_size, device)
    pred_raw = inverse_targets(pred_scaled, y_scaler)

    # 检查预测结果是否包含NaN/Inf，如果有说明模型训练不稳定
    if np.isnan(pred_raw).any() or np.isinf(pred_raw).any():
        print("预测结果包含NaN/Inf，该配置不稳定")
        return float('inf'), {}

    metrics = compute_metrics(splits["y_test"], pred_raw)
    result = {
        "metrics": metrics,
        "config": config,
        "pred_raw": pred_raw,
        "num_workers": used_num_workers,
        "device": device.type,
    }
    return best_val, result


def build_prediction_frame(meta_test: pd.DataFrame, target_cols: Sequence[str], y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    frame = meta_test.copy()
    for idx, col in enumerate(target_cols):
        frame[f"actual__{col}"] = y_true[:, idx]
        frame[f"pred__{col}"] = y_pred[:, idx]
        frame[f"error__{col}"] = y_pred[:, idx] - y_true[:, idx]
    return frame


def per_target_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_cols: Sequence[str], model_name: str) -> pd.DataFrame:
    rows = []
    for idx, col in enumerate(target_cols):
        # 计算基本指标
        mse = float(mean_squared_error(y_true[:, idx], y_pred[:, idx]))
        rmse = float(math.sqrt(mse))
        mae = float(mean_absolute_error(y_true[:, idx], y_pred[:, idx]))
        r2 = float(r2_score(y_true[:, idx], y_pred[:, idx]))
        mape = safe_mape(y_true[:, idx], y_pred[:, idx])

        # 计算新增指标
        smape = safe_smape(y_true[:, idx], y_pred[:, idx])
        nrmse = safe_nrmse(y_true[:, idx], y_pred[:, idx])
        msle = safe_msle(y_true[:, idx], y_pred[:, idx])

        rows.append(
            {
                "algorithm": model_name,
                "target": col,
                "mse": mse,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "mape": mape,
                "smape": smape,
                "nrmse": nrmse,
                "msle": msle,
            }
        )
    return pd.DataFrame(rows)


def classify_target_group(target_name: str) -> str:
    upper_name = str(target_name).upper()
    gas_tokens = ("CO", "C2H4", "CH4", "CO2", "H2", "O2")
    if any(token in upper_name for token in gas_tokens):
        return "gas"
    return "temp"


def compute_group_metrics(per_target: pd.DataFrame, model_name: str) -> pd.DataFrame:
    grouped = per_target.copy()
    grouped["group"] = grouped["target"].map(classify_target_group)
    summary = (
        grouped.groupby("group", as_index=False)[["mse", "rmse", "mae", "r2", "mape", "smape", "nrmse", "msle"]]
        .mean()
        .sort_values("group")
        .reset_index(drop=True)
    )
    summary.insert(0, "algorithm", model_name)
    counts = grouped.groupby("group").size().rename("target_count").reset_index()
    return summary.merge(counts, on="group", how="left")


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        enable_cuda_optimizations()
    print(f"使用设备: {device.type}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    df = load_dataframe(data_path, args.time_col)
    feature_cols, target_cols = resolve_columns(df, args.time_col, parse_cols(args.feature_cols), parse_cols(args.target_cols))
    df = clean_raw_dataframe(df, list(set(feature_cols) | set(target_cols)))
    feature_frame = build_engineered_features(df, feature_cols)

    windowed = build_windows(
        df=df,
        feature_frame=feature_frame,
        target_cols=target_cols,
        history_steps=args.history_steps,
        forecast_horizon=args.forecast_horizon,
        time_col=args.time_col,
    )
    splits = split_windowed(windowed, args.train_ratio, args.val_ratio_within_train)

    # 根据选择的scaler方法映射参数
    scaler_map = {
        "standard": (False, False, False),
        "robust": (True, False, False),
        "power": (False, True, False),
        "log_standard": (False, False, True),
    }
    use_robust, use_power_transform, use_log_transform = scaler_map[args.scaler]
    x_scaler, y_scaler = fit_scalers(
        splits["x_fit"], splits["y_fit"],
        use_robust=use_robust,
        use_power_transform=use_power_transform,
        use_log_transform=use_log_transform
    )
    print(f"使用 {args.scaler} 预处理数据")
    splits["x_fit"] = transform_sequence(splits["x_fit"], x_scaler)
    splits["x_val"] = transform_sequence(splits["x_val"], x_scaler)
    splits["x_test"] = transform_sequence(splits["x_test"], x_scaler)
    splits["base_fit_scaled"] = transform_target_like(splits["base_fit"], y_scaler)
    splits["base_val_scaled"] = transform_target_like(splits["base_val"], y_scaler)
    splits["base_test_scaled"] = transform_target_like(splits["base_test"], y_scaler)
    splits["y_fit_scaled"] = transform_target_like(splits["y_fit"], y_scaler)
    splits["y_val_scaled"] = transform_target_like(splits["y_val"], y_scaler)

    # 使用超参数优化的结果作为搜索空间，只保留性能最佳的模型
    # 学习率降低以提高GPU训练稳定性
    search_space = {
        "cnn": [
            {"conv_channels": 128, "hidden_size": 128, "dropout": 0.20405363293872578, "lr": 0.0010, "weight_decay": 0.0008808975614224908},
        ],
        "cnn_lstm_attention": [
            {"conv_channels": 96, "hidden_size": 256, "dropout": 0.10989547730377086, "lr": 0.0010, "weight_decay": 1.2628054800609227e-05},
        ],
        "cnn_bigru_attention": [
            {"conv_channels": 32, "hidden_size": 128, "dropout": 0.2583378288930537, "lr": 0.00042404992780476717, "weight_decay": 5.065117901452828e-05},
        ],
        "gas_specialized": [
            {"conv_channels": 160, "hidden_size": 320, "dropout": 0.1105, "lr": 0.001007, "weight_decay": 0.000987},
        ],
        "simple_lstm": [
            {"conv_channels": 32, "hidden_size": 50, "dropout": 0.2, "lr": 0.001, "weight_decay": 1e-5},
        ],
        "simple_gru": [
            {"conv_channels": 32, "hidden_size": 50, "dropout": 0.2, "lr": 0.001, "weight_decay": 1e-5},
        ],
        "simple_cnn": [
            {"conv_channels": 32, "hidden_size": 100, "dropout": 0.2, "lr": 0.001, "weight_decay": 1e-5},
        ],
        "bp": [
            {"conv_channels": 32, "hidden_size": 50, "dropout": 0.2, "lr": 0.001, "weight_decay": 1e-5},
        ],
        "cnn_lstm": [
            {"conv_channels": 32, "hidden_size": 50, "dropout": 0.2, "lr": 0.001, "weight_decay": 1e-5},
        ],
        "tcn": [
            {"conv_channels": 64, "hidden_size": 128, "dropout": 0.15, "lr": 0.001, "weight_decay": 1e-4},
        ],
        "tcn_bigru_attention": [
            {"conv_channels": 64, "hidden_size": 128, "dropout": 0.2, "lr": 0.0005, "weight_decay": 5e-5},
        ],
    }

    summary_rows: List[Dict[str, object]] = []
    per_target_frames: List[pd.DataFrame] = []
    per_group_frames: List[pd.DataFrame] = []
    best_configs: Dict[str, Dict[str, object]] = {}

    # 如果指定了模型类型，只训练该模型
    if args.model:
        if args.model not in search_space:
            print(f"Error: Model '{args.model}' not recognized. Available models: {list(search_space.keys())}")
            return 1

        model_name = args.model
        configs = search_space[model_name]
        best_val = float("inf")
        best_result = None
        best_config = None
        for idx, config in enumerate(configs):
            val_score, result = train_one_config(
                model_name=model_name,
                config=config,
                splits=splits,
                y_scaler=y_scaler,
                batch_size=args.batch_size,
                epochs=args.epochs,
                seed=args.seed + idx,
                out_dir=out_dir,
                device=device,
                num_workers=args.num_workers,
            )
            if result and val_score < best_val:
                best_val = val_score
                best_result = result
                best_config = config

        # 如果所有配置都失败了
        if best_result is None or best_config is None:
            print(f"Error: 模型 {model_name} 所有配置训练都失败")
            return 1
        metrics = best_result["metrics"]
        group_metrics = compute_group_metrics(
            per_target_metrics(splits["y_test"], best_result["pred_raw"], target_cols, model_name),
            model_name,
        )
        summary_rows.append(
            {
                "algorithm": model_name,
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "r2": metrics["r2"],
                "mape": metrics["mape"],
                "temp_mse": float(group_metrics.loc[group_metrics["group"] == "temp", "mse"].iloc[0]) if (group_metrics["group"] == "temp").any() else float("nan"),
                "gas_mse": float(group_metrics.loc[group_metrics["group"] == "gas", "mse"].iloc[0]) if (group_metrics["group"] == "gas").any() else float("nan"),
                "val_loss_scaled": best_val,
            }
        )
        per_target_frame = per_target_metrics(splits["y_test"], best_result["pred_raw"], target_cols, model_name)
        per_target_frames.append(per_target_frame)
        per_group_frames.append(group_metrics)
        frame = build_prediction_frame(splits["meta_test"], target_cols, splits["y_test"], best_result["pred_raw"])
        frame.to_csv(out_dir / f"predictions_{model_name}.csv", index=False, encoding="utf-8-sig")
        best_configs[model_name] = {"config": best_config, "val_loss_scaled": best_val}
    else:
        # 训练所有模型
        for model_name, configs in search_space.items():
            best_val = float("inf")
            best_result = None
            best_config = None
            for idx, config in enumerate(configs):
                val_score, result = train_one_config(
                    model_name=model_name,
                    config=config,
                    splits=splits,
                    y_scaler=y_scaler,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    seed=args.seed + idx,
                    out_dir=out_dir,
                    device=device,
                    num_workers=args.num_workers,
                )
                if result and val_score < best_val:
                    best_val = val_score
                    best_result = result
                    best_config = config

            # 如果所有配置都失败了，跳过这个模型
            if best_result is None or best_config is None:
                print(f"跳过模型 {model_name}: 所有配置训练都失败")
                continue

            metrics = best_result["metrics"]
            group_metrics = compute_group_metrics(
                per_target_metrics(splits["y_test"], best_result["pred_raw"], target_cols, model_name),
                model_name,
            )
            summary_rows.append(
                {
                    "algorithm": model_name,
                    "mse": metrics["mse"],
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    "r2": metrics["r2"],
                    "mape": metrics["mape"],
                    "temp_mse": float(group_metrics.loc[group_metrics["group"] == "temp", "mse"].iloc[0]) if (group_metrics["group"] == "temp").any() else float("nan"),
                    "gas_mse": float(group_metrics.loc[group_metrics["group"] == "gas", "mse"].iloc[0]) if (group_metrics["group"] == "gas").any() else float("nan"),
                    "val_loss_scaled": best_val,
                }
            )
            per_target_frame = per_target_metrics(splits["y_test"], best_result["pred_raw"], target_cols, model_name)
            per_target_frames.append(per_target_frame)
            per_group_frames.append(group_metrics)
            frame = build_prediction_frame(splits["meta_test"], target_cols, splits["y_test"], best_result["pred_raw"])
            frame.to_csv(out_dir / f"predictions_{model_name}.csv", index=False, encoding="utf-8-sig")
            best_configs[model_name] = {"config": best_config, "val_loss_scaled": best_val}

    summary = pd.DataFrame(summary_rows).sort_values("rmse").reset_index(drop=True)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    per_target = pd.concat(per_target_frames, ignore_index=True)
    per_target.to_csv(out_dir / "metrics_by_target.csv", index=False, encoding="utf-8-sig")
    per_group = pd.concat(per_group_frames, ignore_index=True)
    per_group.to_csv(out_dir / "metrics_by_group.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "data_file": str(data_path),
        "time_col": args.time_col,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "engineered_feature_count": int(feature_frame.shape[1]),
        "history_steps_before_t": args.history_steps,
        "input_steps_total": args.history_steps + 1,
        "forecast_horizon": args.forecast_horizon,
        "train_ratio": args.train_ratio,
        "val_ratio_within_train": args.val_ratio_within_train,
        "scaler_method": args.scaler,
        "device_requested": args.device,
        "device_used": device.type,
        "num_workers": args.num_workers,
        "best_configs": best_configs,
        "n_rows_after_clean": int(len(df)),
        "n_windows": int(len(windowed.x_seq)),
        "n_fit": int(len(splits["x_fit"])),
        "n_val": int(len(splits["x_val"])),
        "n_test": int(len(splits["x_test"])),
    }
    with (out_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print("Optimized proposal-aligned summary:")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
