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

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    DataLoader = None
    Dataset = object

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    XGBRegressor = None

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train multiple forecasting algorithms on multivariate time series. "
            "Input uses the previous 10 samples plus current time t to predict t+1."
        )
    )
    parser.add_argument("--data", required=True, help="Path to CSV/XLSX data file.")
    parser.add_argument("--time-col", default=None, help="Optional time column used for sorting and reporting.")
    parser.add_argument(
        "--feature-cols",
        default=None,
        help="Comma-separated feature columns. Default: all numeric columns except time-col.",
    )
    parser.add_argument(
        "--target-cols",
        default=None,
        help="Comma-separated target columns to forecast. Default: same as feature-cols.",
    )
    parser.add_argument(
        "--history-steps",
        type=int,
        default=10,
        help="Number of samples before current t. Current t is included automatically.",
    )
    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=1,
        help="Forecast horizon. Default predicts t+1.",
    )
    parser.add_argument(
        "--sampling-stride",
        type=int,
        default=1,
        help="Keep every n-th row before building windows. Useful for changing the modeling time step.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Chronological train ratio. Default: 0.8.",
    )
    parser.add_argument(
        "--algorithms",
        default="all",
        help=(
            "Comma-separated algorithms or 'all'. "
            "Choices: linear,rf,extra_trees,gbrt,mlp,xgboost,lstm,gru"
        ),
    )
    parser.add_argument("--epochs", type=int, default=100, help="Epochs for LSTM/GRU.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for LSTM/GRU.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for LSTM/GRU.")
    parser.add_argument("--hidden-size", type=int, default=128, help="Hidden size for LSTM/GRU.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of recurrent layers for LSTM/GRU.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout for LSTM/GRU.")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for sklearn-based algorithms. Use 1 to disable multiprocessing.",
    )
    parser.add_argument(
        "--joblib-temp-dir",
        default=None,
        help="Optional writable temp directory for joblib multiprocessing files.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        default="forecast_outputs",
        help="Directory for metrics, predictions, and metadata.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def enable_cuda_optimizations() -> None:
    """启用PyTorch CUDA优化以提高GPU利用率和训练速度"""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        # 允许TF32精度计算（Ampere+架构GPU有显著加速）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # 启用cudnn自动调优，为当前硬件选择最优卷积算法
        torch.backends.cudnn.benchmark = True


def parse_csv_columns(value: str | None) -> List[str] | None:
    if not value:
        return None
    cols = [item.strip() for item in value.split(",") if item.strip()]
    return cols or None


def load_dataframe(path: Path, time_col: str | None, sampling_stride: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        csv_encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk", "mbcs"]
        last_error: Exception | None = None
        df = None
        for encoding in csv_encodings:
            try:
                df = pd.read_csv(path, encoding=encoding)
                break
            except (UnicodeDecodeError, LookupError) as exc:
                last_error = exc
        if df is None:
            raise ValueError(f"Failed to decode CSV with tried encodings: {csv_encodings}") from last_error
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError("Only CSV/XLSX/XLS files are supported.")

    if time_col:
        if time_col not in df.columns:
            raise ValueError(f"time-col '{time_col}' is not in the data columns.")
        df = df.sort_values(time_col, kind="stable").reset_index(drop=True)

    if sampling_stride < 1:
        raise ValueError("sampling-stride must be >= 1.")
    if sampling_stride > 1:
        df = df.iloc[::sampling_stride].reset_index(drop=True)

    return df


def resolve_columns(
    df: pd.DataFrame,
    time_col: str | None,
    feature_cols: List[str] | None,
    target_cols: List[str] | None,
) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if time_col in numeric_cols:
        numeric_cols.remove(time_col)

    if feature_cols is None and not numeric_cols:
        raise ValueError(
            "No numeric columns were detected automatically. "
            "Please clean the file or pass --feature-cols explicitly."
        )

    if feature_cols is None:
        feature_cols = list(numeric_cols)
    if target_cols is None:
        target_cols = list(feature_cols)

    missing_features = [col for col in feature_cols if col not in df.columns]
    missing_targets = [col for col in target_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Feature columns not found: {missing_features}")
    if missing_targets:
        raise ValueError(f"Target columns not found: {missing_targets}")

    return feature_cols, target_cols


def clean_numeric_data(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.loc[:, columns] = cleaned.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    cleaned.loc[:, columns] = cleaned.loc[:, columns].ffill().bfill()
    if cleaned.loc[:, columns].isna().any().any():
        nan_cols = cleaned.loc[:, columns].columns[cleaned.loc[:, columns].isna().any()].tolist()
        raise ValueError(f"Missing values remain after fill in columns: {nan_cols}")
    return cleaned


@dataclass
class WindowedData:
    x_seq: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


def build_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    history_steps: int,
    forecast_horizon: int,
    time_col: str | None,
) -> WindowedData:
    if history_steps < 1:
        raise ValueError("history-steps must be >= 1.")
    if forecast_horizon < 1:
        raise ValueError("forecast-horizon must be >= 1.")

    feature_values = df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    target_values = df.loc[:, target_cols].to_numpy(dtype=np.float32)

    sequences: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    records: List[Dict[str, object]] = []

    for t in range(history_steps, len(df) - forecast_horizon):
        start = t - history_steps
        end = t + 1
        sequences.append(feature_values[start:end])
        targets.append(target_values[t + forecast_horizon])

        record: Dict[str, object] = {
            "current_index_t": int(t),
            "target_index": int(t + forecast_horizon),
        }
        if time_col:
            record["current_time_t"] = df.loc[t, time_col]
            record["target_time"] = df.loc[t + forecast_horizon, time_col]
        records.append(record)

    if not sequences:
        raise ValueError(
            "No samples were created. Check whether the data length is larger than "
            "history-steps + forecast-horizon."
        )

    return WindowedData(
        x_seq=np.asarray(sequences, dtype=np.float32),
        y=np.asarray(targets, dtype=np.float32),
        meta=pd.DataFrame(records),
    )


def split_time_series(windowed: WindowedData, train_ratio: float) -> Dict[str, object]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train-ratio must be between 0 and 1.")

    n_samples = len(windowed.x_seq)
    split_idx = int(n_samples * train_ratio)
    split_idx = min(max(split_idx, 1), n_samples - 1)

    return {
        "x_train_seq": windowed.x_seq[:split_idx],
        "x_test_seq": windowed.x_seq[split_idx:],
        "y_train": windowed.y[:split_idx],
        "y_test": windowed.y[split_idx:],
        "meta_train": windowed.meta.iloc[:split_idx].reset_index(drop=True),
        "meta_test": windowed.meta.iloc[split_idx:].reset_index(drop=True),
    }


def fit_scalers(x_train_seq: np.ndarray, y_train: np.ndarray) -> Tuple[StandardScaler, StandardScaler]:
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_scaler.fit(x_train_seq.reshape(-1, x_train_seq.shape[-1]))
    y_scaler.fit(y_train)
    return x_scaler, y_scaler


def transform_sequence(x_seq: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    original_shape = x_seq.shape
    transformed = scaler.transform(x_seq.reshape(-1, original_shape[-1]))
    return transformed.reshape(original_shape).astype(np.float32)


def transform_targets(y: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(y).astype(np.float32)


def inverse_targets(y_scaled: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(y_scaled)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100.0)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_cols: Sequence[str],
) -> Tuple[Dict[str, float], pd.DataFrame]:
    overall = {
        "mse": float(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "mae": float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "rmse": float(math.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "mape": safe_mape(y_true.reshape(-1), y_pred.reshape(-1)),
    }

    rows: List[Dict[str, object]] = []
    for idx, col in enumerate(target_cols):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]
        rows.append(
            {
                "target": col,
                "mse": float(mean_squared_error(true_col, pred_col)),
                "mae": float(mean_absolute_error(true_col, pred_col)),
                "rmse": float(math.sqrt(mean_squared_error(true_col, pred_col))),
                "r2": float(r2_score(true_col, pred_col)),
                "mape": safe_mape(true_col, pred_col),
            }
        )
    return overall, pd.DataFrame(rows)


def classify_target_group(target_name: str) -> str:
    upper_name = str(target_name).upper()
    gas_tokens = ("CO", "C2H4", "CH4", "CO2", "H2", "O2")
    if any(token in upper_name for token in gas_tokens):
        return "gas"
    return "temp"


def compute_group_metrics(per_target: pd.DataFrame) -> pd.DataFrame:
    grouped = per_target.copy()
    grouped["group"] = grouped["target"].map(classify_target_group)
    summary = (
        grouped.groupby("group", as_index=False)[["mse", "mae", "rmse", "r2", "mape"]]
        .mean()
        .sort_values("group")
        .reset_index(drop=True)
    )
    counts = grouped.groupby("group").size().rename("target_count").reset_index()
    return summary.merge(counts, on="group", how="left")


def make_prediction_frame(meta_test: pd.DataFrame, target_cols: Sequence[str], y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    frame = meta_test.copy()
    for idx, col in enumerate(target_cols):
        frame[f"actual__{col}"] = y_true[:, idx]
        frame[f"pred__{col}"] = y_pred[:, idx]
        frame[f"error__{col}"] = y_pred[:, idx] - y_true[:, idx]
    return frame


def resolve_n_jobs(n_jobs: int) -> int:
    if n_jobs == 0:
        return 1
    return n_jobs


def is_access_denied_error(exc: Exception) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) == 5:
        return True
    text = str(exc).lower()
    return "winerror 5" in text or "access is denied" in text or "拒绝访问" in text


def build_sklearn_model(name: str, seed: int, n_jobs: int):
    worker_jobs = resolve_n_jobs(n_jobs)
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=worker_jobs)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=500, random_state=seed, n_jobs=worker_jobs)
    if name == "gbrt":
        base = GradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            n_estimators=300,
            random_state=seed,
        )
        return MultiOutputRegressor(base, n_jobs=worker_jobs)
    if name == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(256, 128),
            learning_rate_init=1e-3,
            max_iter=500,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.1,
            shuffle=False,
        )
    if name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("xgboost is not installed.")
        base = XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
        )
        return MultiOutputRegressor(base, n_jobs=worker_jobs)
    raise ValueError(f"Unknown algorithm: {name}")


def train_sklearn_algorithm(
    name: str,
    x_train_seq_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    x_test_seq_scaled: np.ndarray,
    y_scaler: StandardScaler,
    seed: int,
    n_jobs: int,
) -> np.ndarray:
    x_train_flat = x_train_seq_scaled.reshape(x_train_seq_scaled.shape[0], -1)
    x_test_flat = x_test_seq_scaled.reshape(x_test_seq_scaled.shape[0], -1)
    resolved_jobs = resolve_n_jobs(n_jobs)
    model = build_sklearn_model(name, seed, resolved_jobs)
    try:
        model.fit(x_train_flat, y_train_scaled)
        pred_scaled = model.predict(x_test_flat)
    except Exception as exc:
        if resolved_jobs != 1 and is_access_denied_error(exc):
            print(f"[{name}] Parallel training failed ({exc}); retrying with n_jobs=1.")
            model = build_sklearn_model(name, seed, 1)
            model.fit(x_train_flat, y_train_scaled)
            pred_scaled = model.predict(x_test_flat)
        else:
            raise
    if pred_scaled.ndim == 1:
        pred_scaled = pred_scaled.reshape(-1, 1)
    return inverse_targets(pred_scaled, y_scaler)


if TORCH_AVAILABLE:
    class SequenceDataset(Dataset):
        def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
            self.features = torch.as_tensor(features, dtype=torch.float32)
            self.targets = torch.as_tensor(targets, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.features.shape[0])

        def __getitem__(self, index: int):
            return self.features[index], self.targets[index]


    class RecurrentForecaster(nn.Module):
        def __init__(
            self,
            rnn_type: str,
            input_size: int,
            hidden_size: int,
            num_layers: int,
            dropout: float,
            output_size: int,
        ) -> None:
            super().__init__()
            rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
            self.rnn = rnn_cls(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, output_size),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            outputs, hidden = self.rnn(x)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            last_hidden = hidden[-1]
            return self.head(last_hidden)
else:
    class SequenceDataset:  # type: ignore[no-redef]
        pass


    class RecurrentForecaster:  # type: ignore[no-redef]
        pass


def train_torch_algorithm(
    name: str,
    x_train_seq_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    x_test_seq_scaled: np.ndarray,
    y_scaler: StandardScaler,
    args: argparse.Namespace,
) -> np.ndarray:
    if not TORCH_AVAILABLE:
        raise RuntimeError("torch is not installed.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_samples = x_train_seq_scaled.shape[0]
    val_size = max(1, int(n_samples * 0.1))
    if n_samples - val_size < 1:
        raise ValueError("Not enough training samples for torch validation split.")

    x_fit = x_train_seq_scaled[:-val_size]
    y_fit = y_train_scaled[:-val_size]
    x_val = x_train_seq_scaled[-val_size:]
    y_val = y_train_scaled[-val_size:]

    # 优化DataLoader以提高GPU利用率
    # 使用num_workers进行并行数据加载，pin_memory加速数据传输到GPU
    num_workers = 4 if (TORCH_AVAILABLE and torch.cuda.is_available()) else 0
    pin_memory = (TORCH_AVAILABLE and torch.cuda.is_available())
    prefetch_factor = 2 if num_workers > 0 else None

    train_loader = DataLoader(
        SequenceDataset(x_fit, y_fit),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=True if num_workers > 0 else False,
    )
    val_loader = DataLoader(
        SequenceDataset(x_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=True if num_workers > 0 else False,
    )

    model = RecurrentForecaster(
        rnn_type=name,
        input_size=x_train_seq_scaled.shape[-1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_size=y_train_scaled.shape[-1],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    # 混合精度训练加速
    scaler = torch.amp.GradScaler('cuda') if (TORCH_AVAILABLE and torch.cuda.is_available()) else None

    best_state = None
    best_val_loss = float("inf")
    patience = 12
    wait = 0

    for _ in range(args.epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    pred = model(batch_x)
                    loss = criterion(pred, batch_y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                pred = model(batch_x)
                val_losses.append(float(criterion(pred, batch_y).item()))

        mean_val_loss = float(np.mean(val_losses))
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    test_tensor = torch.as_tensor(x_test_seq_scaled, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred_scaled = model(test_tensor).cpu().numpy()

    return inverse_targets(pred_scaled, y_scaler)


def requested_algorithms(value: str) -> List[str]:
    available = ["linear", "rf", "extra_trees", "gbrt", "mlp", "xgboost", "lstm", "gru"]
    if value.strip().lower() == "all":
        return available

    selected = [item.strip().lower() for item in value.split(",") if item.strip()]
    invalid = [item for item in selected if item not in available]
    if invalid:
        raise ValueError(f"Unknown algorithms requested: {invalid}")
    return selected


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    enable_cuda_optimizations()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.joblib_temp_dir:
        joblib_temp = Path(args.joblib_temp_dir).expanduser()
        joblib_temp.mkdir(parents=True, exist_ok=True)
        os.environ["JOBLIB_TEMP_FOLDER"] = str(joblib_temp.resolve())

    data_path = Path(args.data)
    df = load_dataframe(data_path, args.time_col, args.sampling_stride)
    feature_cols, target_cols = resolve_columns(
        df,
        args.time_col,
        parse_csv_columns(args.feature_cols),
        parse_csv_columns(args.target_cols),
    )

    all_numeric_cols = sorted(set(feature_cols) | set(target_cols))
    df = clean_numeric_data(df, all_numeric_cols)

    windowed = build_windows(
        df=df,
        feature_cols=feature_cols,
        target_cols=target_cols,
        history_steps=args.history_steps,
        forecast_horizon=args.forecast_horizon,
        time_col=args.time_col,
    )
    splits = split_time_series(windowed, args.train_ratio)

    x_scaler, y_scaler = fit_scalers(splits["x_train_seq"], splits["y_train"])
    x_train_seq_scaled = transform_sequence(splits["x_train_seq"], x_scaler)
    x_test_seq_scaled = transform_sequence(splits["x_test_seq"], x_scaler)
    y_train_scaled = transform_targets(splits["y_train"], y_scaler)

    summary_rows: List[Dict[str, object]] = []
    per_target_frames: List[pd.DataFrame] = []
    per_group_frames: List[pd.DataFrame] = []
    skipped: List[Dict[str, str]] = []

    for algorithm in requested_algorithms(args.algorithms):
        try:
            if algorithm in {"lstm", "gru"}:
                predictions = train_torch_algorithm(
                    name=algorithm,
                    x_train_seq_scaled=x_train_seq_scaled,
                    y_train_scaled=y_train_scaled,
                    x_test_seq_scaled=x_test_seq_scaled,
                    y_scaler=y_scaler,
                    args=args,
                )
            else:
                predictions = train_sklearn_algorithm(
                    name=algorithm,
                    x_train_seq_scaled=x_train_seq_scaled,
                    y_train_scaled=y_train_scaled,
                    x_test_seq_scaled=x_test_seq_scaled,
                    y_scaler=y_scaler,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                )

            overall, by_target = compute_metrics(splits["y_test"], predictions, target_cols)
            by_group = compute_group_metrics(by_target)
            summary_rows.append(
                {
                    "algorithm": algorithm,
                    "mse": overall["mse"],
                    "mae": overall["mae"],
                    "rmse": overall["rmse"],
                    "r2": overall["r2"],
                    "mape": overall["mape"],
                    "temp_mse": float(by_group.loc[by_group["group"] == "temp", "mse"].iloc[0]) if (by_group["group"] == "temp").any() else float("nan"),
                    "gas_mse": float(by_group.loc[by_group["group"] == "gas", "mse"].iloc[0]) if (by_group["group"] == "gas").any() else float("nan"),
                    "train_samples": int(splits["x_train_seq"].shape[0]),
                    "test_samples": int(splits["x_test_seq"].shape[0]),
                    "input_steps": int(args.history_steps + 1),
                    "forecast_horizon": int(args.forecast_horizon),
                }
            )
            by_target.insert(0, "algorithm", algorithm)
            per_target_frames.append(by_target)
            by_group.insert(0, "algorithm", algorithm)
            per_group_frames.append(by_group)

            prediction_frame = make_prediction_frame(splits["meta_test"], target_cols, splits["y_test"], predictions)
            prediction_frame.to_csv(output_dir / f"predictions_{algorithm}.csv", index=False, encoding="utf-8-sig")
        except Exception as exc:
            skipped.append({"algorithm": algorithm, "reason": str(exc)})

    if summary_rows:
        summary = pd.DataFrame(summary_rows).sort_values("rmse").reset_index(drop=True)
        summary.to_csv(output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
        print("Summary metrics:")
        print(summary.to_string(index=False))
    else:
        print("No algorithm finished successfully.")

    if per_target_frames:
        per_target = pd.concat(per_target_frames, ignore_index=True)
        per_target.to_csv(output_dir / "metrics_by_target.csv", index=False, encoding="utf-8-sig")

    if per_group_frames:
        per_group = pd.concat(per_group_frames, ignore_index=True)
        per_group.to_csv(output_dir / "metrics_by_group.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "data_file": str(data_path),
        "time_col": args.time_col,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "history_steps_before_t": args.history_steps,
        "input_steps_total": args.history_steps + 1,
        "forecast_horizon": args.forecast_horizon,
        "sampling_stride": args.sampling_stride,
        "train_ratio": args.train_ratio,
        "algorithms_requested": requested_algorithms(args.algorithms),
        "n_jobs": args.n_jobs,
        "joblib_temp_dir": args.joblib_temp_dir,
        "skipped_algorithms": skipped,
        "n_rows_after_stride": int(len(df)),
        "n_windows": int(len(windowed.x_seq)),
        "n_train_windows": int(splits["x_train_seq"].shape[0]),
        "n_test_windows": int(splits["x_test_seq"].shape[0]),
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    if skipped:
        skipped_frame = pd.DataFrame(skipped)
        skipped_frame.to_csv(output_dir / "skipped_algorithms.csv", index=False, encoding="utf-8-sig")
        print("\nSkipped algorithms:")
        print(skipped_frame.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
