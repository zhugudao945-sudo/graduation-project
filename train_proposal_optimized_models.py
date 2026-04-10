from __future__ import annotations

import argparse
import json
import math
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
from sklearn.preprocessing import StandardScaler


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
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", default="forecast_outputs_proposal_opt", help="Output directory")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    base = df.loc[:, feature_cols].copy()
    diff1 = base.diff().fillna(0.0).add_prefix("diff1__")
    roll_mean3 = base.rolling(window=3, min_periods=1).mean().add_prefix("mean3__")
    roll_std3 = base.rolling(window=3, min_periods=1).std().fillna(0.0).add_prefix("std3__")
    ema3 = base.ewm(span=3, adjust=False).mean().add_prefix("ema3__")
    smooth = base.rolling(window=3, min_periods=1).median().add_prefix("median3__")
    engineered = pd.concat([base, diff1, roll_mean3, roll_std3, ema3, smooth], axis=1)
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


def fit_scalers(x_fit: np.ndarray, y_fit: np.ndarray) -> Tuple[StandardScaler, StandardScaler]:
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_scaler.fit(x_fit.reshape(-1, x_fit.shape[-1]))
    y_scaler.fit(y_fit)
    return x_scaler, y_scaler


def transform_sequence(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    shape = x.shape
    out = scaler.transform(x.reshape(-1, shape[-1])).reshape(shape)
    return out.astype(np.float32)


def transform_target_like(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(x).astype(np.float32)


def inverse_targets(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(x)


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mse": float(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "rmse": float(math.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))),
        "mae": float(mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "mape": safe_mape(y_true.reshape(-1), y_pred.reshape(-1)),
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
            nn.Linear(conv_channels, conv_channels),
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
            nn.Linear(hidden_size, hidden_size),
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


def build_model(name: str, input_dim: int, seq_len: int, output_dim: int, conv_channels: int, hidden_size: int, dropout: float) -> nn.Module:
    if name == "cnn":
        return CNNOnlyResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, dropout=dropout)
    if name == "cnn_lstm_attention":
        return CNNLSTMAttentionResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
    if name == "cnn_bigru_attention":
        return CNNBiGRUAttentionResidual(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, conv_channels=conv_channels, hidden_size=hidden_size, dropout=dropout)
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

def train_one_config(
    model_name: str,
    config: Dict[str, float | int],
    splits: Dict[str, np.ndarray | pd.DataFrame],
    y_scaler: StandardScaler,
    batch_size: int,
    epochs: int,
    seed: int,
    out_dir: Path,
) -> Tuple[float, Dict[str, object]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        ForecastDataset(splits["x_fit"], splits["base_fit_scaled"], splits["y_fit_scaled"]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ForecastDataset(splits["x_val"], splits["base_val_scaled"], splits["y_val_scaled"]),
        batch_size=batch_size,
        shuffle=False,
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)
    criterion = nn.SmoothL1Loss(beta=0.5)

    best_state = None
    best_val = float("inf")
    patience = 18
    wait = 0

    for _ in range(epochs):
        model.train()
        for x_seq, baseline_scaled, y_scaled in train_loader:
            x_seq = x_seq.to(device)
            baseline_scaled = baseline_scaled.to(device)
            y_scaled = y_scaled.to(device)
            optimizer.zero_grad()
            pred = model(x_seq, baseline_scaled)
            loss = criterion(pred, y_scaled)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_loss = evaluate_scaled(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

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
    metrics = compute_metrics(splits["y_test"], pred_raw)
    result = {"metrics": metrics, "config": config, "pred_raw": pred_raw}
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
        rows.append(
            {
                "algorithm": model_name,
                "target": col,
                "mse": float(mean_squared_error(y_true[:, idx], y_pred[:, idx])),
                "rmse": float(math.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx]))),
                "mae": float(mean_absolute_error(y_true[:, idx], y_pred[:, idx])),
                "r2": float(r2_score(y_true[:, idx], y_pred[:, idx])),
                "mape": safe_mape(y_true[:, idx], y_pred[:, idx]),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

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

    x_scaler, y_scaler = fit_scalers(splits["x_fit"], splits["y_fit"])
    splits["x_fit"] = transform_sequence(splits["x_fit"], x_scaler)
    splits["x_val"] = transform_sequence(splits["x_val"], x_scaler)
    splits["x_test"] = transform_sequence(splits["x_test"], x_scaler)
    splits["base_fit_scaled"] = transform_target_like(splits["base_fit"], y_scaler)
    splits["base_val_scaled"] = transform_target_like(splits["base_val"], y_scaler)
    splits["base_test_scaled"] = transform_target_like(splits["base_test"], y_scaler)
    splits["y_fit_scaled"] = transform_target_like(splits["y_fit"], y_scaler)
    splits["y_val_scaled"] = transform_target_like(splits["y_val"], y_scaler)

    # 使用超参数优化的结果作为搜索空间
    search_space = {
        "cnn": [
            {"conv_channels": 128, "hidden_size": 128, "dropout": 0.20405363293872578, "lr": 0.0036132961727583885, "weight_decay": 0.0008808975614224908},
        ],
        "cnn_lstm_attention": [
            {"conv_channels": 96, "hidden_size": 256, "dropout": 0.10989547730377086, "lr": 0.0036215687701425855, "weight_decay": 1.2628054800609227e-05},
        ],
        "cnn_bigru_attention": [
            {"conv_channels": 32, "hidden_size": 128, "dropout": 0.2583378288930537, "lr": 0.00042404992780476717, "weight_decay": 5.065117901452828e-05},
        ],
    }

    summary_rows: List[Dict[str, object]] = []
    per_target_frames: List[pd.DataFrame] = []
    best_configs: Dict[str, Dict[str, object]] = {}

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
                out_dir=out_dir
            )
            if val_score < best_val:
                best_val = val_score
                best_result = result
                best_config = config

        assert best_result is not None and best_config is not None
        metrics = best_result["metrics"]
        summary_rows.append(
            {
                "algorithm": model_name,
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "r2": metrics["r2"],
                "mape": metrics["mape"],
                "val_loss_scaled": best_val,
            }
        )
        per_target_frames.append(per_target_metrics(splits["y_test"], best_result["pred_raw"], target_cols, model_name))
        frame = build_prediction_frame(splits["meta_test"], target_cols, splits["y_test"], best_result["pred_raw"])
        frame.to_csv(out_dir / f"predictions_{model_name}.csv", index=False, encoding="utf-8-sig")
        best_configs[model_name] = {"config": best_config, "val_loss_scaled": best_val}

    summary = pd.DataFrame(summary_rows).sort_values("rmse").reset_index(drop=True)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    per_target = pd.concat(per_target_frames, ignore_index=True)
    per_target.to_csv(out_dir / "metrics_by_target.csv", index=False, encoding="utf-8-sig")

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
