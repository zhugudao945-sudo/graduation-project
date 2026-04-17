"""
验证工具
验证数据、模型、指标对比
"""

import os
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def validate_data(file_path: str) -> Tuple[bool, List[str]]:
    """验证数据文件是否有效"""
    issues = []
    if not os.path.exists(file_path):
        issues.append(f"File not found: {file_path}")
        return False, issues

    if file_path.endswith('.csv'):
        try:
            df = pd.read_csv(file_path)
            if df.empty:
                issues.append("Data file is empty")
            if df.isnull().all().any():
                issues.append("One or more columns have all null values")
            if df.shape[0] < 10:
                issues.append(f"Very few rows: {df.shape[0]}")
        except Exception as e:
            issues.append(f"Failed to read CSV: {e}")
            return False, issues

    elif file_path.endswith(('.xlsx', '.xls')):
        try:
            df = pd.read_excel(file_path)
            if df.empty:
                issues.append("Data file is empty")
        except Exception as e:
            issues.append(f"Failed to read Excel: {e}")
            return False, issues

    return len(issues) == 0, issues


def validate_model_file(file_path: str) -> Tuple[bool, List[str]]:
    """验证模型文件是否有效"""
    issues = []
    if not os.path.exists(file_path):
        issues.append(f"Model file not found: {file_path}")
        return False, issues

    # 检查文件大小
    size = os.path.getsize(file_path)
    if size == 0:
        issues.append("Model file is empty")

    return len(issues) == 0, issues


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算评估指标"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # 计算 MAPE (mean absolute percentage error)，处理零值
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
    }


def compare_metrics(original_metrics: Dict[str, float],
                   optimized_metrics: Dict[str, float]) -> Dict[str, Any]:
    """对比优化前后指标，计算改进百分比"""
    comparison = {}
    for metric in original_metrics:
        if metric not in optimized_metrics:
            continue
        orig = original_metrics[metric]
        opt = optimized_metrics[metric]

        if metric in ["rmse", "mae", "mape"]:
            # 越小越好
            improvement = (orig - opt) / orig * 100
            comparison[metric] = {
                "original": orig,
                "optimized": opt,
                "improvement_percent": improvement,
                "improved": improvement > 0,
            }
        elif metric == "r2":
            # 越大越好
            improvement = (opt - orig) / orig * 100 if orig != 0 else (opt - orig) * 100
            comparison[metric] = {
                "original": orig,
                "optimized": opt,
                "improvement_percent": improvement,
                "improved": improvement > 0,
            }

    return comparison


def cross_validation_scores(model, X, y, cv=5, random_state=42) -> Dict[str, float]:
    """交叉验证计算平均分数"""
    from sklearn.model_selection import KFold
    import numpy as np

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    rmse_scores = []
    r2_scores = []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        metrics = calculate_metrics(y_val, y_pred)
        rmse_scores.append(metrics["rmse"])
        r2_scores.append(metrics["r2"])

    return {
        "mean_rmse": np.mean(rmse_scores),
        "std_rmse": np.std(rmse_scores),
        "mean_r2": np.mean(r2_scores),
        "std_r2": np.std(r2_scores),
    }


def check_random_seed_consistency(model_builder, X_train, y_train,
                                  X_test, y_test, n_runs=3) -> float:
    """检查固定随机种子是否结果一致（用于可重复性验证）"""
    metrics_list = []
    for i in range(n_runs):
        model = model_builder()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        metrics_list.append(metrics["rmse"])

    # 计算标准差，越小越一致
    return np.std(metrics_list)
