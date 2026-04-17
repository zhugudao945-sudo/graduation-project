"""
模型优化工具
超参数优化、架构搜索、集成学习
"""

import os
import json
from typing import Dict, List, Tuple, Optional, Any, Callable
from pathlib import Path
import time
import logging

import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

import optuna


logger = logging.getLogger(__name__)


class ModelOptimizer:
    """模型优化器 - 使用 Optuna 进行贝叶斯超参数优化"""

    def __init__(self, X_train, y_train, X_val, y_val,
                 model_builder: Callable, study_name: str = "optimization",
                 storage: Optional[str] = None,
                 direction: str = "minimize"):
        """
        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征
            y_val: 验证目标
            model_builder: 函数，接收参数 dict 返回模型
            study_name: 研究名称
            storage: Optuna 存储 URL
            direction: 优化方向 ('minimize' 或 'maximize')
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.model_builder = model_builder
        self.study_name = study_name
        self.storage = storage
        self.direction = direction
        self.study = None

    def objective(self, trial: optuna.Trial) -> float:
        """Optuna 目标函数"""
        # 让 trial 建议超参数
        params = self.suggest_params(trial)

        # 构建模型
        model = self.model_builder(params)

        # 训练
        model.fit(self.X_train, self.y_train)

        # 预测验证集
        y_pred = model.predict(self.X_val)

        # 计算指标
        rmse = np.sqrt(mean_squared_error(self.y_val, y_pred))

        return rmse

    def suggest_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """子类重写这个方法来定义参数搜索空间"""
        raise NotImplementedError("Subclasses must implement suggest_params")

    def optimize(self, n_trials: int = 50, timeout: Optional[int] = None) -> Dict[str, Any]:
        """运行优化"""
        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            direction=self.direction,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        start_time = time.time()
        self.study.optimize(self.objective, n_trials=n_trials, timeout=timeout)
        elapsed = time.time() - start_time

        logger.info(f"Optimization finished in {elapsed:.2f}s")
        logger.info(f"Best value: {self.study.best_value:.4f}")
        logger.info(f"Best parameters: {self.study.best_params}")

        return {
            "best_value": self.study.best_value,
            "best_params": self.study.best_params,
            "elapsed_seconds": elapsed,
            "n_trials": n_trials,
        }

    def get_best_model(self):
        """使用最佳参数构建模型"""
        if self.study is None:
            raise ValueError("Optimization not run yet")
        return self.model_builder(self.study.best_params)

    def save_results(self, output_path: str) -> None:
        """保存优化结果"""
        if self.study is None:
            raise ValueError("Optimization not run yet")

        results = {
            "best_value": self.study.best_value,
            "best_params": self.study.best_params,
            "direction": self.direction,
            "n_trials": len(self.study.trials),
            "trials": [
                {
                    "number": t.number,
                    "value": t.value,
                    "params": t.params,
                    "state": t.state.name,
                }
                for t in self.study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ],
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to {output_path}")


class DeepLearningOptimizer(ModelOptimizer):
    """深度学习模型优化（PyTorch）"""

    def __init__(self, *args, device: str = "cpu", **kwargs):
        super().__init__(*args, **kwargs)
        self.device = device

    def suggest_architecture_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """建议网络架构参数

        常见超参数：
        - 学习率: trial.suggest_float('lr', 1e-5, 1e-1, log=True)
        - 隐藏层大小: trial.suggest_int('hidden_size', 32, 512, step=32)
        - dropout: trial.suggest_float('dropout', 0.1, 0.5)
        - 层数: trial.suggest_int('n_layers', 1, 5)
        - 权重衰减: trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        """
        raise NotImplementedError("Subclasses must implement")


def evaluate_model(model, X, y) -> Dict[str, float]:
    """评估模型返回多个指标"""
    y_pred = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    # 计算 MAPE (mean absolute percentage error)
    mape = np.mean(np.abs((y - y_pred) / y)) * 100

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
    }


def compare_models(original_metrics: Dict[str, float],
                   optimized_metrics: Dict[str, float]) -> Dict[str, Any]:
    """比较优化前后的性能"""
    comparison = {}
    for metric in original_metrics:
        if metric in ["rmse", "mae", "mape"]:
            # 越小越好
            improvement = (original_metrics[metric] - optimized_metrics[metric]) / original_metrics[metric] * 100
            comparison[metric] = {
                "original": original_metrics[metric],
                "optimized": optimized_metrics[metric],
                "improvement_percent": improvement,
                "improved": improvement > 0,
            }
        elif metric == "r2":
            # 越大越好
            improvement = (optimized_metrics[metric] - original_metrics[metric]) / original_metrics[metric] * 100
            comparison[metric] = {
                "original": original_metrics[metric],
                "optimized": optimized_metrics[metric],
                "improvement_percent": improvement,
                "improved": improvement > 0,
            }

    return comparison


def create_ensemble(predictions: List[np.ndarray],
                    weights: Optional[List[float]] = None) -> np.ndarray:
    """创建集成预测（加权平均）"""
    if weights is None:
        # 简单平均
        return np.mean(predictions, axis=0)
    else:
        # 加权平均
        weights = np.array(weights).reshape(-1, 1)
        return np.average(predictions, axis=0, weights=weights)
