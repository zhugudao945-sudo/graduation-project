#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超参数优化脚本
使用 Optuna 库进行贝叶斯优化
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import optuna
from optuna.trial import TrialState

# 导入项目中的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_proposal_optimized_models import (
    set_seed,
    load_dataframe,
    resolve_columns,
    clean_raw_dataframe,
    build_engineered_features,
    build_windows,
    split_windowed,
    fit_scalers,
    transform_sequence,
    transform_target_like,
    ForecastDataset,
    build_model,
    evaluate_scaled,
    compute_metrics
)

class OptunaHyperparameterOptimizer:
    """使用 Optuna 进行超参数优化"""

    def __init__(self, data_path, seed=42, scaler_method="robust"):
        self.data_path = data_path
        self.seed = seed
        self.scaler_method = scaler_method
        self.set_seed()

        # 加载和准备数据
        self.df = None
        self.feature_cols = None
        self.target_cols = None
        self.feature_frame = None
        self.windowed = None
        self.splits = None
        self.x_scaler = None
        self.y_scaler = None

        self.prepare_data()

        # 优化结果
        self.study = None

    def set_seed(self):
        """设置随机种子"""
        set_seed(self.seed)

    def prepare_data(self):
        """准备数据"""
        print("准备数据...")

        # 加载数据
        self.df = load_dataframe(Path(self.data_path), None)

        # 解析特征列和目标列
        self.feature_cols, self.target_cols = resolve_columns(
            self.df, None, None, None
        )

        # 数据清洗
        self.df = clean_raw_dataframe(
            self.df, list(set(self.feature_cols) | set(self.target_cols))
        )

        # 特征工程
        self.feature_frame = build_engineered_features(
            self.df, self.feature_cols
        )

        # 构建窗口
        self.windowed = build_windows(
            df=self.df,
            feature_frame=self.feature_frame,
            target_cols=self.target_cols,
            history_steps=10,
            forecast_horizon=1,
            time_col=None,
        )

        # 划分训练、验证和测试集
        self.splits = split_windowed(self.windowed, 0.8, 0.1)

        # 根据选择的scaler方法映射参数
        scaler_map = {
            "standard": (False, False, False),
            "robust": (True, False, False),
            "power": (False, True, False),
            "log_standard": (False, False, True),
        }
        use_robust, use_power_transform, use_log_transform = scaler_map[self.scaler_method]
        # 标准化
        self.x_scaler, self.y_scaler = fit_scalers(
            self.splits["x_fit"], self.splits["y_fit"],
            use_robust=use_robust,
            use_power_transform=use_power_transform,
            use_log_transform=use_log_transform
        )

        self.splits["x_fit"] = transform_sequence(self.splits["x_fit"], self.x_scaler)
        self.splits["x_val"] = transform_sequence(self.splits["x_val"], self.x_scaler)
        self.splits["x_test"] = transform_sequence(self.splits["x_test"], self.x_scaler)

        self.splits["base_fit_scaled"] = transform_target_like(
            self.splits["base_fit"], self.y_scaler
        )
        self.splits["base_val_scaled"] = transform_target_like(
            self.splits["base_val"], self.y_scaler
        )
        self.splits["base_test_scaled"] = transform_target_like(
            self.splits["base_test"], self.y_scaler
        )

        self.splits["y_fit_scaled"] = transform_target_like(
            self.splits["y_fit"], self.y_scaler
        )
        self.splits["y_val_scaled"] = transform_target_like(
            self.splits["y_val"], self.y_scaler
        )

        print(f"训练样本数: {len(self.splits['x_fit'])}")
        print(f"验证样本数: {len(self.splits['x_val'])}")
        print(f"测试样本数: {len(self.splits['x_test'])}")

        print(f"特征数: {self.splits['x_fit'].shape[-1]}")
        print(f"序列长度: {self.splits['x_fit'].shape[1]}")
        print(f"输出维度: {self.splits['y_fit'].shape[-1]}")

    def objective(self, trial, model_name):
        """优化目标函数"""
        # 建议超参数
        config = self.suggest_hyperparameters(trial, model_name)

        # 如果是gas_specialized且搜索了scaler_method，需要重新拟合scaler
        if model_name == "gas_specialized" and "scaler_method" in config:
            scaler_map = {
                "standard": (False, False, False),
                "robust": (True, False, False),
                "power": (False, True, False),
                "log_standard": (False, False, True),
            }
            use_robust, use_power_transform, use_log_transform = scaler_map[config["scaler_method"]]
            # 重新拟合scaler使用当前trial建议的预处理方法
            self.x_scaler, self.y_scaler = fit_scalers(
                self.splits["x_fit"], self.splits["y_fit"],
                use_robust=use_robust,
                use_power_transform=use_power_transform,
                use_log_transform=use_log_transform
            )
            # 重新转换所有数据
            self.splits["x_fit"] = transform_sequence(self.splits["x_fit_original"], self.x_scaler)
            self.splits["x_val"] = transform_sequence(self.splits["x_val_original"], self.x_scaler)
            self.splits["x_test"] = transform_sequence(self.splits["x_test_original"], self.x_scaler)
            self.splits["base_fit_scaled"] = transform_target_like(self.splits["base_fit"], self.y_scaler)
            self.splits["base_val_scaled"] = transform_target_like(self.splits["base_val"], self.y_scaler)
            self.splits["base_test_scaled"] = transform_target_like(self.splits["base_test"], self.y_scaler)
            self.splits["y_fit_scaled"] = transform_target_like(self.splits["y_fit"], self.y_scaler)
            self.splits["y_val_scaled"] = transform_target_like(self.splits["y_val"], self.y_scaler)

        # 保存原始未缩放的数据副本用于scaler搜索
        if not hasattr(self, 'splits_original_saved'):
            self.splits["x_fit_original"] = self.splits["x_fit"].copy()
            self.splits["x_val_original"] = self.splits["x_val"].copy()
            self.splits["x_test_original"] = self.splits["x_test"].copy()
            self.splits_original_saved = True

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 优化DataLoader以提高GPU利用率
        # 使用num_workers进行并行数据加载，pin_memory加速数据传输到GPU
        num_workers = 4 if torch.cuda.is_available() else 0
        pin_memory = torch.cuda.is_available()

        # 创建数据加载器
        train_loader = DataLoader(
            ForecastDataset(
                self.splits["x_fit"],
                self.splits["base_fit_scaled"],
                self.splits["y_fit_scaled"]
            ),
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        val_loader = DataLoader(
            ForecastDataset(
                self.splits["x_val"],
                self.splits["base_val_scaled"],
                self.splits["y_val_scaled"]
            ),
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        # 构建模型
        model = build_model(
            model_name,
            input_dim=self.splits["x_fit"].shape[-1],
            seq_len=self.splits["x_fit"].shape[1],
            output_dim=self.splits["y_fit"].shape[-1],
            conv_channels=config["conv_channels"],
            hidden_size=config["hidden_size"],
            dropout=config["dropout"],
        ).to(device)

        # 优化器和损失函数
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            weight_decay=config["weight_decay"]
        )

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6
        )

        criterion = nn.SmoothL1Loss(beta=0.5)

        # 训练
        best_val_loss = float("inf")
        patience = 18
        wait = 0

        for epoch in range(config["epochs"]):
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

            # 验证
            val_loss = evaluate_scaled(model, val_loader, criterion, device)
            scheduler.step(val_loss)

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

            # 报告中间结果
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: Validation Loss = {val_loss:.6f}")

        return best_val_loss

    def suggest_hyperparameters(self, trial, model_name):
        """建议超参数"""
        config = {}

        # 通用超参数
        config["batch_size"] = trial.suggest_categorical("batch_size", [32, 64, 128])
        config["epochs"] = trial.suggest_int("epochs", 100, 200, step=20)
        config["lr"] = trial.suggest_loguniform("lr", 1e-4, 1e-2)
        config["weight_decay"] = trial.suggest_loguniform("weight_decay", 1e-6, 1e-3)
        config["dropout"] = trial.suggest_uniform("dropout", 0.1, 0.4)

        # 根据模型类型建议特定超参数
        if model_name == "cnn":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64, 96, 128])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 64, 96, 128])
        elif model_name == "cnn_lstm_attention":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64, 96, 128])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [64, 128, 160, 256])
        elif model_name == "cnn_bigru_attention":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64, 96, 128])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [64, 128, 160, 256])
        elif model_name == "gas_specialized":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [64, 96, 128, 160])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [128, 160, 256, 320])
            # 对气体专用模型，同时搜索最优预处理方法
            config["scaler_method"] = trial.suggest_categorical("scaler_method", ["standard", "robust", "power", "log_standard"])
        elif model_name == "simple_lstm":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 50, 64])
        elif model_name == "simple_gru":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 50, 64])
        elif model_name == "simple_cnn":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [64, 100, 128])
        elif model_name == "bp":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 50, 64])
        elif model_name == "cnn_lstm":
            config["conv_channels"] = trial.suggest_categorical("conv_channels", [32, 64])
            config["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 50, 64])
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        return config

    def optimize(self, model_name, n_trials=50, timeout=None):
        """执行优化"""
        print(f"优化模型: {model_name}")
        print(f"尝试次数: {n_trials}")

        # 创建 study
        study_name = f"{model_name}_hyperparameter_optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.study = optuna.create_study(
            direction="minimize",
            study_name=study_name,
            storage=None,  # 使用内存存储
            load_if_exists=False
        )

        # 优化
        self.study.optimize(
            lambda trial: self.objective(trial, model_name),
            n_trials=n_trials,
            timeout=timeout
        )

        return self.study

    def print_summary(self):
        """打印优化结果摘要"""
        if self.study is None:
            print("未执行优化")
            return

        print("\n" + "=" * 50)
        print("优化结果摘要")
        print("=" * 50)

        # 统计信息
        pruned_trials = self.study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = self.study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

        print(f"尝试总数: {len(self.study.trials)}")
        print(f"完整尝试: {len(complete_trials)}")
        print(f"剪枝尝试: {len(pruned_trials)}")

        # 最佳参数
        trial = self.study.best_trial
        print(f"\n最佳验证损失: {trial.value:.6f}")
        print("\n最佳参数:")
        for key, value in trial.params.items():
            print(f"  {key}: {value}")

        return trial

    def save_results(self, output_dir):
        """保存优化结果"""
        if self.study is None:
            print("未执行优化")
            return

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存最佳参数
        best_trial = self.study.best_trial
        best_params = {
            "trial_number": best_trial.number,
            "value": best_trial.value,
            "params": best_trial.params,
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(output_dir / "best_params.json", "w") as f:
            json.dump(best_params, f, indent=2, ensure_ascii=False)

        # 保存所有尝试的结果
        trials_df = self.study.trials_dataframe()
        trials_df.to_csv(output_dir / "trials_summary.csv", index=False)

        print(f"优化结果已保存到: {output_dir}")

        return best_trial

    def evaluate_best_model(self):
        """评估最佳模型在测试集上的性能"""
        if self.study is None:
            print("未执行优化")
            return None

        best_trial = self.study.best_trial

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 重新训练最佳模型
        print("在整个训练集上重新训练最佳模型...")

        # 创建数据加载器（使用训练+验证集）
        all_train_x = np.concatenate([self.splits["x_fit"], self.splits["x_val"]])
        all_train_base = np.concatenate([self.splits["base_fit_scaled"], self.splits["base_val_scaled"]])
        all_train_y = np.concatenate([self.splits["y_fit_scaled"], self.splits["y_val_scaled"]])

        all_train_loader = DataLoader(
            ForecastDataset(all_train_x, all_train_base, all_train_y),
            batch_size=best_trial.params["batch_size"],
            shuffle=True,
        )

        val_loader = DataLoader(
            ForecastDataset(
                self.splits["x_val"],
                self.splits["base_val_scaled"],
                self.splits["y_val_scaled"]
            ),
            batch_size=best_trial.params["batch_size"],
            shuffle=False,
        )

        test_loader = DataLoader(
            ForecastDataset(
                self.splits["x_test"],
                self.splits["base_test_scaled"],
                self.splits["y_test_scaled"]
            ),
            batch_size=best_trial.params["batch_size"],
            shuffle=False,
        )

        # 构建最佳模型
        model = build_model(
            self.model_name,
            input_dim=self.splits["x_fit"].shape[-1],
            seq_len=self.splits["x_fit"].shape[1],
            output_dim=self.splits["y_fit"].shape[-1],
            conv_channels=best_trial.params["conv_channels"],
            hidden_size=best_trial.params["hidden_size"],
            dropout=best_trial.params["dropout"],
        ).to(device)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=best_trial.params["lr"],
            weight_decay=best_trial.params["weight_decay"]
        )

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=6
        )

        criterion = nn.SmoothL1Loss(beta=0.5)

        # 训练
        best_val_loss = float("inf")
        patience = 18
        wait = 0

        for epoch in range(best_trial.params["epochs"]):
            model.train()
            for x_seq, baseline_scaled, y_scaled in all_train_loader:
                x_seq = x_seq.to(device)
                baseline_scaled = baseline_scaled.to(device)
                y_scaled = y_scaled.to(device)

                optimizer.zero_grad()
                pred = model(x_seq, baseline_scaled)
                loss = criterion(pred, y_scaled)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # 验证
            val_loss = evaluate_scaled(model, val_loader, criterion, device)
            scheduler.step(val_loss)

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        # 在测试集上评估
        print("在测试集上评估最佳模型...")

        model.eval()
        test_preds = []
        test_labels = []

        with torch.no_grad():
            for x_seq, baseline_scaled, y_scaled in test_loader:
                x_seq = x_seq.to(device)
                baseline_scaled = baseline_scaled.to(device)
                y_scaled = y_scaled.to(device)

                pred = model(x_seq, baseline_scaled)
                test_preds.append(pred.cpu().numpy())
                test_labels.append(y_scaled.cpu().numpy())

        # 反向标准化
        test_preds = np.concatenate(test_preds, axis=0)
        test_labels = np.concatenate(test_labels, axis=0)

        # 转换回原始尺度
        test_preds_raw = self.y_scaler.inverse_transform(test_preds)
        test_labels_raw = self.y_scaler.inverse_transform(test_labels)

        # 计算指标
        metrics = compute_metrics(test_labels_raw, test_preds_raw)

        print("测试集性能:")
        print(metrics)

        return metrics

def main():
    parser = argparse.ArgumentParser(description="超参数优化脚本")
    parser.add_argument("--data", required=True, help="数据文件路径")
    parser.add_argument("--model", required=True, help="模型名称: cnn, cnn_lstm_attention, cnn_bigru_attention")
    parser.add_argument("--n-trials", type=int, default=50, help="优化尝试次数")
    parser.add_argument("--timeout", type=int, default=None, help="优化超时时间（秒）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", default="hyperparameter_optimization", help="输出目录")
    parser.add_argument("--scaler", default="standard", choices=["standard", "robust", "power", "log_standard"],
                        help="Scaler method: standard (StandardScaler), robust (RobustScaler), power (PowerTransformer), log_standard (log transform + StandardScaler)")

    args = parser.parse_args()

    # 初始化优化器
    optimizer = OptunaHyperparameterOptimizer(args.data, args.seed, args.scaler)

    # 执行优化
    study = optimizer.optimize(args.model, args.n_trials, args.timeout)

    # 打印摘要
    optimizer.print_summary()

    # 保存结果
    output_dir = Path(args.output_dir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    best_trial = optimizer.save_results(output_dir)

    print(f"优化完成！结果已保存到: {output_dir}")

if __name__ == "__main__":
    main()
