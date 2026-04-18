#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气体浓度预处理方法对比实验
自动运行四种不同预处理方法，收集结果并生成对比表格
"""

import os
import sys
import subprocess
import json
import pandas as pd
from pathlib import Path

# 四种预处理方法配置
SCALER_METHODS = [
    "standard",
    "robust",
    "power",
    "log_standard",
]

# 输出基础目录
BASE_OUTPUT_DIR = "forecast_outputs_gas_specialized_optimized"

# 固定模型名称
MODEL_NAME = "gas_specialized"

# 数据文件
DATA_FILE = "数据.csv"

# 历史步数
HISTORY_STEPS = 10

def run_experiment(scaler_method: str) -> bool:
    """运行单个实验"""
    output_dir = f"{BASE_OUTPUT_DIR}/{scaler_method}"
    cmd = [
        sys.executable, "train_proposal_optimized_models.py",
        "--data", DATA_FILE,
        "--model", MODEL_NAME,
        "--history-steps", str(HISTORY_STEPS),
        "--scaler", scaler_method,
        "--output-dir", output_dir,
    ]

    print(f"\n{'='*60}")
    print(f"开始实验: scaler = {scaler_method}, 输出到 {output_dir}")
    print(f"命令: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n{'='*60}")
        print(f"实验完成: {scaler_method}")
        print(f"{'='*60}\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n{'='*60}")
        print(f"实验失败: {scaler_method}, 错误: {e}")
        print(f"{'='*60}\n")
        return False

def collect_results() -> pd.DataFrame:
    """收集所有实验结果"""
    results = []

    for scaler_method in SCALER_METHODS:
        metrics_file = Path(BASE_OUTPUT_DIR) / scaler_method / "metrics_summary.csv"
        metadata_file = Path(BASE_OUTPUT_DIR) / scaler_method / "run_metadata.json"
        per_target_file = Path(BASE_OUTPUT_DIR) / scaler_method / "metrics_by_target.csv"

        if not metrics_file.exists():
            print(f"警告: {metrics_file} 不存在，跳过 {scaler_method}")
            continue

        # 读取总体指标
        df_summary = pd.read_csv(metrics_file)
        if len(df_summary) == 0:
            print(f"警告: {metrics_file} 为空，跳过 {scaler_method}")
            continue

        row = df_summary.iloc[0].to_dict()
        row["scaler_method"] = scaler_method

        # 如果有按目标的指标文件，计算气体浓度列的平均指标
        if per_target_file.exists():
            df_per_target = pd.read_csv(per_target_file)
            # 筛选气体浓度列
            gas_rows = df_per_target[df_per_target["target"].str.contains("CO|C2H4", na=False)]
            if len(gas_rows) > 0:
                # 计算气体平均指标
                row["gas_avg_rmse"] = gas_rows["rmse"].mean()
                row["gas_avg_mae"] = gas_rows["mae"].mean()
                row["gas_avg_mape"] = gas_rows["mape"].mean()
                row["gas_avg_smape"] = gas_rows["smape"].mean()
                row["gas_avg_msle"] = gas_rows["msle"].mean()
                row["gas_avg_r2"] = gas_rows["r2"].mean()
                row["n_gas_targets"] = len(gas_rows)

        results.append(row)

    result_df = pd.DataFrame(results)
    # 按气体RMSE排序
    if "gas_avg_rmse" in result_df.columns:
        result_df = result_df.sort_values("gas_avg_rmse").reset_index(drop=True)

    return result_df

def main():
    """主函数"""
    print("气体浓度预处理方法对比实验")
    print(f"测试方法: {', '.join(SCALER_METHODS)}")
    print(f"模型: {MODEL_NAME}")
    print(f"数据: {DATA_FILE}")
    print(f"输出目录: {BASE_OUTPUT_DIR}")
    print()

    # 创建基础输出目录
    Path(BASE_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # 运行所有实验
    all_succeeded = True
    for scaler_method in SCALER_METHODS:
        success = run_experiment(scaler_method)
        if not success:
            all_succeeded = False

    # 收集结果
    print("\n收集所有实验结果...")
    result_df = collect_results()

    # 保存结果
    output_file = Path(BASE_OUTPUT_DIR) / "preprocessing_comparison.csv"
    result_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    print(f"\n对比结果已保存到: {output_file}")
    print("\n对比结果:")
    print("-" * 80)
    print(result_df.to_string(index=False))
    print("-" * 80)

    # 如果存在气体平均RMSE，输出最佳方法
    if "gas_avg_rmse" in result_df.columns and len(result_df) > 0:
        best_row = result_df.iloc[0]
        best_method = best_row["scaler_method"]
        best_rmse = best_row["gas_avg_rmse"]
        print(f"\n最佳预处理方法: {best_method} (气体平均RMSE = {best_rmse:.6f})")

    return 0

if __name__ == "__main__":
    sys.exit(main())
