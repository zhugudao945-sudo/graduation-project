#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目结构分析脚本 - 检查项目文件完整性和结构合理性
"""

import os
from pathlib import Path

def check_project_structure():
    """检查项目结构是否合理"""
    project_root = Path(__file__).parent

    print("=== 项目结构分析 ===")
    print(f"项目根目录: {project_root}")

    # 检查核心文件是否存在
    core_files = [
        "数据.csv",
        "train_multisite_forecast.py",
        "train_proposal_optimized_models.py",
        "app.py",
        "visualize_forecast_results.py",
        "requirements.txt"
    ]

    for file in core_files:
        file_path = project_root / file
        if file_path.exists():
            print(f"OK: {file}")
        else:
            print(f"ERROR: {file}")

    print()

    # 检查输出目录
    output_dirs = [
        "forecast_outputs",
        "forecast_outputs_proposal_opt",
        "forecast_outputs_all",
        "forecast_outputs_all_stable"
    ]

    for dir_name in output_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            file_count = len(list(dir_path.glob('*')))
            print(f"OK: {dir_name} (包含 {file_count} 个文件)")
        else:
            print(f"ERROR: {dir_name}")

    print()

    # 检查模型配置文件
    config_files = [
        "窗口长度搜索分析图.png",
        "optimal_models_per_window.csv",
        "算法整体指标表.csv",
        "各窗口长度最优模型.csv"
    ]

    for file in config_files:
        file_path = project_root / file
        if file_path.exists():
            print(f"OK: {file}")
        else:
            print(f"ERROR: {file}")

    print()

    # 检查是否有测试数据
    if (project_root / "测试数据.csv").exists():
        print("OK: 测试数据已准备")
    else:
        print("ERROR: 测试数据未准备")

def check_requirements():
    """检查依赖是否满足"""
    required_modules = [
        "pandas",
        "numpy",
        "sklearn",
        "flask",
        "joblib"
    ]

    print("=== 依赖检查 ===")

    for module in required_modules:
        try:
            __import__(module)
            print(f"OK: {module}")
        except ImportError as e:
            print(f"ERROR: {module}: {e}")

def print_usage():
    """打印使用说明"""
    print("\n=== 使用说明 ===")
    print("1. 运行Flask应用: python app.py")
    print("2. 训练模型: python train_multisite_forecast.py --help")
    print("3. 查看结果: python visualize_forecast_results.py")
    print("4. 使用API: curl -X POST http://127.0.0.1:3001/predict -d '{\"features\": [1,2,3]}'")

if __name__ == "__main__":
    check_project_structure()
    check_requirements()
    print_usage()