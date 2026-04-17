#!/usr/bin/env python3
"""
环境设置脚本
检查依赖、验证数据文件、创建输出目录
"""

import os
import sys
import argparse
from pathlib import Path

import pkgutil


def main():
    parser = argparse.ArgumentParser(description='Setup and validate environment')
    parser.add_argument('--check', action='store_true', help='Only check, do not create directories')
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    print(f"Project root: {project_root}")

    # 检查 Python 版本
    py_version = sys.version_info
    print(f"\nPython version: {py_version.major}.{py_version.minor}.{py_version.micro}")
    if py_version.major < 3 or (py_version.major == 3 and py_version.minor < 8):
        print("WARNING: Python 3.8+ is recommended")
    else:
        print("OK Python version")

    # 检查必需包
    required_packages = [
        'pandas',
        'numpy',
        'sklearn',
        'xgboost',
        'torch',
        'flask',
        'optuna',
        'matplotlib',
        'seaborn',
    ]

    print("\nChecking required packages:")
    missing = []
    for pkg in required_packages:
        if pkgutil.find_loader(pkg) is None:
            missing.append(pkg)
            print(f"  [MISSING] {pkg}")
        else:
            print(f"  [OK] {pkg}")

    if missing:
        print(f"\nMissing packages: {missing}")
        print(f"Install with: pip install {' '.join(missing)}")
    else:
        print("\nOK All required packages installed")

    # 检查数据文件
    data_file = project_root / "数据.csv"
    print(f"\nChecking data file: {data_file}")
    if data_file.exists():
        size_mb = data_file.stat().st_size / (1024 * 1024)
        print(f"OK Data file exists, {size_mb:.2f} MB")
    else:
        print(f"MISSING Data file not found at {data_file}")

    # 创建输出目录
    if not args.check:
        output_dirs = [
            project_root / "forecast_outputs_optimized",
            project_root / "forecast_outputs_optimized" / "models",
            project_root / "forecast_outputs_optimized" / "predictions",
            project_root / "forecast_outputs_optimized" / "figures",
            project_root / "forecast_outputs_optimized" / "logs",
        ]
        print("\nCreating output directories:")
        for directory in output_dirs:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"  Created {directory}")

    print("\nSetup complete!")

    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
