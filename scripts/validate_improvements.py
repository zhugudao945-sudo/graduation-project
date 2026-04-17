#!/usr/bin/env python3
"""
验证优化结果脚本
对比优化前后模型性能，生成对比报告
"""

import os
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.validation import calculate_metrics, compare_metrics


def load_predictions(file_path: str) -> tuple:
    """加载预测结果"""
    df = pd.read_csv(file_path)
    if 'actual' in df.columns and 'predicted' in df.columns:
        return df['actual'].values, df['predicted'].values
    else:
        raise ValueError("CSV must have 'actual' and 'predicted' columns")


def main():
    parser = argparse.ArgumentParser(description='Validate optimization improvements')
    parser.add_argument('--original', type=str, required=True, help='Original predictions CSV')
    parser.add_argument('--optimized', type=str, required=True, help='Optimized predictions CSV')
    parser.add_argument('--output', type=str, default='comparison_results.json', help='Output comparison file')
    args = parser.parse_args()

    # 加载预测
    print(f"Loading original predictions from {args.original}")
    y_true_original, y_pred_original = load_predictions(args.original)
    original_metrics = calculate_metrics(y_true_original, y_pred_original)

    print(f"Loading optimized predictions from {args.optimized}")
    y_true_optimized, y_pred_optimized = load_predictions(args.optimized)
    optimized_metrics = calculate_metrics(y_true_optimized, y_pred_optimized)

    # 对比
    comparison = compare_metrics(original_metrics, optimized_metrics)

    # 输出结果
    print("\n=== Performance Comparison ===")
    for metric, result in comparison.items():
        improved = "✓ IMPROVED" if result['improved'] else "✗ NOT improved"
        print(f"\n{metric.upper()}:")
        print(f"  Original:  {result['original']:.6f}")
        print(f"  Optimized: {result['optimized']:.6f}")
        print(f"  Improvement: {result['improvement_percent']:.2f}% {improved}")

    # 保存结果
    output_path = Path(args.output)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "original": original_metrics,
            "optimized": optimized_metrics,
            "comparison": comparison,
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
