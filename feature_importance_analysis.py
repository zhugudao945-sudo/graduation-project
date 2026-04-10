#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征重要性分析脚本
用于分析煤自燃预测模型的特征重要性
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 颜色配置
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

def load_and_prepare_data():
    """加载和准备数据"""
    # 加载数据
    try:
        df = pd.read_csv('数据.csv', encoding='utf-8-sig')
        print(f"数据加载成功，共 {len(df)} 条记录")
    except UnicodeDecodeError:
        df = pd.read_csv('数据.csv', encoding='gb18030')
        print(f"数据加载成功，共 {len(df)} 条记录")

    # 查看数据结构
    print("\n数据基本信息:")
    print(df.info())

    print("\n数据描述性统计:")
    print(df.describe())

    return df

def analyze_feature_correlation(df):
    """分析特征相关性"""
    print("\n=== 特征相关性分析 ===")

    # 计算相关系数矩阵
    corr_matrix = df.corr()

    # 绘制热力图
    plt.figure(figsize=(15, 12))
    sns.heatmap(corr_matrix,
                annot=True,
                cmap='coolwarm',
                center=0,
                fmt='.2f',
                square=True)
    plt.title('特征相关性热力图')
    plt.tight_layout()
    plt.savefig('feature_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 找出相关性较高的特征对
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.8:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j],
                                       corr_matrix.iloc[i, j]))

    print("\n相关性 > 0.8 的特征对:")
    for pair in high_corr_pairs:
        print(f"{pair[0]} 与 {pair[1]}: {pair[2]:.2f}")

    return corr_matrix

def analyze_feature_importance_rf(df, target_col='温度测点1'):
    """使用随机森林分析特征重要性"""
    print(f"\n=== 使用随机森林分析特征重要性 (目标: {target_col}) ===")

    # 准备特征和目标变量
    X = df.drop([target_col], axis=1)
    y = df[target_col]

    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # 训练随机森林模型
    rf = RandomForestRegressor(n_estimators=500,
                              max_depth=10,
                              random_state=42,
                              n_jobs=-1)
    rf.fit(X_train, y_train)

    # 计算特征重要性
    importances = rf.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': importances
    }).sort_values('importance', ascending=False)

    # 可视化特征重要性
    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature',
                data=feature_importance.head(15),
                palette=colors)
    plt.title(f'随机森林特征重要性 (目标: {target_col})')
    plt.xlabel('重要性')
    plt.ylabel('特征')
    plt.tight_layout()
    plt.savefig(f'random_forest_feature_importance_{target_col}.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    print("\n前 10 个重要特征:")
    print(feature_importance.head(10))

    return feature_importance

def analyze_feature_importance_mi(df, target_col='温度测点1'):
    """使用互信息分析特征重要性"""
    print(f"\n=== 使用互信息分析特征重要性 (目标: {target_col}) ===")

    # 准备特征和目标变量
    X = df.drop([target_col], axis=1)
    y = df[target_col]

    # 计算互信息
    mi_scores = mutual_info_regression(X, y, random_state=42)
    mi_scores = pd.Series(mi_scores, name="MI Score", index=X.columns)
    mi_scores = mi_scores.sort_values(ascending=False)

    # 可视化互信息得分
    plt.figure(figsize=(12, 8))
    sns.barplot(x=mi_scores.head(15), y=mi_scores.head(15).index,
                palette=colors)
    plt.title(f'互信息特征重要性 (目标: {target_col})')
    plt.xlabel('互信息得分')
    plt.ylabel('特征')
    plt.tight_layout()
    plt.savefig(f'mutual_information_feature_importance_{target_col}.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    print("\n前 10 个重要特征:")
    print(mi_scores.head(10))

    return mi_scores

def analyze_feature_distributions(df):
    """分析特征分布"""
    print("\n=== 特征分布分析 ===")

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # 绘制直方图和箱线图
    n_cols = 3
    n_rows = len(numeric_cols) // n_cols + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        # 直方图
        axes[i].hist(df[col], bins=30, alpha=0.7, color=colors[i % len(colors)])
        axes[i].set_title(f'{col} 分布')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('频率')

    # 隐藏多余的子图
    for i in range(len(numeric_cols), len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_missing_values(df):
    """分析缺失值"""
    print("\n=== 缺失值分析 ===")

    missing_counts = df.isnull().sum()
    missing_percentages = (missing_counts / len(df)) * 100

    missing_info = pd.DataFrame({
        '缺失值数量': missing_counts,
        '缺失率 (%)': missing_percentages
    }).sort_values('缺失值数量', ascending=False)

    print("缺失值统计:")
    print(missing_info[missing_info['缺失值数量'] > 0])

    # 可视化缺失值
    if missing_counts.sum() > 0:
        plt.figure(figsize=(12, 6))
        sns.barplot(x=missing_percentages[missing_percentages > 0],
                    y=missing_percentages[missing_percentages > 0].index,
                    palette='Reds')
        plt.title('特征缺失率')
        plt.xlabel('缺失率 (%)')
        plt.ylabel('特征')
        plt.tight_layout()
        plt.savefig('missing_values_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    return missing_info

def analyze_time_features(df):
    """分析时间相关特征"""
    print("\n=== 时间特征分析 ===")

    if '时间' in df.columns:
        # 检查时间序列趋势
        plt.figure(figsize=(15, 8))

        # 绘制温度测点1的时间序列
        plt.plot(df['时间'], df['温度测点1'], 'b-', linewidth=1, alpha=0.8, label='温度测点1')
        plt.plot(df['时间'], df['温度测点2'], 'g-', linewidth=1, alpha=0.8, label='温度测点2')
        plt.plot(df['时间'], df['温度测点3'], 'r-', linewidth=1, alpha=0.8, label='温度测点3')

        plt.title('温度测点时间序列趋势')
        plt.xlabel('时间')
        plt.ylabel('温度')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('temperature_time_series.png', dpi=300, bbox_inches='tight')
        plt.show()

    # 计算各温度测点的统计特征
    temp_cols = [col for col in df.columns if '温度测点' in col]

    print("\n温度测点统计信息:")
    for col in temp_cols:
        print(f"\n{col}:")
        print(f"  平均值: {df[col].mean():.2f}")
        print(f"  标准差: {df[col].std():.2f}")
        print(f"  最小值: {df[col].min():.2f}")
        print(f"  最大值: {df[col].max():.2f}")
        print(f"  范围: {df[col].max() - df[col].min():.2f}")

def main():
    """主函数"""
    print("煤自燃预测模型特征重要性分析")
    print("=" * 50)

    # 1. 加载数据
    df = load_and_prepare_data()

    # 2. 缺失值分析
    analyze_missing_values(df)

    # 3. 特征分布分析
    analyze_feature_distributions(df)

    # 4. 特征相关性分析
    corr_matrix = analyze_feature_correlation(df)

    # 5. 时间特征分析
    analyze_time_features(df)

    # 6. 特征重要性分析（使用温度测点1作为目标）
    rf_importance = analyze_feature_importance_rf(df, '温度测点1')
    mi_importance = analyze_feature_importance_mi(df, '温度测点1')

    # 对比两种方法的重要特征
    print("\n=== 特征重要性方法对比 ===")

    # 合并两种方法的重要性
    comparison_df = pd.merge(rf_importance,
                           mi_importance.reset_index().rename(
                               columns={'index': 'feature', 'MI Score': 'mi_importance'}),
                           on='feature', how='inner')

    comparison_df['rank_rf'] = comparison_df['importance'].rank(ascending=False)
    comparison_df['rank_mi'] = comparison_df['mi_importance'].rank(ascending=False)
    comparison_df['avg_rank'] = (comparison_df['rank_rf'] + comparison_df['rank_mi']) / 2

    print("\n重要特征排名对比:")
    print(comparison_df.sort_values('avg_rank').head(10))

    # 保存分析结果
    comparison_df.to_csv('feature_importance_comparison.csv',
                       index=False, encoding='utf-8-sig')
    print("\n分析结果已保存到 feature_importance_comparison.csv")

    print("\n=== 分析完成 ===")
    print("请查看生成的可视化图表:")
    print("- feature_correlation_heatmap.png: 特征相关性热力图")
    print("- random_forest_feature_importance_温度测点1.png: 随机森林特征重要性")
    print("- mutual_information_feature_importance_温度测点1.png: 互信息特征重要性")
    print("- feature_distributions.png: 特征分布图")
    print("- temperature_time_series.png: 温度测点时间序列")
    if df.isnull().sum().sum() > 0:
        print("- missing_values_analysis.png: 缺失值分析")

if __name__ == "__main__":
    main()
