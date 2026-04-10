
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
data = pd.read_csv('窗口长度搜索结果.csv')

# 按窗口长度分组
window_groups = data.groupby('窗口长度')

# 创建图表
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 12))

# 绘制RMSE随窗口长度变化图
for name, group in window_groups:
    sns.lineplot(x='窗口长度', y='RMSE', hue='算法', data=group, marker='o', ax=axes[0][0])
    axes[0][0].set_title('不同算法在不同窗口长度下的RMSE')
    axes[0][0].set_xlabel('窗口长度')
    axes[0][0].set_ylabel('RMSE')

# 绘制R²随窗口长度变化图
for name, group in window_groups:
    sns.lineplot(x='窗口长度', y='R²', hue='算法', data=group, marker='o', ax=axes[0][1])
    axes[0][1].set_title('不同算法在不同窗口长度下的R²')
    axes[0][1].set_xlabel('窗口长度')
    axes[0][1].set_ylabel('R²')

# 绘制MAE随窗口长度变化图
for name, group in window_groups:
    sns.lineplot(x='窗口长度', y='MAE', hue='算法', data=group, marker='o', ax=axes[1][0])
    axes[1][0].set_title('不同算法在不同窗口长度下的MAE')
    axes[1][0].set_xlabel('窗口长度')
    axes[1][0].set_ylabel('MAE')

# 绘制MAPE随窗口长度变化图
for name, group in window_groups:
    sns.lineplot(x='窗口长度', y='MAPE', hue='算法', data=group, marker='o', ax=axes[1][1])
    axes[1][1].set_title('不同算法在不同窗口长度下的MAPE')
    axes[1][1].set_xlabel('窗口长度')
    axes[1][1].set_ylabel('MAPE')

plt.tight_layout()
plt.savefig('窗口长度搜索分析图.png', dpi=300, bbox_inches='tight')
plt.show()

# 计算各窗口长度下的最优模型
optimal_models = []
for window, group in window_groups:
    optimal = group.sort_values('RMSE').iloc[0]
    optimal_models.append(optimal)

optimal_models = pd.DataFrame(optimal_models)
optimal_models.to_csv('各窗口长度最优模型.csv', index=False)
print('各窗口长度最优模型：')
print(optimal_models)
