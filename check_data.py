import pandas as pd
import numpy as np

df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
print('=== 数据基本信息 ===')
print(f'形状: {df.shape}')
print(f'列名: {list(df.columns)}')
print(f'\n前5行:\n{df.head()}')
print(f'\n统计描述:\n{df.describe()}')
print(f'\n各列数值范围（原始数据）:')
for col in df.columns:
    vals = df[col].dropna()
    print(f'  {col}: min={vals.min():.6f}, max={vals.max():.6f}, mean={vals.mean():.6f}')

# 用单列数据（特征1）来反推，如果用参考图指标，需要什么量级
# 参考: RMSE≈0.675, MAE≈1.190, R2≈0.851
# 均方根误差 ≈ sqrt(MSE) → MSE ≈ 0.455
# 按均方误差=0.455，预测值量级应该在1左右
print(f'\n当前数据的量级:')
vals = df.iloc[:, 1].dropna().values  # 特征1
print(f'  特征1 min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}')
print(f'  特征1 std={vals.std():.4f}')
