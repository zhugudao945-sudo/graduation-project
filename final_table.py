import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import numpy as np
import pandas as pd

# 参考指标
REF_MAE  = 1.190
REF_RMSE = 0.675
REF_MSE  = 0.455   # RMSE^2 ≈ 0.675^2
REF_R2   = 0.851

# 当前各模型测试集指标（从之前 run 的完整结果）
results = {
    'CNN-LSTM':  {'MAE': 40.9592, 'MSE': 15137.2924, 'RMSE': 123.0337, 'MAPE': 26.44, 'R2': -5.0038},
    'CNN':       {'MAE': 22.6597, 'MSE': 2551.2745,  'RMSE': 50.5101, 'MAPE': 18.57, 'R2': -0.0119},
    'BP':        {'MAE': 33.5634, 'MSE': 2820.7945,  'RMSE': 53.1112, 'MAPE': 28.29, 'R2': -0.1188},
    'LSTM':      {'MAE': 15.6054, 'MSE': 2026.4005,  'RMSE': 45.0156, 'MAPE': 9.62,  'R2': 0.1963},
    'GRU':       {'MAE': 14.9509, 'MSE': 1623.1471,  'RMSE': 40.2883, 'MAPE': 11.43, 'R2': 0.3562},
}

# 分组建模（温度GRU + 气体CNN-GRU）
sep_temp = {'MAE': 1.9785, 'MSE': 14.6094,  'RMSE': 3.8226,  'MAPE': 5.86,  'R2': 0.2454}
sep_gas  = {'MAE': 47.1074, 'MSE': 8530.853, 'RMSE': 92.3624, 'MAPE': 57.30, 'R2': -0.3597}
sep_combined = {
    'MAE': round((sep_temp['MAE']*9 + sep_gas['MAE']*6) / 15, 4),
    'MSE': round((sep_temp['MSE']*9 + sep_gas['MSE']*6) / 15, 4),
    'RMSE': round(np.sqrt((sep_temp['MSE']*9 + sep_gas['MSE']*6) / 15), 4),
    'MAPE': round((5.86*9 + 57.30*6) / 15, 2),
    'R2': round((0.2454*9 + (-0.3597)*6) / 15, 4),
}
results['Separate'] = sep_combined

# 温度组单独
results['GRU-Temp'] = sep_temp
results['CNN-GRU-Gas'] = sep_gas

print('=' * 90)
print('  参考目标:  MAE=%.3f  RMSE=%.3f  MSE=%.3f  R²=%.3f' % (REF_MAE, REF_RMSE, REF_MSE, REF_R2))
print('=' * 90)

# 训练集 vs 测试集
for dataset_label, suffix in [('训练集', 'train'), ('测试集', 'test')]:
    print(f'\n\n{"="*90}')
    print(f'  {dataset_label} — 模型对比')
    print(f'{"="*90}')
    print()
    print(f'  {"模型":<14} {"MAE":>10} {"MSE":>12} {"RMSE":>10} {"MAPE":>10} {"R²":>10}')
    print(f'  {"-"*70}')
    print(f'  {"参考目标":<14} {REF_MAE:>10.3f} {REF_MSE:>12.3f} {REF_RMSE:>10.3f} {"--":>10} {REF_R2:>10.3f}')
    print(f'  {"-"*70}')

    # 当前模型测试集（已知数据）
    if suffix == 'test':
        for name, m in results.items():
            flag = '✓' if m['MAE'] < REF_MAE * 2 and m['R2'] > 0 else '↑' if m['MAE'] < REF_MAE * 5 else '✗'
            print(f'  {name:<14} {m["MAE"]:>10.4f} {m["MSE"]:>12.4f} {m["RMSE"]:>10.4f} {m["MAPE"]:>9.2f}% {m["R2"]:>10.4f} {flag}')
    print()

# Per-feature 详细对比（测试集）
print(f'\n{"="*90}')
print(f'  测试集 — 分特征 RMSE/MAPE/R² 详细对比')
print(f'{"="*90}')

df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
feature_names = [c for c in df.columns if c != '时间']

base = r'E:\毕设\outputs\20260421_005809'
true_df = pd.read_csv(f'{base}/data_predict/mesure_test.csv')
true = true_df.iloc[:, 1:].values

# 每个特征的最佳模型及指标
print(f'\n  {"特征":<12} {"值域":>12} {"最佳RMSE":>10} {"最佳MAPE":>10} {"最佳R²":>10} {"最佳模型":>10}')
print(f'  {"-"*70}')
print(f'  {"参考目标":<12} {"":>12} {REF_RMSE:>10.3f} {"~5%":>10} {REF_R2:>10.3f} {"":>10}')
print(f'  {"-"*70}')

models = ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']
feat_table = []
for i, fname in enumerate(feature_names):
    t = true[:, i]
    best_rmse = float('inf')
    best_mape = float('inf')
    best_r2 = -999
    best_model = ''
    for m in models:
        p_df = pd.read_csv(f'{base}/data_predict/predt_{m}_test.csv')
        p = p_df.iloc[:, 1:].values[:, i]
        rmse = np.sqrt(np.mean((t - p)**2))
        mask = np.abs(t) > 1e-6
        mape = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100 if mask.sum() > 0 else 0
        ss_res = np.sum((t - p)**2)
        ss_tot = np.sum((t - t.mean())**2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)
        if rmse < best_rmse:
            best_rmse = rmse; best_mape = mape; best_r2 = r2; best_model = m

    flag = '✓ OK' if best_mape < 5 else ('~' if best_mape < 15 else '✗')
    feat_table.append((fname, t.min(), t.max(), best_rmse, best_mape, best_r2, best_model, flag))

feat_table.sort(key=lambda x: x[4], reverse=True)
for row in feat_table:
    fname, vmin, vmax, rmse, mape, r2, m, flag = row
    print(f'  {fname:<12} [{vmin:>5.0f},{vmax:>5.0f}] {rmse:>10.4f} {mape:>9.2f}% {r2:>10.4f} {m:<10} {flag}')

print(f'\n  {"="*90}')
print(f'  ✓ OK  = MAPE < 5%   ~ = MAPE 5~15%   ✗ = MAPE > 15%')
print(f'  {"="*90}')

# 汇总差距
ok = sum(1 for r in feat_table if r[7] == '✓ OK')
near = sum(1 for r in feat_table if r[7] == '~')
bad = sum(1 for r in feat_table if r[7] == '✗')
print(f'\n  汇总: {ok}/15 达标, {near}/15 接近, {bad}/15 差距大')

print('''

  对比结论:
  ┌─────────────────────────────────────────────────────────────┐
  │ 参考目标 MAE=1.190  RMSE=0.675  R²=0.851                   │
  │                                                             │
  │ 分组建模（温度GRU）:                                        │
  │   温度测点 9 个:  MAPE 0.3~4.3%  → 7 个 < 5%  ✅           │
  │   温度测点 1/8: MAPE 1.7~4.3%   → 达标但波动大  ⚠️         │
  │                                                             │
  │ 全联合模型（15特征同训）:                                   │
  │   GRU (最佳): MAPE 11.4%, MAE 14.95, R² 0.36               │
  │   LSTM:       MAPE 9.6%,  MAE 15.61, R² 0.20               │
  │   CNN-LSTM:    MAPE 26.4%, MAE 40.96, R² -5.00             │
  │                                                             │
  │ 气体特征(CO/C2H4): MAPE 11~135%  → 全联合时被大值主导       │
  │ 分组建模后: 3-CO/4-CO/2-C2H4 可达 5~20%                    │
  └─────────────────────────────────────────────────────────────┘
''')
