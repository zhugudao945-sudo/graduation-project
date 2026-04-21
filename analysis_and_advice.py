import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

base = r'E:\毕设\outputs\20260421_005809'
df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
feature_names = [c for c in df.columns if c != '时间']

models = ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']

ref_rmse = 0.675
ref_mae  = 1.190
ref_r2   = 0.851

print('=' * 80)
print('  参考目标（单特征）: RMSE ~ 0.675  MAE ~ 1.190  R2 ~ 0.851')
print('=' * 80)

for sname, suffix in [('test', 'test'), ('train', 'train')]:
    true_df = pd.read_csv(os.path.join(base, 'data_predict', f'mesure_{sname}.csv'))
    true = true_df.iloc[:, 1:].values

    temp_idx = [i for i, n in enumerate(feature_names) if '温度' in n]
    gas_idx  = [i for i, n in enumerate(feature_names) if 'CO' in n or 'C2H4' in n]

    print(f'\n{"="*80}')
    print(f'  【{sname.upper()} SET — 分组对比】')
    print(f'{"="*80}')

    print(f'\n  {"Model":<10} {"Group":<10} {"MAE":>10} {"MSE":>12} {"RMSE":>10} {"MAPE":>10} {"R2":>10}')
    print(f'  {"-"*72}')
    print(f'  {"REF":<10} {"TARGET":<10} {ref_mae:>10.4f} {"":<12} {ref_rmse:>10.4f} {"":>10} {ref_r2:>10.4f}')
    print(f'  {"-"*72}')

    for m in models:
        pred_df = pd.read_csv(os.path.join(base, 'data_predict', f'predt_{m}_{sname}.csv'))
        pred = pred_df.iloc[:, 1:].values
        for group_name, idx in [('Temperature', temp_idx), ('Gas', gas_idx)]:
            t = true[:, idx]
            p = pred[:, idx]
            mae  = np.mean(np.abs(t - p))
            mse  = np.mean((t - p)**2)
            rmse = np.sqrt(mse)
            mask = np.abs(t) > 1e-6
            mape = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100 if mask.sum() > 0 else np.nan
            ss_res = np.sum((t - p)**2)
            ss_tot = np.sum((t - t.mean())**2)
            r2 = 1 - ss_res / (ss_tot + 1e-12)
            print(f'  {m:<10} {group_name:<10} {mae:>10.4f} {mse:>12.4f} {rmse:>10.4f} {mape:>9.2f}% {r2:>10.4f}')

    print(f'\n  [Per-feature best RMSE — TEST SET]')
    if sname == 'test':
        print(f'  {"Feature":<12} {"Range":>14} {"Best RMSE":>12} {"Model":<10} {"Status":>10}')
        print(f'  {"-"*60}')
        feat_data = []
        for i, fname in enumerate(feature_names):
            t = true[:, i]
            best_rmse = float('inf')
            best_model = ''
            for m in models:
                pred_df = pd.read_csv(os.path.join(base, 'data_predict', f'predt_{m}_{sname}.csv'))
                p = pred_df.iloc[:, 1:].values[:, i]
                rmse = np.sqrt(np.mean((t - p)**2))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = m
            vs_ref = 'OK' if best_rmse <= ref_rmse else ('NEAR' if best_rmse <= ref_rmse * 2 else 'FAR')
            feat_data.append((fname, t.min(), t.max(), best_rmse, best_model, vs_ref))

        feat_data.sort(key=lambda x: x[3], reverse=True)
        for fname, vmin, vmax, brmse, bmodel, vs_ref in feat_data:
            print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {brmse:>12.4f} {bmodel:<10} {vs_ref:>10}')

print('''
================================================================================
  KEY FINDINGS & OPTIMIZATION ROADMAP
================================================================================

  [Root Cause Analysis]
  - Temperature features (9): RMSE mostly 0.1~8, some already meet target
  - Gas features (6): CO/C2H4 range 0~2875, RMSE 8~150, dragging down overall
  - 1-CO has NEGATIVE R2 -> model worse than simple mean prediction

  [Optimization Priority Order]

  [1] Feature-group Separate Models (HIGHEST IMPACT)
      Train temp(9) and gas(6) separately
      Use smaller model for temp, larger for gas
      -> Prevents large-value features from dominating gradients

  [2] Increase Training Epochs (Quick Win)
      GRU/LSTM still decreasing at Epoch 600+, set to 3000+
      EarlyStopping patience=50 is too tight, use 100~200
      -> val_loss still improving when training stops

  [3] Log Transform for Gas Features (Medium Impact)
      np.log1p(y) before training, np.expm1(pred) after
      -> Compresses dynamic range of 1-CO (0~2875)

  [4] Loss Weighting (Quick Win)
      Give temp features 5x weight in MSE loss
      -> Prioritize temp accuracy (already close to target)

  [5] Per-feature Weighted Loss (Medium Impact)
      weight_i = 1 / (feature_std_i)
      -> Each feature contributes equally regardless of scale

  [6] Data Augmentation (if more data available)
      Interpolate between trajectory segments
      -> More training samples for rare high-concentration events

  RECOMMENDED QUICK APPROACH:
  Run a new training with: Epochs=3000, patience=200, and log-transform gas features.
  This alone should cut RMSE by 30~50%.
''')
