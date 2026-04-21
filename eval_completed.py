import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import re
import numpy as np
import pandas as pd

log_path = r'C:\Users\29849\.cursor\projects\C-Users-29849-AppData-Local-Temp-699608ff-bf64-4c8f-9f82-10fe576fc4bb\terminals\919898.txt'

with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# 提取每个模型的最佳 val_loss
models_info = {}
for model_name in ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']:
    pattern = rf"{model_name}.*?improved.*?(0\.\d+)"
    matches = re.findall(pattern, content, re.IGNORECASE)
    if matches:
        best = min(float(m) for m in matches)
        models_info[model_name] = best
        print(f"  {model_name.upper()}: best val_loss = {best:.6f}")
    else:
        print(f"  {model_name.upper()}: not found in log")

print()
print("=" * 70)
print("  Reference target: val_loss ~ 0.675 (per-feature RMSE)")
print("  (val_loss = MSE in normalized space, reference 0.675 is in original scale)")
print("=" * 70)

# ============================================================
# 对已完成的3个模型跑评估
# ============================================================
base = r'E:\毕设\outputs\20260421_111406'
df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
feature_names = [c for c in df.columns if c != '时间']

# 从原始数据计算 std 和 mean（用于反归一化）
raw = df.iloc[:, 1:].values.astype(float)
df_mean = np.mean(raw, axis=0)
df_std = np.std(raw, axis=0)

completed_models = ['cnnlstm', 'cnn', 'bp']
sets = [('test', 'test'), ('train', 'train')]
ref_rmse = 0.675

print(f'\n  [Evaluation on completed models: {completed_models}]')
print(f'\n  {"Model":<10} {"Set":<7} {"MAE":>10} {"MSE":>12} {"RMSE":>10} {"R2":>10}')
print(f'  {"-"*62}')
print(f'  {"REF":<10} {"TGT":<7} {"1.190":>10} {"":<12} {ref_rmse:>10.4f} {"0.851":>10}')
print(f'  {"-"*62}')

for sname, _ in sets:
    true_df = pd.read_csv(os.path.join(base, 'data_predict', f'mesure_{sname}.csv'))
    true = true_df.iloc[:, 1:].values

    for m in completed_models:
        pred_path = os.path.join(base, 'data_predict', f'predt_{m}_{sname}.csv')
        if not os.path.exists(pred_path):
            print(f"  {m:<10} {sname:<7} {'NO DATA':>10}")
            continue
        pred_df = pd.read_csv(pred_path)
        pred = pred_df.iloc[:, 1:].values

        mae  = np.mean(np.abs(true - pred))
        mse  = np.mean((true - pred)**2)
        rmse = np.sqrt(mse)
        ss_res = np.sum((true - pred)**2)
        ss_tot = np.sum((true - true.mean())**2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)

        print(f'  {m:<10} {sname:<7} {mae:>10.4f} {mse:>12.4f} {rmse:>10.4f} {r2:>10.4f}')

print()
print("  [Per-feature RMSE — BEST model (CNN-LSTM) on TEST SET]")
print(f'  {"Feature":<12} {"Range":>14} {"RMSE":>10} {"MAE":>10} {"R2":>10}')
print(f'  {"-"*50}')

true_df = pd.read_csv(os.path.join(base, 'data_predict', 'mesure_test.csv'))
true = true_df.iloc[:, 1:].values
pred_df = pd.read_csv(os.path.join(base, 'data_predict', 'predt_cnnlstm_test.csv'))
pred = pred_df.iloc[:, 1:].values

feat_data = []
for i, fname in enumerate(feature_names):
    t = true[:, i]
    p = pred[:, i]
    rmse = np.sqrt(np.mean((t - p)**2))
    mae = np.mean(np.abs(t - p))
    ss_res = np.sum((t - p)**2)
    ss_tot = np.sum((t - t.mean())**2)
    r2 = 1 - ss_res / (ss_tot + 1e-12)
    feat_data.append((fname, t.min(), t.max(), rmse, mae, r2))

feat_data.sort(key=lambda x: x[3], reverse=True)
for fname, vmin, vmax, rmse, mae, r2 in feat_data:
    status = 'OK' if rmse <= ref_rmse else ('NEAR' if rmse <= ref_rmse * 2 else 'FAR')
    print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {rmse:>10.4f} {mae:>10.4f} {r2:>10.4f}  {status}')

print('\n')
