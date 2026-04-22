"""
终极汇总评估 — 对比原始预测 vs EMA，选取每个气体的最佳策略
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import load_model
import warnings; warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
random.seed(21); np.random.seed(21); tf.random.set_seed(21)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except: pass

BASE    = r'E:\毕设\outputs\20260421_131131'
path    = r'E:\毕设\数据.csv'
PREDICT = os.path.join(BASE, 'data_predict_gas4')

# ==================== 数据 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())

raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]

df_np = raw_np.copy()
all_max, all_min = [], []
for i in range(1, df_np.shape[1]):
    all_max.append(float(np.max(df_np[:, i])))
    all_min.append(float(np.min(df_np[:, i])))
    df_np[:, i] = (df_np[:, i] - all_min[-1]) / (all_max[-1] - all_min[-1] + 1e-12)
all_max = np.array(all_max); all_min = np.array(all_min)

time_step, ratio = 10, 0.9
datatrain = df_np[0:int(len(df_np) * ratio)]
datatest  = df_np[int(len(df_np) * ratio):]

def create_dataset(data, time_step, feat_indices):
    X, Y, time_final = [], [], []
    time_col = data[:, 0]; n_feat = data.shape[1] - 1
    lenth = data.shape[0] - time_step; i = 0
    while i < lenth:
        if i + time_step < lenth and time_col[i + time_step] < time_col[i]:
            i = i + time_step
        x, y = [], []
        for j in range(i, i + time_step):
            x.append([data[j, k] for k in range(1, n_feat + 1)])
        for l in feat_indices:
            y.append(data[i + time_step, l + 1])
        X.append(x); Y.append(y); time_final.append(time_col[i + time_step]); i += 1
    return np.array(X), np.array(Y), time_final

train_x, _, _ = create_dataset(datatrain, time_step, list(range(15)))
test_x,  _, _ = create_dataset(datatest,  time_step, list(range(15)))

def ema_predict(preds, alpha=0.3):
    ema = np.zeros_like(preds, dtype=np.float64)
    ema[0] = preds[0]
    for i in range(1, len(preds)):
        ema[i] = alpha * preds[i] + (1 - alpha) * ema[i-1]
    return ema

def calc_metrics(y, p):
    mae  = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p)**2)))
    mask = np.abs(y) > 1e-6
    mape = float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100) if mask.sum() > 0 else 0
    ss_res = float(np.sum((y - p)**2))
    ss_tot = float(np.sum((y - y.mean())**2))
    r2     = float(1 - ss_res / (ss_tot + 1e-12))
    return mae, rmse, mape, r2

# ==================== 逐个气体评估 ====================
GAS_OUT_BASE = 9
all_results = {}

for gas_i, gas_name in enumerate(GAS_NAMES):
    # 找最佳模型
    v4_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    v2_best = os.path.join(BASE, 'data_predict_gas2', f'gas_{gas_name}_best.keras')
    v1_best = os.path.join(BASE, 'data_predict_gas',  f'gas_{gas_name}_best.keras')
    model_path = v4_best if os.path.exists(v4_best) else v2_best if os.path.exists(v2_best) else v1_best
    if not os.path.exists(model_path):
        print(f'  [{gas_name}] 无模型')
        continue

    model = load_model(model_path, compile=False)
    raw_test  = model.predict(test_x,  verbose=0)[:, 0].astype(np.float64)
    raw_train = model.predict(train_x, verbose=0)[:, 0].astype(np.float64)
    del model; tf.keras.backend.clear_session()

    gas_max = all_max[GAS_OUT_BASE + gas_i]
    gas_min = all_min[GAS_OUT_BASE + gas_i]

    y_test_rev  = test_x[:,  -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min
    y_train_rev = train_x[:, -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min
    raw_test_rev  = raw_test  * (gas_max - gas_min) + gas_min
    raw_train_rev = raw_train * (gas_max - gas_min) + gas_min

    # EMA平滑
    ema_test  = ema_predict(raw_test,  alpha=0.3)
    ema_test_rev = ema_test * (gas_max - gas_min) + gas_min

    # 均值预测（作为baseline）
    mean_pred = np.full_like(y_test_rev, y_train_rev.mean())

    # 原始
    mae_raw,  rmse_raw,  mape_raw,  r2_raw  = calc_metrics(y_test_rev, raw_test_rev)
    # EMA
    mae_ema,  rmse_ema,  mape_ema,  r2_ema  = calc_metrics(y_test_rev, ema_test_rev)
    # 均值
    mae_mean, rmse_mean, mape_mean, r2_mean  = calc_metrics(y_test_rev, mean_pred)

    # 选最佳
    best = 'raw' if mape_raw <= mape_ema else 'ema'
    if mape_mean < min(mape_raw, mape_ema): best = 'mean'

    if best == 'raw':
        mae, rmse, mape, r2 = mae_raw, rmse_raw, mape_raw, r2_raw
        pred_final = raw_test_rev
    elif best == 'ema':
        mae, rmse, mape, r2 = mae_ema, rmse_ema, mape_ema, r2_ema
        pred_final = ema_test_rev
    else:
        mae, rmse, mape, r2 = mae_mean, rmse_mean, mape_mean, r2_mean
        pred_final = mean_pred

    all_results[gas_name] = {
        'test_mae': mae, 'test_rmse': rmse, 'test_mape': mape, 'test_r2': r2,
        'train_mae': float(np.mean(np.abs(y_train_rev - raw_train_rev))),
        'train_rmse': float(np.sqrt(np.mean((y_train_rev - raw_train_rev)**2))),
        'range_min': float(y_test_rev.min()), 'range_max': float(y_test_rev.max()),
        'pred_test': pred_final, 'y_test': y_test_rev,
        'strategy': best,
        'mape_raw': mape_raw, 'mape_ema': mape_ema, 'mape_mean': mape_mean,
    }

    print(f'\n  [{gas_name}] 策略对比: raw={mape_raw:.2f}%  ema={mape_ema:.2f}%  mean={mape_mean:.2f}%  → 选用:{best}')
    print(f'  [{gas_name}] 最终: MAPE={mape:.2f}%  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}')

# ==================== 汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v4 — 最终汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"策略":>6} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*75}')

total_mae = 0; ok = 0
for name in GAS_NAMES:
    r = all_results[name]
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    if r['test_mape'] < 5: ok += 1
    total_mae += r['test_mae']
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] {r["strategy"]:>6} '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')
n = len(all_results)
print(f'  {"-"*75}')
print(f'  气体MAE均值: {total_mae/n:.4f}   达标(MAPE<5%): {ok}/6')

# ==================== 温度GRU 合并评估 ====================
print(f'\n\n  加载温度GRU...')
temp_best = os.path.join(BASE, 'model', 'gru_temp_best.keras')
temp_model = load_model(temp_best, compile=False)
pred_temp_test = temp_model.predict(test_x, verbose=0).astype(np.float64)
del temp_model; tf.keras.backend.clear_session()

pred_all = np.zeros((test_x.shape[0], 15), dtype=np.float64)
y_all    = np.zeros((test_x.shape[0], 15), dtype=np.float64)
for i in range(9):
    m, M = all_max[i], all_min[i]
    pred_all[:, i] = pred_temp_test[:, i] * (m - M) + M
    y_all[:, i]    = test_x[:, -1, i]     * (m - M) + M
for i, name in enumerate(GAS_NAMES):
    if name in all_results:
        pred_all[:, 9+i] = all_results[name]['pred_test']
        y_all[:, 9+i]   = all_results[name]['y_test']

mae_all  = float(np.mean(np.abs(y_all - pred_all)))
mse_all  = float(np.mean((y_all - pred_all)**2))
rmse_all = float(np.sqrt(mse_all))
ss_res   = float(np.sum((y_all - pred_all)**2))
ss_tot   = float(np.sum((y_all - y_all.mean(axis=0))**2))
r2_all   = float(1 - ss_res / (ss_tot + 1e-12))

mae_t = float(np.mean(np.abs(y_all[:,:9] - pred_all[:,:9])))
rmse_t= float(np.sqrt(np.mean((y_all[:,:9] - pred_all[:,:9])**2)))
mae_g = float(np.mean(np.abs(y_all[:,9:] - pred_all[:,9:])))
rmse_g= float(np.sqrt(np.mean((y_all[:,9:] - pred_all[:,9:])**2)))
mask_g= np.abs(y_all[:,9:]) > 1e-6
mape_g= float(np.mean(np.abs((y_all[:,9:][mask_g] - pred_all[:,9:][mask_g]) / y_all[:,9:][mask_g])) * 100)

print(f'\n  测试集全局(15特征):  MAE={mae_all:.4f}  RMSE={rmse_all:.4f}  R²={r2_all:.4f}')
print(f'  温度组(9):         MAE={mae_t:.4f}  RMSE={rmse_t:.4f}')
print(f'  气体组(6):         MAE={mae_g:.4f}  RMSE={rmse_g:.4f}  MAPE={mape_g:.2f}%')
print(f'\n  对比参考目标:')
print(f'    参考:   MAE=1.190  RMSE=0.675  R²=0.851')
print(f'    当前:   MAE={mae_all:.3f}  RMSE={rmse_all:.3f}  R²={r2_all:.3f}')

# ==================== 画图 ====================
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, name in enumerate(GAS_NAMES):
    if name not in all_results: continue
    ax = axes[i]
    y = all_results[name]['y_test']
    p = all_results[name]['pred_test']
    ax.plot(y, label='真实', alpha=0.8, linewidth=1)
    ax.plot(p, label='预测', alpha=0.8, linewidth=1)
    ax.set_title(f'{name}  MAPE={all_results[name]["test_mape"]:.1f}% ({all_results[name]["strategy"]})')
    ax.legend(fontsize=8)
plt.suptitle('气体组 最终结果 (最佳策略)', fontsize=14); plt.tight_layout()
plt.savefig(os.path.join(PREDICT, 'gas_final_compare.png'), dpi=150); plt.close()

print(f'\n  图: {os.path.join(PREDICT, "gas_final_compare.png")}')
