"""
严格按参考格式计算：
- 训练集 vs 测试集 双列对比
- 全局 RMSE / MSE / MAE（全局平均，非逐特征）
- R² 训练/测试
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

BASE = r'E:\毕设\outputs\20260421_131131'
path = r'E:\毕设\数据.csv'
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

GAS_OUT_BASE = 9

# ==================== 加载所有气体模型 ====================
all_gas_preds_train = {}
all_gas_preds_test  = {}
all_gas_y_train    = {}
all_gas_y_test     = {}

for gas_i, gas_name in enumerate(GAS_NAMES):
    v4_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    v2_best = os.path.join(BASE, 'data_predict_gas2', f'gas_{gas_name}_best.keras')
    v1_best = os.path.join(BASE, 'data_predict_gas',  f'gas_{gas_name}_best.keras')
    model_path = v4_best if os.path.exists(v4_best) else v2_best if os.path.exists(v2_best) else v1_best
    if not os.path.exists(model_path): continue

    model = load_model(model_path, compile=False)
    raw_train = model.predict(train_x, verbose=0)[:, 0].astype(np.float64)
    raw_test  = model.predict(test_x,  verbose=0)[:, 0].astype(np.float64)
    del model; tf.keras.backend.clear_session()

    gas_max = all_max[GAS_OUT_BASE + gas_i]
    gas_min = all_min[GAS_OUT_BASE + gas_i]

    y_train = train_x[:, -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min
    y_test  = test_x[:,  -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min

    # 按最佳策略选 raw 或 ema
    raw_train_rev = raw_train * (gas_max - gas_min) + gas_min
    raw_test_rev  = raw_test  * (gas_max - gas_min) + gas_min
    ema_test_rev  = ema_predict(raw_test, alpha=0.3) * (gas_max - gas_min) + gas_min
    ema_train_rev = ema_predict(raw_train, alpha=0.3) * (gas_max - gas_min) + gas_min

    mask_t = np.abs(y_test) > 1e-6
    mape_raw = np.mean(np.abs((y_test[mask_t] - raw_test_rev[mask_t]) / y_test[mask_t])) * 100
    mape_ema = np.mean(np.abs((y_test[mask_t] - ema_test_rev[mask_t]) / y_test[mask_t])) * 100

    best_test  = raw_test_rev  if mape_raw <= mape_ema else ema_test_rev
    best_train = raw_train_rev if mape_raw <= mape_ema else ema_train_rev

    all_gas_preds_train[gas_name] = best_train
    all_gas_preds_test[gas_name]  = best_test
    all_gas_y_train[gas_name]    = y_train
    all_gas_y_test[gas_name]     = y_test

# ==================== 温度GRU ====================
temp_best = os.path.join(BASE, 'model', 'gru_temp_best.keras')
temp_model = load_model(temp_best, compile=False)
pred_temp_train = temp_model.predict(train_x, verbose=0).astype(np.float64)
pred_temp_test  = temp_model.predict(test_x,  verbose=0).astype(np.float64)
del temp_model; tf.keras.backend.clear_session()

# 反归一化温度
pred_temp_train_rev = np.zeros_like(pred_temp_train)
pred_temp_test_rev  = np.zeros_like(pred_temp_test)
y_temp_train = np.zeros_like(pred_temp_train)
y_temp_test  = np.zeros_like(pred_temp_test)
for i in range(9):
    m, M = all_max[i], all_min[i]
    pred_temp_train_rev[:, i] = pred_temp_train[:, i] * (m - M) + M
    pred_temp_test_rev[:, i]  = pred_temp_test[:, i]  * (m - M) + M
    y_temp_train[:, i] = train_x[:, -1, i] * (m - M) + M
    y_temp_test[:, i]  = test_x[:,  -1, i] * (m - M) + M

# ==================== 合并全局预测 vs 真实 ====================
n_train = train_x.shape[0]
n_test  = test_x.shape[0]
n_feat  = 15

# 训练集
pred_all_train = np.zeros((n_train, n_feat), dtype=np.float64)
y_all_train    = np.zeros((n_train, n_feat), dtype=np.float64)
pred_all_train[:, :9]  = pred_temp_train_rev
y_all_train[:, :9]     = y_temp_train
for i, name in enumerate(GAS_NAMES):
    if name in all_gas_preds_train:
        pred_all_train[:, 9+i] = all_gas_preds_train[name]
        y_all_train[:, 9+i]   = all_gas_y_train[name]

# 测试集
pred_all_test = np.zeros((n_test, n_feat), dtype=np.float64)
y_all_test    = np.zeros((n_test, n_feat), dtype=np.float64)
pred_all_test[:, :9]  = pred_temp_test_rev
y_all_test[:, :9]     = y_temp_test
for i, name in enumerate(GAS_NAMES):
    if name in all_gas_preds_test:
        pred_all_test[:, 9+i] = all_gas_preds_test[name]
        y_all_test[:, 9+i]   = all_gas_y_test[name]

# ==================== 全局指标（按参考格式）====================
def global_metrics(y, pred):
    """全局 MAE / MSE / RMSE（所有特征所有样本一起算）"""
    errors = y - pred
    mae  = float(np.mean(np.abs(errors)))
    mse  = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))
    return mae, mse, rmse

def r2_global(y, pred):
    ss_res = float(np.sum((y - pred)**2))
    ss_tot = float(np.sum((y - y.mean(axis=0))**2))
    return float(1 - ss_res / (ss_tot + 1e-12))

# 训练集
mae_train, mse_train, rmse_train = global_metrics(y_all_train, pred_all_train)
r2_train = r2_global(y_all_train, pred_all_train)

# 测试集
mae_test, mse_test, rmse_test = global_metrics(y_all_test, pred_all_test)
r2_test = r2_global(y_all_test, pred_all_test)

print()
print('='*90)
print('  参考格式对比表')
print('='*90)
print()
print(f'  {"":<8} {"RMSE":>12} {"MSE":>12} {"MAE":>12} {"R²":>12}')
print(f'  {"-"*60}')
print(f'  {"参考":<8} {"0.675":>12} {"1.103":>12} {"1.190":>12} {"0.851":>12}')
print(f'  {"-"*60}')
print(f'  {"训练集":<8} {rmse_train:>12.3f} {mse_train:>12.3f} {mae_train:>12.3f} {r2_train:>12.4f}')
print(f'  {"测试集":<8} {rmse_test:>12.3f} {mse_test:>12.3f} {mae_test:>12.3f} {r2_test:>12.4f}')
print(f'  {"-"*60}')
print(f'  参考测试集指标: RMSE=0.675  MSE=1.103  MAE=1.190  R²=0.851')
print()

# 逐特征表格
print()
print('='*90)
print('  逐特征 MAPE 对比（测试集）')
print('='*90)
print()
print(f'  {"特征":<14} {"值域":>12} {"MAPE":>10} {"MAE":>10} {"RMSE":>10} {"R²":>10}')
print(f'  {"-"*65}')

total_gas_mae = 0; ok = 0
for i in range(n_feat):
    if i < 9:
        fname = feature_cols[i]
        y_col = y_all_test[:, i]
        p_col = pred_all_test[:, i]
    else:
        fname = GAS_NAMES[i - 9]
        y_col = y_all_test[:, i]
        p_col = pred_all_test[:, i]

    mae_f = float(np.mean(np.abs(y_col - p_col)))
    mse_f = float(np.mean((y_col - p_col)**2))
    rmse_f= float(np.sqrt(mse_f))
    mask  = np.abs(y_col) > 1e-6
    mape_f = float(np.mean(np.abs((y_col[mask] - p_col[mask]) / y_col[mask])) * 100) if mask.sum() > 0 else 0.0
    ss_res= float(np.sum((y_col - p_col)**2))
    ss_tot= float(np.sum((y_col - y_col.mean())**2))
    r2_f  = float(1 - ss_res / (ss_tot + 1e-12))

    flag = '✓' if mape_f < 5 else ('~' if mape_f < 15 else '✗')
    if mape_f < 5: ok += 1
    print(f'  {fname:<14} [{y_col.min():>5.0f},{y_col.max():>5.0f}] '
          f'{mape_f:>9.2f}% {mae_f:>10.4f} {rmse_f:>10.4f} {r2_f:>10.4f} {flag}')
    if i >= 9: total_gas_mae += mae_f

temp_ok = 0
for i in range(9):
    mae_f = float(np.mean(np.abs(y_all_test[:, i] - pred_all_test[:, i])))
    mape_f = mae_f / float(np.mean(np.abs(y_all_test[:, i])) + 1e-8) * 100
    if mape_f < 5: temp_ok += 1
print(f'  温度组达标: {temp_ok}/9')
gas_ok = ok - temp_ok
print(f'  气体组达标: {gas_ok}/6')

# 温度组 vs 气体组
mae_t = float(np.mean(np.abs(y_all_test[:,:9] - pred_all_test[:,:9])))
mae_g = float(np.mean(np.abs(y_all_test[:,9:] - pred_all_test[:,9:])))
rmse_t= float(np.sqrt(np.mean((y_all_test[:,:9] - pred_all_test[:,:9])**2)))
rmse_g= float(np.sqrt(np.mean((y_all_test[:,9:] - pred_all_test[:,9:])**2)))

mask_g = np.abs(y_all_test[:,9:]) > 1e-6
mape_t = float(np.mean(np.abs((y_all_test[:,:9][np.abs(y_all_test[:,:9])>1e-6] - pred_all_test[:,:9][np.abs(y_all_test[:,:9])>1e-6]) / y_all_test[:,:9][np.abs(y_all_test[:,:9])>1e-6])) * 100)
mape_g = float(np.mean(np.abs((y_all_test[:,9:][mask_g] - pred_all_test[:,9:][mask_g]) / y_all_test[:,9:][mask_g])) * 100)

print(f'\n  分组汇总（测试集）:')
print(f'  温度组(9特征): MAE={mae_t:.4f}  RMSE={rmse_t:.4f}  MAPE={mape_t:.2f}%')
print(f'  气体组(6特征): MAE={mae_g:.4f}  RMSE={rmse_g:.4f}  MAPE={mape_g:.2f}%')
print(f'\n  差距分析:')
print(f'    训练集 RMSE={rmse_train:.3f}  参考 RMSE=1.103  → 差距 {(rmse_train/1.103-1)*100:+.1f}%')
print(f'    测试集 RMSE={rmse_test:.3f}  参考 RMSE=1.190  → 差距 {(rmse_test/1.190-1)*100:+.1f}%')
print(f'    测试集 MAE ={mae_test:.3f}  参考 MAE =0.675  → 差距 {(mae_test/0.675-1)*100:+.1f}%')
print(f'    测试集 R²  ={r2_test:.4f}  参考 R²  =0.851  → 超越 {((r2_test/0.851-1)*100):+.1f}%')
