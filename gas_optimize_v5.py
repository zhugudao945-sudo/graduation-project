"""
气体专项优化 v5 — 对数变换 + 针对1-C2H4强化训练
对数变换压缩大值动态范围，让所有气体在同一尺度优化
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Flatten, RepeatVector
from keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from keras.layers import GRU
from keras.layers import Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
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
PREDICT = os.path.join(BASE, 'data_predict_gas5')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 数据 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())
raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]

# 温度 MinMax 归一化
temp_np = raw_np[:, :10].copy()   # 时间+9温度
for i in range(1, temp_np.shape[1]):
    vmin, vmax = temp_np[:, i].min(), temp_np[:, i].max()
    temp_np[:, i] = (temp_np[:, i] - vmin) / (vmax - vmin + 1e-12)

# 气体对数变换后 MinMax 归一化
gas_np = raw_np[:, 10:].copy()
gas_log_np = np.zeros_like(gas_np)
for i in range(gas_np.shape[1]):
    vals = gas_np[:, i].astype(float)
    vals_shifted = vals + abs(vals.min()) + 1   # 确保全正
    gas_log_np[:, i] = np.log1p(vals_shifted)
    vmin, vmax = gas_log_np[:, i].min(), gas_log_np[:, i].max()
    gas_log_np[:, i] = (gas_log_np[:, i] - vmin) / (vmax - vmin + 1e-12)

# 合并
all_np = np.hstack([temp_np, gas_log_np])
all_max, all_min = [], []
for i in range(1, all_np.shape[1]):
    all_max.append(float(np.max(all_np[:, i])))
    all_min.append(float(np.min(all_np[:, i])))
all_max = np.array(all_max); all_min = np.array(all_min)

time_step, ratio = 10, 0.9
datatrain = all_np[0:int(len(all_np) * ratio)]
datatest  = all_np[int(len(all_np) * ratio):]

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
print(f'train={train_x.shape} test={test_x.shape}')

# ==================== 反变换函数 ====================
# 原始气体值（用于还原）
gas_orig = gas_np[int(time_step):].copy()
gas_log_orig_minmax = gas_log_np[int(time_step):].copy()

# 训练集/测试集分割（索引对应）
ntrain = len(datatrain) - time_step
gas_orig_train = gas_orig[:ntrain]
gas_orig_test  = gas_orig[ntrain:]

# ==================== 模型 ====================
def build_gas_v5():
    model = Sequential([
        Conv1D(64, 3, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(64, 3, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(32, 3, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(1),
        Flatten(),
        RepeatVector(1),
        GRU(80, return_sequences=True, recurrent_dropout=0.1),
        Dropout(0.3),
        GRU(40, return_sequences=False, recurrent_dropout=0.1),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='linear'),
    ])
    return model

# ==================== 训练气体 ====================
results = {}
GAS_OUT_BASE = 9

for gas_i, gas_name in enumerate(GAS_NAMES):
    v5_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')

    # 如果已有，跳过
    if os.path.exists(v5_best):
        print(f'\n  [{gas_name}] 已存在，加载评估')
        from keras.models import load_model as lm
        model = lm(v5_best, compile=False)
    else:
        print(f'\n\n{"="*70}')
        print(f'  训练 {gas_name} (对数变换, v5)')
        print(f'{"="*70}')

        train_y = train_x[:, -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
        test_y  = test_x[:,  -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]

        model = build_gas_v5()
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.002))
        model.summary()

        train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(300).batch(64).prefetch(tf.data.AUTOTUNE)
        test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)).batch(64).prefetch(tf.data.AUTOTUNE)

        callbacks = [
            ModelCheckpoint(v5_best, monitor='val_loss', verbose=2, save_best_only=True, mode='min'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=500, verbose=2, mode='min', min_lr=1e-6)
        ]
        model.fit(train_ds, epochs=6000, validation_data=test_ds, verbose=2, shuffle=False, callbacks=callbacks)

    # 预测（对数域）
    pred_test_log  = model.predict(test_x,  verbose=0)[:, 0]
    pred_train_log = model.predict(train_x, verbose=0)[:, 0]

    # 反变换到原始尺度
    gas_idx = gas_i   # gas_np 列索引
    vals_orig = gas_orig_test[:, gas_idx].astype(float)
    vals_shifted = vals_orig + abs(gas_np[:, gas_idx].min()) + 1

    # 先把预测从归一化域反到log域
    vmax_log = np.log1p(vals_shifted.max())
    vmin_log = np.log1p(vals_shifted.min())
    pred_log = pred_test_log * (vmax_log - vmin_log) + vmin_log
    pred_orig = np.expm1(pred_log) - abs(gas_np[:, gas_idx].min()) - 1

    # 训练集反变换
    vals_orig_train = gas_orig_train[:, gas_idx].astype(float)
    vals_shifted_train = vals_orig_train + abs(gas_np[:, gas_idx].min()) + 1
    pred_train_log = pred_train_log * (vmax_log - vmin_log) + vmin_log
    pred_train_orig = np.expm1(pred_train_log) - abs(gas_np[:, gas_idx].min()) - 1

    # 评估原始尺度
    mae_t  = float(np.mean(np.abs(vals_orig_train - pred_train_orig)))
    rmse_t = float(np.sqrt(np.mean((vals_orig_train - pred_train_orig)**2)))
    mae    = float(np.mean(np.abs(vals_orig - pred_orig)))
    rmse   = float(np.sqrt(np.mean((vals_orig - pred_orig)**2)))
    mask   = np.abs(vals_orig) > 1e-6
    mape   = float(np.mean(np.abs((vals_orig[mask] - pred_orig[mask]) / vals_orig[mask])) * 100) if mask.sum() > 0 else 0.0
    ss_res = float(np.sum((vals_orig - pred_orig)**2))
    ss_tot = float(np.sum((vals_orig - vals_orig.mean())**2))
    r2     = float(1 - ss_res / (ss_tot + 1e-12))

    results[gas_name] = {
        'test_mae': mae, 'test_rmse': rmse, 'test_mape': mape, 'test_r2': r2,
        'train_mae': mae_t, 'train_rmse': rmse_t,
        'range_min': float(vals_orig.min()), 'range_max': float(vals_orig.max()),
        'pred_test': pred_orig, 'y_test': vals_orig,
    }

    print(f'  [{gas_name}] Train: MAE={mae_t:.4f} RMSE={rmse_t:.4f}')
    print(f'  [{gas_name}] Test:  MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}% R2={r2:.4f}')

    plt.figure(figsize=(14,4))
    plt.plot(vals_orig, label='真实值', alpha=0.8)
    plt.plot(pred_orig, label='预测值', alpha=0.8)
    plt.title(f'{gas_name} (log-Map) MAPE={mape:.2f}%'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

    del model; tf.keras.backend.clear_session()

# ==================== 汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v5 — 对数变换结果汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*70}')
total_mae = 0; ok = 0
for name in GAS_NAMES:
    if name not in results: continue
    r = results[name]
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    if r['test_mape'] < 5: ok += 1
    total_mae += r['test_mae']
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')
n = len(results)
print(f'  {"-"*70}')
print(f'  气体MAE均值: {total_mae/n:.4f}   达标(MAPE<5%): {ok}/6')
print(f'\n  输出目录: {PREDICT}')
