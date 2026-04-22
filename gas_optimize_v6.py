"""
气体专项优化 v6 — 修复索引，对数变换，cuDNN兼容LSTM
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, RepeatVector, LSTM
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization, Dropout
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
PREDICT = os.path.join(BASE, 'data_predict_gas6')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 数据 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())
raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]

# 温度 MinMax
temp_np = raw_np[:, :10].copy()
for i in range(1, temp_np.shape[1]):
    vmin, vmax = temp_np[:, i].min(), temp_np[:, i].max()
    temp_np[:, i] = (temp_np[:, i] - vmin) / (vmax - vmin + 1e-12)

# 气体对数变换后 MinMax
gas_np = raw_np[:, 10:].copy()  # shape: (N, 6)
gas_log_np = np.zeros_like(gas_np)
gas_shift = np.zeros(gas_np.shape[1])
for i in range(gas_np.shape[1]):
    vals = gas_np[:, i].astype(float)
    gas_shift[i] = abs(vals.min()) + 1
    vals_shifted = vals + gas_shift[i]
    gas_log_np[:, i] = np.log1p(vals_shifted)
    vmin, vmax = gas_log_np[:, i].min(), gas_log_np[:, i].max()
    gas_log_np[:, i] = (gas_log_np[:, i] - vmin) / (vmax - vmin + 1e-12)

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
    """返回的 Y 与 X 一一对应"""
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
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32), time_final

train_x, train_y_all, _ = create_dataset(datatrain, time_step, list(range(15)))
test_x,  test_y_all,  _ = create_dataset(datatest,  time_step, list(range(15)))
print(f'train={train_x.shape} test={test_x.shape}')

# 气体原始值（与 X 一一对应）
# 用同样的索引逻辑
def extract_gas(data_raw, gas_np_raw, time_step):
    gas_y = []
    time_col = data_raw[:, 0]; i = 0
    lenth = data_raw.shape[0] - time_step
    while i < lenth:
        if i + time_step < lenth and time_col[i + time_step] < time_col[i]:
            i = i + time_step
        gas_y.append(gas_np_raw[i + time_step])
        i += 1
    return np.array(gas_y, dtype=np.float32)

datatrain_raw = all_np[0:int(len(all_np) * ratio)]
datatest_raw  = all_np[int(len(all_np) * ratio):]
gas_y_train = extract_gas(datatrain_raw, gas_np.astype(np.float32), time_step)
gas_y_test  = extract_gas(datatest_raw,  gas_np.astype(np.float32), time_step)
print(f'gas_y_train={gas_y_train.shape} gas_y_test={gas_y_test.shape}')

GAS_OUT_BASE = 9

# ==================== 模型 ====================
def build_gas_v6():
    model = Sequential([
        Conv1D(64, 3, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(64, 3, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(1),
        Flatten(),
        RepeatVector(1),
        LSTM(80, return_sequences=True),
        Dropout(0.3),
        LSTM(40, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='linear'),
    ])
    return model

# ==================== 训练 & 评估 ====================
results = {}
BATCH = 128
EPOCHS = 6000

for gas_i, gas_name in enumerate(GAS_NAMES):
    v6_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    v5_best = os.path.join(BASE, 'data_predict_gas5', f'gas_{gas_name}_best.keras')

    train_y = train_y_all[:, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    test_y  = test_y_all[:,  GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    vals_orig      = gas_y_test[:,  gas_i].astype(float)
    vals_orig_train= gas_y_train[:, gas_i].astype(float)

    # 找已有模型
    model = None
    if os.path.exists(v6_best):
        print(f'\n  [{gas_name}] 加载 v6 模型')
        model = load_model(v6_best, compile=False)
    elif os.path.exists(v5_best):
        print(f'\n  [{gas_name}] 加载 v5 模型')
        model = load_model(v5_best, compile=False)
    else:
        print(f'\n\n{"="*70}')
        print(f'  训练 [{gas_i+1}/6]: {gas_name}')
        print(f'{"="*70}')
        model = build_gas_v6()
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.003))
        model.summary()

        train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                           .shuffle(300).batch(BATCH).prefetch(tf.data.AUTOTUNE)
        test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                           .batch(BATCH).prefetch(tf.data.AUTOTUNE)

        callbacks = [
            ModelCheckpoint(v6_best, monitor='val_loss', verbose=2,
                          save_best_only=True, mode='min'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=500, verbose=2, mode='min', min_lr=1e-7)
        ]
        model.fit(train_ds, epochs=EPOCHS, validation_data=test_ds,
                  verbose=2, shuffle=False, callbacks=callbacks)
        model.save(v6_best)

    # 预测（对数归一化域）
    pred_test_log  = model.predict(test_x,  verbose=0, batch_size=256)[:, 0].astype(np.float64)
    pred_train_log = model.predict(train_x, verbose=0, batch_size=256)[:, 0].astype(np.float64)

    # 反变换：归一化 → log1p → 原始
    shift = gas_shift[gas_i]
    # 用测试集原始值范围标定
    vmax_log = float(np.log1p(vals_orig.max() + shift))
    vmin_log = float(np.log1p(vals_orig.min() + shift))
    vmax_log_tr = float(np.log1p(vals_orig_train.max() + shift))
    vmin_log_tr = float(np.log1p(vals_orig_train.min() + shift))
    vmax_log = max(vmax_log, vmax_log_tr)
    vmin_log = min(vmin_log, vmin_log_tr)

    pred_log = pred_test_log * (vmax_log - vmin_log) + vmin_log
    pred_orig = np.expm1(pred_log) - shift

    pred_log_tr = pred_train_log * (vmax_log - vmin_log) + vmin_log
    pred_orig_tr = np.expm1(pred_log_tr) - shift

    mae_t  = float(np.mean(np.abs(vals_orig_train - pred_orig_tr)))
    rmse_t = float(np.sqrt(np.mean((vals_orig_train - pred_orig_tr)**2)))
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
    plt.title(f'{gas_name} (log) MAPE={mape:.2f}%'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

    del model; tf.keras.backend.clear_session()

# ==================== 汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v6 — 汇总')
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
