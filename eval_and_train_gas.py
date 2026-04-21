"""
评估已完成模型，并训练轻量级气体模型（修复OOM）
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import Dense, Flatten, RepeatVector
from keras.layers import Conv1D, MaxPooling1D
from keras.layers import GRU
from keras.layers import Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
random.seed(21)
np.random.seed(21)
tf.random.set_seed(21)

BASE = r'E:\毕设\outputs\20260421_131131'
path = r'E:\毕设\数据.csv'

# ==================== 数据 ====================
df1 = pd.read_csv(path, encoding='gbk')
for j in range(len(df1.columns)):
    df1.iloc[:, j] = df1.iloc[:, j].fillna(df1.iloc[:, j].mean())

df_np = np.array(df1)
df_Max_list, df_Min_list = [], []
for i in range(1, df_np.shape[1]):
    df_Max_list.append(float(max(df_np[:, i])))
    df_Min_list.append(float(min(df_np[:, i])))
    df_np[:, i] = (df_np[:, i] - df_Min_list[-1]) / (df_Max_list[-1] - df_Min_list[-1])
df_Max = np.array(df_Max_list)
df_Min = np.array(df_Min_list)

TEMP_INDICES = list(range(0, 9))
GAS_INDICES  = list(range(9, 15))
ALL_INDICES  = list(range(15))

time_step = 10
ratio = 0.9
datatrain = df_np[0:int(len(df_np) * ratio)]
datatest  = df_np[int(len(df_np) * ratio):]

def create_dataset(data, time_step, feature_indices):
    X, Y, time_final = [], [], []
    time_col = data[:, 0]
    n_feat = data.shape[1] - 1
    lenth = data.shape[0] - time_step
    i = 0
    while i < lenth:
        if i + time_step < lenth and time_col[i + time_step] < time_col[i]:
            i = i + time_step
        x, y = [], []
        for j in range(i, i + time_step):
            xi = [data[j, k] for k in range(1, n_feat + 1)]
            x.append(xi)
        for l in feature_indices:
            y.append(data[i + time_step, l + 1])
        time_final.append(time_col[i + time_step])
        X.append(x); Y.append(y)
        i += 1
    return np.array(X), np.array(Y), time_final

train_x, train_y_all, _ = create_dataset(datatrain, time_step, ALL_INDICES)
test_x,  test_y_all,  _ = create_dataset(datatest,  time_step, ALL_INDICES)
train_y_temp = train_y_all[:, TEMP_INDICES]
train_y_gas  = train_y_all[:, GAS_INDICES]
test_y_temp  = test_y_all[:, TEMP_INDICES]
test_y_gas   = test_y_all[:, GAS_INDICES]

feature_names = [c for c in df1.columns if c != '时间']

def reverse_norm(y, max_arr, min_arr):
    return y * (max_arr - min_arr) + min_arr

# ==================== 1. 评估已有温度模型 ====================
print('='*70)
print('  评估温度组模型 (已完成的 gru_temp + lstm_temp)')
print('='*70)

best_temp_name = 'gru_temp'
temp_model = load_model(os.path.join(BASE, 'model', f'{best_temp_name}_best.keras'))

for sname, x, y_all in [('train', train_x, train_y_all), ('test', test_x, test_y_all)]:
    pred_temp = temp_model.predict(x, verbose=0)
    pred_all = np.zeros_like(y_all)
    for i, idx in enumerate(TEMP_INDICES):
        pred_all[:, idx] = pred_temp[:, i]

    pred_rev = reverse_norm(pred_all, df_Max, df_Min)
    y_rev    = reverse_norm(y_all, df_Max, df_Min)

    mae  = np.mean(np.abs(y_rev - pred_rev))
    mse  = np.mean((y_rev - pred_rev)**2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_rev - pred_rev)**2)
    ss_tot = np.sum((y_rev - y_rev.mean(axis=0))**2)
    r2 = 1 - ss_res / (ss_tot + 1e-12)

    print(f'\n  [{sname.upper()}] Temp-only GRU: MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}')

    for group_name, indices in [('Temperature(9)', TEMP_INDICES)]:
        mae_g  = np.mean(np.abs(y_rev[:, indices] - pred_rev[:, indices]))
        mse_g  = np.mean((y_rev[:, indices] - pred_rev[:, indices])**2)
        rmse_g = np.sqrt(mse_g)
        print(f'    {group_name}: MAE={mae_g:.4f}  RMSE={rmse_g:.4f}')

    print(f'\n  [{sname.upper()} per-feature RMSE]')
    print(f'  {"Feature":<12} {"Range":>14} {"RMSE":>10} {"MAE":>10} {"MAPE":>8} {"R2":>10}')
    print(f'  {"-"*68}')
    feat_data = []
    for i, fname in enumerate(feature_names):
        t = y_rev[:, i]; p = pred_rev[:, i]
        rmse_f = np.sqrt(np.mean((t - p)**2))
        mae_f  = np.mean(np.abs(t - p))
        mask = np.abs(t) > 1e-6
        mape_f = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100 if mask.sum() > 0 else 0
        ss_res_f = np.sum((t - p)**2)
        ss_tot_f = np.sum((t - t.mean())**2)
        r2_f = 1 - ss_res_f / (ss_tot_f + 1e-12)
        feat_data.append((fname, t.min(), t.max(), rmse_f, mae_f, mape_f, r2_f))
    feat_data.sort(key=lambda x: x[3], reverse=True)
    for fname, vmin, vmax, rmse_f, mae_f, mape_f, r2_f in feat_data:
        print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {rmse_f:>10.4f} {mae_f:>10.4f} {mape_f:>7.1f}% {r2_f:>10.4f}')

# ==================== 2. 训练轻量级气体模型 ====================
print('\n\n' + '='*70)
print('  训练轻量级气体模型 (CNN+GRU, 修复OOM)')
print('='*70)

# 清空旧模型避免显存泄漏
tf.keras.backend.clear_session()

def train_light_gas(train_x, train_y, test_x, test_y, epochs=2000, batch=128):
    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)).batch(batch).prefetch(tf.data.AUTOTUNE)
    test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)).batch(batch).prefetch(tf.data.AUTOTUNE)

    model = Sequential([
        Conv1D(32, 1, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        MaxPooling1D(1),
        Conv1D(32, 1, padding='same', activation='relu'),
        MaxPooling1D(1),
        Flatten(),
        RepeatVector(1),
        GRU(64, return_sequences=True, recurrent_dropout=0.1),
        Dropout(0.3),
        GRU(32, return_sequences=False, recurrent_dropout=0.1),
        Dropout(0.3),
        Dense(20, activation='relu'),
        Dense(6, activation='linear'),
    ])
    model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.001))
    model.summary()

    ckpt = os.path.join(BASE, 'model', 'gas_light_best.keras')
    callbacks = [
        ModelCheckpoint(ckpt, monitor='val_loss', verbose=2, save_best_only=True, mode='min'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=200, verbose=2, mode='min', min_lr=1e-6)
    ]
    history = model.fit(train_ds, epochs=epochs, validation_data=test_ds,
                        verbose=2, shuffle=False, callbacks=callbacks)
    return model, history

gas_model, gas_history = train_light_gas(train_x, train_y_gas, test_x, test_y_gas)

# 保存
tf.keras.models.save_model(gas_model, os.path.join(BASE, 'model', 'gas_light_model.keras'))
pd.DataFrame(gas_history.history['loss']).to_csv(
    os.path.join(BASE, 'data_loss', 'loss_gas_light.csv'), index=False)
plt.figure()
plt.plot(gas_history.history['loss'], label='train')
plt.plot(gas_history.history['val_loss'], label='val')
plt.title('gas_light Loss'); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'figures', 'gas_light_loss.png'), dpi=150)

# ==================== 3. 合并评估 ====================
print('\n' + '='*70)
print('  合并评估 — 温度模型(GRU) + 气体模型(light CNN-GRU)')
print('='*70)

temp_model2 = load_model(os.path.join(BASE, 'model', 'gru_temp_best.keras'))
gas_model2  = load_model(os.path.join(BASE, 'model', 'gas_light_best.keras'))

for sname, x, y_all in [('train', train_x, train_y_all), ('test', test_x, test_y_all)]:
    pred_temp = temp_model2.predict(x, verbose=0)
    pred_gas  = gas_model2.predict(x, verbose=0)
    pred_all = np.zeros_like(y_all)
    for i, idx in enumerate(TEMP_INDICES):
        pred_all[:, idx] = pred_temp[:, i]
    for i, idx in enumerate(GAS_INDICES):
        pred_all[:, idx] = pred_gas[:, i]

    pred_rev = reverse_norm(pred_all, df_Max, df_Min)
    y_rev    = reverse_norm(y_all,  df_Max, df_Min)

    mae  = np.mean(np.abs(y_rev - pred_rev))
    mse  = np.mean((y_rev - pred_rev)**2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_rev - pred_rev)**2)
    ss_tot = np.sum((y_rev - y_rev.mean(axis=0))**2)
    r2 = 1 - ss_res / (ss_tot + 1e-12)

    print(f'\n  [{sname.upper()}] Combined: MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}')
    for group_name, indices in [('Temperature(9)', TEMP_INDICES), ('Gas(6)', GAS_INDICES)]:
        mae_g  = np.mean(np.abs(y_rev[:, indices] - pred_rev[:, indices]))
        mse_g  = np.mean((y_rev[:, indices] - pred_rev[:, indices])**2)
        rmse_g = np.sqrt(mse_g)
        ss_res_g = np.sum((y_rev[:, indices] - pred_rev[:, indices])**2)
        ss_tot_g = np.sum((y_rev[:, indices] - y_rev[:, indices].mean(axis=0))**2)
        r2_g = 1 - ss_res_g / (ss_tot_g + 1e-12)
        print(f'    {group_name}: MAE={mae_g:.4f}  RMSE={rmse_g:.4f}  R2={r2_g:.4f}')

    print(f'\n  [{sname.upper()} per-feature RMSE]')
    print(f'  {"Feature":<12} {"Range":>14} {"RMSE":>10} {"MAE":>10} {"MAPE":>8} {"R2":>10}')
    print(f'  {"-"*68}')
    feat_data = []
    for i, fname in enumerate(feature_names):
        t = y_rev[:, i]; p = pred_rev[:, i]
        rmse_f = np.sqrt(np.mean((t - p)**2))
        mae_f  = np.mean(np.abs(t - p))
        mask = np.abs(t) > 1e-6
        mape_f = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100 if mask.sum() > 0 else 0
        ss_res_f = np.sum((t - p)**2)
        ss_tot_f = np.sum((t - t.mean())**2)
        r2_f = 1 - ss_res_f / (ss_tot_f + 1e-12)
        feat_data.append((fname, t.min(), t.max(), rmse_f, mae_f, mape_f, r2_f))
    feat_data.sort(key=lambda x: x[3], reverse=True)
    for fname, vmin, vmax, rmse_f, mae_f, mape_f, r2_f in feat_data:
        flag = '***' if mape_f < 5 else ('**' if mape_f < 10 else ('*' if mape_f < 20 else '  '))
        print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {rmse_f:>10.4f} {mae_f:>10.4f} {mape_f:>7.1f}% {r2_f:>10.4f} {flag}')

print('\n  Done! Output:', BASE)
