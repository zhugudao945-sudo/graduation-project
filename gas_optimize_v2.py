"""
气体专项优化 v2 — 轻量模型，继续完成剩余4个气体
Bi-LSTM 替换为 轻量 CNN-GRU，跳过 feature engineering，输入恢复15维
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Flatten, RepeatVector
from keras.layers import Conv1D, MaxPooling1D
from keras.layers import GRU
from keras.layers import Dropout, BatchNormalization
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

BASE    = r'E:\毕设\outputs\20260421_131131'
path    = r'E:\毕设\数据.csv'
PREDICT = os.path.join(BASE, 'data_predict_gas2')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 数据加载（15维原始特征）====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())

raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]   # 6个气体特征名

# MinMax 归一化
df_np = raw_np.copy()
all_max = []; all_min = []
for i in range(1, df_np.shape[1]):
    all_max.append(float(np.max(df_np[:, i])))
    all_min.append(float(np.min(df_np[:, i])))
    df_np[:, i] = (df_np[:, i] - all_min[-1]) / (all_max[-1] - all_min[-1] + 1e-12)
all_max = np.array(all_max); all_min = np.array(all_min)

time_step = 10
ratio = 0.9
datatrain = df_np[0:int(len(df_np) * ratio)]
datatest  = df_np[int(len(df_np) * ratio):]

def create_dataset(data, time_step, feat_indices):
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
        for l in feat_indices:
            y.append(data[i + time_step, l + 1])
        time_final.append(time_col[i + time_step])
        X.append(x); Y.append(y)
        i += 1
    return np.array(X), np.array(Y), time_final

# 全特征输入（15维原始）
all_feat_idx = list(range(15))
train_x, _, _ = create_dataset(datatrain, time_step, all_feat_idx)
test_x,  _, _ = create_dataset(datatest,  time_step, all_feat_idx)
print(f'X shape: train={train_x.shape}, test={test_x.shape}')

# 气体特征起始位置：去掉时间后，索引9~14对应列1~15
GAS_OUT_BASE = 9

# ==================== 轻量模型 ====================
class HybridLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=0.6, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
    def call(self, y_true, y_pred):
        mape = tf.reduce_mean(tf.abs((y_true - y_pred) / (tf.abs(y_true) + 0.01)))
        mse  = tf.reduce_mean((y_true - y_pred)**2)
        return self.alpha * mape + (1 - self.alpha) * mse

def build_model():
    model = Sequential([
        Conv1D(48, 3, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(48, 3, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(1),
        Flatten(),
        RepeatVector(1),
        GRU(64, return_sequences=True, recurrent_dropout=0.1),
        Dropout(0.3),
        GRU(32, return_sequences=False, recurrent_dropout=0.1),
        Dropout(0.3),
        Dense(20, activation='relu'),
        Dense(1, activation='linear'),
    ])
    return model

# 已完成的模型（跳过）
done = ['1-CO', '2-CO']

results = {}

for gas_i, gas_name in enumerate(GAS_NAMES):
    if gas_name in done:
        # 加载已有的best模型结果
        best_path = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
        model_path = os.path.join(PREDICT, f'gas_{gas_name}_model.keras')

        # 尝试从 v1 目录加载
        v1_best = os.path.join(BASE, 'data_predict_gas', f'gas_{gas_name}_best.keras')
        v1_model= os.path.join(BASE, 'data_predict_gas', f'gas_{gas_name}_model.keras')

        use_model = v1_best if os.path.exists(v1_best) else None
        print(f'\n  [{gas_name}] 从已有模型加载: {use_model}')
        if use_model is None:
            print(f'  WARNING: 无模型，跳过')
            continue
        continue

    print(f'\n\n{"="*70}')
    print(f'  训练气体模型 [{gas_i+1}/6]: {gas_name}')
    print(f'{"="*70}')

    train_y = train_x[:, -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    test_y  = test_x[:,  -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    print(f'  Input: {train_x.shape}  Output: {train_y.shape}')

    model = build_model()
    model.compile(loss=HybridLoss(alpha=0.6),
                 optimizer=Adam(clipnorm=1.0, lr=0.002))
    model.summary()

    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                       .shuffle(300).batch(64).prefetch(tf.data.AUTOTUNE)
    test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                       .batch(64).prefetch(tf.data.AUTOTUNE)

    ckpt = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    callbacks = [
        ModelCheckpoint(ckpt, monitor='val_loss', verbose=2,
                       save_best_only=True, mode='min'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=400, verbose=2, mode='min', min_lr=1e-6)
    ]

    history = model.fit(train_ds, epochs=4000,
                        validation_data=test_ds, verbose=2,
                        shuffle=False, callbacks=callbacks)

    model.save(os.path.join(PREDICT, f'gas_{gas_name}_model.keras'))

    gas_max = all_max[GAS_OUT_BASE + gas_i]
    gas_min = all_min[GAS_OUT_BASE + gas_i]

    pred_train = model.predict(train_x, verbose=0)[:, 0]
    pred_test  = model.predict(test_x,  verbose=0)[:, 0]
    pred_train_rev = pred_train * (gas_max - gas_min) + gas_min
    pred_test_rev  = pred_test  * (gas_max - gas_min) + gas_min
    y_train_rev    = train_y[:, 0] * (gas_max - gas_min) + gas_min
    y_test_rev     = test_y[:, 0]  * (gas_max - gas_min) + gas_min

    mae_t = np.mean(np.abs(y_train_rev - pred_train_rev))
    mse_t = np.mean((y_train_rev - pred_train_rev)**2)
    rmse_t= np.sqrt(mse_t)
    mae   = np.mean(np.abs(y_test_rev  - pred_test_rev))
    mse   = np.mean((y_test_rev  - pred_test_rev)**2)
    rmse  = np.sqrt(mse)
    mask  = np.abs(y_test_rev) > 1e-6
    mape  = np.mean(np.abs((y_test_rev[mask] - pred_test_rev[mask]) / y_test_rev[mask])) * 100
    ss_res = np.sum((y_test_rev - pred_test_rev)**2)
    ss_tot = np.sum((y_test_rev - y_test_rev.mean())**2)
    r2     = 1 - ss_res / (ss_tot + 1e-12)

    results[gas_name] = {
        'train_mae': mae_t, 'train_rmse': rmse_t,
        'test_mae': mae, 'test_rmse': rmse,
        'test_mape': mape, 'test_r2': r2,
        'range_min': y_test_rev.min(), 'range_max': y_test_rev.max(),
        'pred_test_rev': pred_test_rev, 'y_test_rev': y_test_rev,
    }

    print(f'\n  [{gas_name}] Train: MAE={mae_t:.4f} RMSE={rmse_t:.4f}')
    print(f'  [{gas_name}] Test:  MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}% R2={r2:.4f}')

    plt.figure(); plt.plot(history.history['loss'], label='train'); plt.plot(history.history['val_loss'], label='val')
    plt.title(f'{gas_name} Loss'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'loss_{gas_name}.png'), dpi=150); plt.close()

    plt.figure(figsize=(12,4))
    plt.plot(y_test_rev, label='真实值', alpha=0.8)
    plt.plot(pred_test_rev, label='预测值', alpha=0.8)
    plt.title(f'{gas_name} 预测 vs 真实 (测试集)'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

    tf.keras.backend.clear_session()

# ==================== 汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v2 — 最终汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*65}')
print(f'  {"1-CO(v1)":<10} {"[685,1352]":>12} {"215.98":>10} {"222.11":>10} {"22.9%":>10} {"-0.34":>10}')
print(f'  {"2-CO(v1)":<10} {"[48,101]":>12} {"15.42":>10} {"15.92":>10} {"23.0%":>10} {"-0.02":>10}')

ok = 0
for name, r in results.items():
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    if r['test_mape'] < 5: ok += 1
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')

total_done = 2 + len(results)
print(f'\n  完成: {total_done}/6  达标(MAPE<5%): {ok}/6')
print(f'  输出目录: {PREDICT}')
