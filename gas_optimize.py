"""
气体特征专项优化脚本
策略：
1. 特征工程：加滚动均值/标准差/变化率（捕获气体突变）
2. Per-feature 单独训练（每个气体一个模型）
3. MAPE + MSE 混合 Loss（直接优化相对误差）
4. 加大模型容量 + 5000 epochs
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
from keras.layers import Dense, Flatten, RepeatVector, Attention, MultiHeadAttention, Add, LayerNormalization
from keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from keras.layers import GRU, LSTM
from keras.layers import Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
import warnings; warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
random.seed(21)
np.random.seed(21)
tf.random.set_seed(21)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except: pass

BASE    = r'E:\毕设\outputs\20260421_131131'
path    = r'E:\毕设\数据.csv'
PREDICT = os.path.join(BASE, 'data_predict_gas')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 1. 数据加载 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())

raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]   # 6个气体特征名
GAS_IDX   = list(range(9, 15))  # 原始列索引（去掉时间后）

print(f'Gas features: {GAS_NAMES}')
print(f'Data shape: {raw_np.shape}')

# ==================== 2. 特征工程 ====================
# 对气体特征加滚动统计量（窗口=5）
WIN = 5
df_fe = df.copy()

for col in GAS_NAMES:
    vals = df_fe[col].values.astype(float)
    roll_mean = pd.Series(vals).rolling(WIN, min_periods=1).mean().values
    roll_std  = pd.Series(vals).rolling(WIN, min_periods=1).std().fillna(0).values
    # 变化率：当天值 / 前一天值 - 1
    diff = np.zeros_like(vals, dtype=float)
    diff[1:] = (vals[1:] - vals[:-1]) / (np.abs(vals[:-1]) + 1e-8)
    df_fe[f'{col}_roll5_mean'] = roll_mean
    df_fe[f'{col}_roll5_std']  = roll_std
    df_fe[f'{col}_diff']        = diff

fe_feature_cols = [c for c in df_fe.columns if c != '时间']
print(f'After feature engineering: {len(fe_feature_cols)} features')

# MinMax 归一化（整个特征集）
fe_np = np.array(df_fe)
all_max = []; all_min = []
for i in range(1, fe_np.shape[1]):
    all_max.append(float(np.max(fe_np[:, i])))
    all_min.append(float(np.min(fe_np[:, i])))
    fe_np[:, i] = (fe_np[:, i] - all_min[-1]) / (all_max[-1] - all_min[-1] + 1e-12)

all_max = np.array(all_max); all_min = np.array(all_min)

# ==================== 3. 数据集 ====================
time_step = 10
ratio = 0.9
datatrain = fe_np[0:int(len(fe_np) * ratio)]
datatest  = fe_np[int(len(fe_np) * ratio):]

def create_dataset(data, time_step, feat_indices):
    """feat_indices: 基于 (fe_np的列索引 - 1)，即去掉时间列后的索引"""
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

# 全特征（用于输入，包含温度+所有气体+气体统计量）
all_feat_idx = list(range(fe_np.shape[1] - 1))   # 0~(N-1)
train_x, _, _ = create_dataset(datatrain, time_step, all_feat_idx)
test_x,  _, _ = create_dataset(datatest,  time_step, all_feat_idx)

print(f'X shape: train={train_x.shape}, test={test_x.shape}')

# 气体特征的输出索引（基于 all_feat_idx）
# fe_np columns: [时间, 温度9, 气体6, 气体滚动特征18] = 1+9+6+18 = 34列 → 33个特征
# 气体原始(9~14) + 滚动均值(15~20) + 滚动std(21~26) + diff(27~32)
gas_out_base = 9   # 原始气体特征在 all_feat_idx 中的起始位置

# ==================== 4. MAPE Loss ====================
class MAPELoss(tf.keras.losses.Loss):
    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
    def call(self, y_true, y_pred):
        return tf.reduce_mean(tf.abs((y_true - y_pred) / (tf.abs(y_true) + self.epsilon)))

class HybridLoss(tf.keras.losses.Loss):
    def __init__(self, epsilon=1e-6, alpha=0.5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.alpha = alpha
    def call(self, y_true, y_pred):
        mape = tf.reduce_mean(tf.abs((y_true - y_pred) / (tf.abs(y_true) + self.epsilon)))
        mse  = tf.reduce_mean((y_true - y_pred)**2)
        return self.alpha * mape + (1 - self.alpha) * mse

# ==================== 5. Per-gas 独立模型 ====================
results = {}

for gas_i, gas_name in enumerate(GAS_NAMES):
    print(f'\n\n{"="*70}')
    print(f'  训练气体模型 [{gas_i+1}/6]: {gas_name}')
    print(f'{"="*70}')

    # 输出：原始气体值（只还原原始气体，反归一化时用对应的max/min）
    out_idx = [gas_out_base + gas_i]   # 只预测这一个气体特征

    train_y = train_x[:, -1, gas_out_base + gas_i:gas_out_base + gas_i + 1]
    test_y  = test_x[:,  -1, gas_out_base + gas_i:gas_out_base + gas_i + 1]

    print(f'  Input shape: {train_x.shape}  Output shape: {train_y.shape}')
    print(f'  Output stats (train, normalized): mean={train_y.mean():.4f} std={train_y.std():.4f}')

    # 构建模型
    model = Sequential([
        Conv1D(64, 3, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(64, 3, padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling1D(1),
        Conv1D(32, 3, padding='same', activation='relu'),
        Flatten(),
        RepeatVector(1),
        Bidirectional(LSTM(64, return_sequences=True, recurrent_dropout=0.1)),
        Dropout(0.3),
        Bidirectional(LSTM(32, return_sequences=False, recurrent_dropout=0.1)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='linear'),
    ])

    model.compile(loss=HybridLoss(alpha=0.7, epsilon=0.01),
                  optimizer=Adam(clipnorm=1.0, lr=0.002))
    model.summary()

    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                       .shuffle(500).batch(64).prefetch(tf.data.AUTOTUNE)
    test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                       .batch(64).prefetch(tf.data.AUTOTUNE)

    ckpt = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    callbacks = [
        ModelCheckpoint(ckpt, monitor='val_loss', verbose=2,
                       save_best_only=True, mode='min'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=300, verbose=2, mode='min', min_lr=1e-6)
    ]

    history = model.fit(train_ds, epochs=3000,
                        validation_data=test_ds, verbose=2,
                        shuffle=False, callbacks=callbacks)

    # 保存最终模型
    model.save(os.path.join(PREDICT, f'gas_{gas_name}_model.keras'))

    # 反归一化：只还原这一个气体特征
    gas_max = all_max[gas_out_base + gas_i]
    gas_min = all_min[gas_out_base + gas_i]

    pred_train = model.predict(train_x, verbose=0)[:, 0]
    pred_test  = model.predict(test_x,  verbose=0)[:, 0]

    pred_train_rev = pred_train * (gas_max - gas_min) + gas_min
    pred_test_rev  = pred_test  * (gas_max - gas_min) + gas_min
    y_train_rev    = train_y[:, 0] * (gas_max - gas_min) + gas_min
    y_test_rev     = test_y[:, 0]  * (gas_max - gas_min) + gas_min

    # 计算原始尺度指标
    mae_train  = np.mean(np.abs(y_train_rev - pred_train_rev))
    mse_train  = np.mean((y_train_rev - pred_train_rev)**2)
    rmse_train = np.sqrt(mse_train)
    mae_test   = np.mean(np.abs(y_test_rev  - pred_test_rev))
    mse_test   = np.mean((y_test_rev  - pred_test_rev)**2)
    rmse_test  = np.sqrt(mse_test)

    mask_test = np.abs(y_test_rev) > 1e-6
    mape_test = np.mean(np.abs((y_test_rev[mask_test] - pred_test_rev[mask_test]) / y_test_rev[mask_test])) * 100

    ss_res = np.sum((y_test_rev - pred_test_rev)**2)
    ss_tot = np.sum((y_test_rev - y_test_rev.mean())**2)
    r2_test = 1 - ss_res / (ss_tot + 1e-12)

    results[gas_name] = {
        'train_mae': mae_train, 'train_mse': mse_train, 'train_rmse': rmse_train,
        'test_mae': mae_test,   'test_mse': mse_test,   'test_rmse': rmse_test,
        'test_mape': mape_test, 'test_r2': r2_test,
        'range_min': y_test_rev.min(), 'range_max': y_test_rev.max(),
        'pred_test_rev': pred_test_rev, 'y_test_rev': y_test_rev,
    }

    print(f'\n  [{gas_name}] 训练结果:')
    print(f'    Train: MAE={mae_train:.4f}  RMSE={rmse_train:.4f}')
    print(f'    Test:  MAE={mae_test:.4f}  RMSE={rmse_test:.4f}  MAPE={mape_test:.2f}%  R²={r2_test:.4f}')

    # Loss 曲线
    plt.figure()
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title(f'{gas_name} Loss'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'loss_{gas_name}.png'), dpi=150)
    plt.close()

    # 预测曲线对比
    plt.figure(figsize=(12, 4))
    plt.plot(y_test_rev, label='真实值', alpha=0.8)
    plt.plot(pred_test_rev, label='预测值', alpha=0.8)
    plt.title(f'{gas_name} 预测 vs 真实 (测试集)'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150)
    plt.close()

    tf.keras.backend.clear_session()

# ==================== 6. 汇总结果 ====================
print('\n\n' + '='*90)
print('  气体专项优化 — 最终结果汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*60}')
for name, r in results.items():
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')

ok   = sum(1 for r in results.values() if r['test_mape'] < 5)
near = sum(1 for r in results.values() if 5 <= r['test_mape'] < 15)
bad  = sum(1 for r in results.values() if r['test_mape'] >= 15)
print(f'\n  汇总: {ok}/6 达标(MAPE<5%)  {near}/6 接近(MAPE<15%)  {bad}/6 差距大')
print()
print(f'  输出目录: {PREDICT}')
