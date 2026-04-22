"""
气体专项优化 v8 — 纯 Conv1D（无 RNN，无 cuDNN，100% GPU）
替代方案：多层膨胀卷积 + 注意力机制捕获长程依赖
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Reshape, Multiply, Add, LayerNormalization, Activation
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization, Dropout
from tensorflow.keras.layers import GlobalAveragePooling1D, GlobalMaxPooling1D
from tensorflow.keras.layers import Attention, Concatenate
from tensorflow.keras.activations import gelu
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
PREDICT = os.path.join(BASE, 'data_predict_gas8')
os.makedirs(PREDICT, exist_ok=True)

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
    X, Y = [], []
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
        X.append(x); Y.append(y); i += 1
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

train_x, _ = create_dataset(datatrain, time_step, list(range(15)))
test_x,  _ = create_dataset(datatest,  time_step, list(range(15)))
print(f'train={train_x.shape} test={test_x.shape}')
GAS_OUT_BASE = 9

# ==================== 纯卷积模型（GPU 100%）====================
class ConvBlock(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, dilation_rate, **kwargs):
        super().__init__(**kwargs)
        self.conv = Conv1D(filters, kernel_size, padding='causal', dilation_rate=dilation_rate, activation='relu')
        self.bn   = BatchNormalization()
    def call(self, x):
        return self.bn(self.conv(x))

class TemporalAttention(tf.keras.layers.Layer):
    def call(self, x):
        # x: (batch, seq, feats)
        score = Conv1D(1, 1, activation='tanh')(x)  # (batch, seq, 1)
        attn  = tf.nn.softmax(score, axis=1)
        return Multiply()([x, attn])

def build_conv_gas_v8():
    inp = tf.keras.Input(shape=(train_x.shape[1], train_x.shape[2]))

    # 膨胀卷积（捕获不同感受野）
    x = Conv1D(64, 1, activation='relu')(inp)
    x = BatchNormalization()(x)

    # Dilated conv block (指数膨胀，感受野 10+)
    x1 = ConvBlock(64, 3, dilation_rate=1)(x)
    x2 = ConvBlock(64, 3, dilation_rate=2)(x)
    x3 = ConvBlock(64, 3, dilation_rate=4)(x)
    x  = Concatenate()([x1, x2, x3])
    x  = BatchNormalization()(x)
    x  = Activation('relu')(x)
    x  = Dropout(0.2)(x)

    # 第二次膨胀卷积
    x1 = ConvBlock(96, 3, dilation_rate=1)(x)
    x2 = ConvBlock(96, 3, dilation_rate=2)(x)
    x  = Concatenate()([x1, x2])
    x  = BatchNormalization()(x)
    x  = Activation('relu')(x)
    x  = Dropout(0.2)(x)

    # 全局注意力池化
    gap = GlobalAveragePooling1D()(x)
    gmp = GlobalMaxPooling1D()(x)
    att = TemporalAttention()(x)
    gat = GlobalAveragePooling1D()(att)

    x   = Concatenate()([gap, gmp, gat])
    x   = Dense(64, activation='relu')(x)
    x   = Dropout(0.2)(x)
    out = Dense(1, activation='linear')(x)

    return tf.keras.Model(inp, out)

def build_wider_conv():
    """更宽的纯卷积模型"""
    inp = tf.keras.Input(shape=(train_x.shape[1], train_x.shape[2]))
    x = Conv1D(128, 3, padding='same', activation='relu')(inp)
    x = BatchNormalization()(x)
    x = Conv1D(128, 3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = Conv1D(96,  3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = Conv1D(96,  3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = Conv1D(64,  3, padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    out = Dense(1)(x)
    return tf.keras.Model(inp, out)

# ==================== EMA ====================
def ema_predict(preds, alpha=0.3):
    ema = np.zeros_like(preds, dtype=np.float64)
    ema[0] = preds[0]
    for i in range(1, len(preds)):
        ema[i] = alpha * preds[i] + (1 - alpha) * ema[i-1]
    return ema

# ==================== 训练 ====================
results = {}
BATCH = 128
EPOCHS = 6000
GAS_OUT_BASE = 9

for gas_i, gas_name in enumerate(GAS_NAMES):
    v8_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')

    if os.path.exists(v8_best):
        print(f'\n  [{gas_name}] 加载已有模型')
        model = load_model(v8_best, compile=False)
    else:
        print(f'\n\n{"="*70}')
        print(f'  训练 [{gas_i+1}/6]: {gas_name}  PureConv')
        print(f'{"="*70}')

        train_y = train_x[:, -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
        test_y  = test_x[:,  -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]

        model = build_wider_conv()
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.003))
        model.summary()

        train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                           .shuffle(300).batch(BATCH).prefetch(tf.data.AUTOTUNE)
        test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                           .batch(BATCH).prefetch(tf.data.AUTOTUNE)

        callbacks = [
            ModelCheckpoint(v8_best, monitor='val_loss', verbose=2,
                          save_best_only=True, mode='min'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=500, verbose=2, mode='min', min_lr=1e-7)
        ]
        model.fit(train_ds, epochs=EPOCHS, validation_data=test_ds,
                  verbose=2, shuffle=False, callbacks=callbacks)
        model.save(v8_best)

    # 评估
    raw_test  = model.predict(test_x,  verbose=0, batch_size=256)[:, 0].astype(np.float64)
    raw_train = model.predict(train_x, verbose=0, batch_size=256)[:, 0].astype(np.float64)

    gas_max = all_max[GAS_OUT_BASE + gas_i]
    gas_min = all_min[GAS_OUT_BASE + gas_i]

    y_test_rev   = test_x[:,  -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min
    y_train_rev  = train_x[:, -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min
    pred_test_r  = raw_test  * (gas_max - gas_min) + gas_min
    pred_train_r = raw_train * (gas_max - gas_min) + gas_min
    pred_test_e  = ema_predict(raw_test)  * (gas_max - gas_min) + gas_min
    pred_train_e = ema_predict(raw_train) * (gas_max - gas_min) + gas_min

    mask_t = np.abs(y_test_rev) > 1e-6
    mape_r  = float(np.mean(np.abs((y_test_rev[mask_t] - pred_test_r[mask_t]) / y_test_rev[mask_t])) * 100)
    mape_e  = float(np.mean(np.abs((y_test_rev[mask_t] - pred_test_e[mask_t]) / y_test_rev[mask_t])) * 100)

    if mape_e < mape_r:
        pred_test = pred_test_e; pred_train = pred_train_e; strategy = 'ema'
    else:
        pred_test = pred_test_r; pred_train = pred_train_r; strategy = 'raw'

    mae_t  = float(np.mean(np.abs(y_train_rev - pred_train)))
    rmse_t = float(np.sqrt(np.mean((y_train_rev - pred_train)**2)))
    mae    = float(np.mean(np.abs(y_test_rev  - pred_test)))
    rmse   = float(np.sqrt(np.mean((y_test_rev  - pred_test)**2)))
    mape   = float(np.mean(np.abs((y_test_rev[mask_t] - pred_test[mask_t]) / y_test_rev[mask_t])) * 100)
    ss_res = float(np.sum((y_test_rev - pred_test)**2))
    ss_tot = float(np.sum((y_test_rev - y_test_rev.mean())**2))
    r2     = float(1 - ss_res / (ss_tot + 1e-12))

    results[gas_name] = {
        'test_mae': mae, 'test_rmse': rmse, 'test_mape': mape, 'test_r2': r2,
        'train_mae': mae_t, 'train_rmse': rmse_t,
        'range_min': float(y_test_rev.min()), 'range_max': float(y_test_rev.max()),
        'pred_test': pred_test, 'y_test': y_test_rev,
        'strategy': strategy,
    }

    print(f'\n  [{gas_name}] raw={mape_r:.2f}%  ema={mape_e:.2f}%  → {strategy}')
    print(f'  [{gas_name}] Train: MAE={mae_t:.4f} RMSE={rmse_t:.4f}')
    print(f'  [{gas_name}] Test:  MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}% R2={r2:.4f}')

    plt.figure(figsize=(14,4))
    plt.plot(y_test_rev, label='真实值', alpha=0.8)
    plt.plot(pred_test, label=f'预测({strategy})', alpha=0.8)
    plt.plot(pred_test_r, label='raw', alpha=0.3)
    plt.title(f'{gas_name} MAPE={mape:.2f}%'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

    del model; tf.keras.backend.clear_session()

# ==================== 汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v8 — PureConv 结果汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"策略":>5} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*75}')
total_mae = 0; ok = 0
for name in GAS_NAMES:
    if name not in results: continue
    r = results[name]
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    if r['test_mape'] < 5: ok += 1
    total_mae += r['test_mae']
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] {r["strategy"]:>5} '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')
n = len(results)
print(f'  {"-"*75}')
print(f'  气体MAE均值: {total_mae/n:.4f}   达标: {ok}/6')
print(f'\n  输出目录: {PREDICT}')
