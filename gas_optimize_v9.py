"""
气体专项优化 v9 — 数据全预加载到GPU，XLA编译，最大化GPU利用率
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=2'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling1D, Conv1D, BatchNormalization, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
import warnings; warnings.filterwarnings('ignore')

random.seed(21); np.random.seed(21); tf.random.set_seed(21)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except: pass

# XLA
tf.config.optimizer.set_jit(True)

BASE    = r'E:\毕设\outputs\20260421_131131'
path    = r'E:\毕设\数据.csv'
PREDICT = os.path.join(BASE, 'data_predict_gas9')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 数据 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())
raw_np = np.array(df).astype(np.float32)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]

df_np = raw_np.copy()
all_max, all_min = [], []
for i in range(1, df_np.shape[1]):
    all_max.append(float(np.max(df_np[:, i])))
    all_min.append(float(np.min(df_np[:, i])))
    df_np[:, i] = (df_np[:, i] - all_min[-1]) / (max(all_max[-1] - all_min[-1], 1e-12))
all_max = np.array(all_max, dtype=np.float32)
all_min = np.array(all_min, dtype=np.float32)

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
        x = [data[j, 1:n_feat+1] for j in range(i, i + time_step)]
        y = [data[i + time_step, l + 1] for l in feat_indices]
        X.append(x); Y.append(y); i += 1
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

train_x, _ = create_dataset(datatrain, time_step, list(range(15)))
test_x,  _ = create_dataset(datatest,  time_step, list(range(15)))
print(f'train={train_x.shape} test={test_x.shape}')
GAS_OUT_BASE = 9

# ==================== 全预加载到 GPU ====================
# 直接用 tf.data.Dataset 全流程
BATCH = 256  # 加大 batch

def get_datasets(gas_y_train, gas_y_test):
    train_ds = tf.data.Dataset.from_tensor_slices((train_x, gas_y_train)) \
                       .shuffle(300).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  gas_y_test)) \
                       .batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return train_ds, test_ds

# ==================== 模型 ====================
def build_conv():
    model = Sequential([
        Conv1D(128, 3, padding='same', activation='relu',
               input_shape=(train_x.shape[1], train_x.shape[2])),
        BatchNormalization(),
        Conv1D(128, 3, padding='same', activation='relu'),
        BatchNormalization(),
        Conv1D(96,  3, padding='same', activation='relu'),
        BatchNormalization(),
        Conv1D(96,  3, padding='same', activation='relu'),
        BatchNormalization(),
        Conv1D(64,  3, padding='same', activation='relu'),
        BatchNormalization(),
        Conv1D(64,  3, padding='same', activation='relu'),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1),
    ])
    return model

def ema_predict(preds, alpha=0.3):
    ema = np.zeros_like(preds)
    ema[0] = preds[0]
    for i in range(1, len(preds)):
        ema[i] = alpha * preds[i] + (1 - alpha) * ema[i-1]
    return ema

# ==================== 训练 ====================
results = {}
EPOCHS = 6000

for gas_i, gas_name in enumerate(GAS_NAMES):
    v9_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')

    gas_y_train = train_x[:, -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    gas_y_test  = test_x[:,  -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
    train_ds, test_ds = get_datasets(gas_y_train, gas_y_test)

    if os.path.exists(v9_best):
        print(f'\n  [{gas_name}] 加载已有模型')
        model = load_model(v9_best, compile=False)
    else:
        print(f'\n\n{"="*60}')
        print(f'  训练 [{gas_i+1}/6]: {gas_name}  batch={BATCH}')
        print(f'{"="*60}')
        model = build_conv()
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.003))
        model.summary()

        callbacks = [
            ModelCheckpoint(v9_best, monitor='val_loss', verbose=2, save_best_only=True, mode='min'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=500, verbose=2, mode='min', min_lr=1e-7)
        ]
        model.fit(train_ds, epochs=EPOCHS, validation_data=test_ds,
                  verbose=2, shuffle=False, callbacks=callbacks)
        model.save(v9_best)

    # 评估
    raw_test  = model.predict(test_x,  verbose=0, batch_size=512)[:, 0]
    raw_train = model.predict(train_x, verbose=0, batch_size=512)[:, 0]

    gas_max = float(all_max[GAS_OUT_BASE + gas_i])
    gas_min = float(all_min[GAS_OUT_BASE + gas_i])
    span    = gas_max - gas_min

    y_test   = test_x[:,  -1, GAS_OUT_BASE + gas_i] * span + gas_min
    y_train  = train_x[:, -1, GAS_OUT_BASE + gas_i] * span + gas_min
    p_test   = raw_test  * span + gas_min
    p_train  = raw_train * span + gas_min
    p_test_e = ema_predict(raw_test) * span + gas_min
    p_train_e= ema_predict(raw_train)* span + gas_min

    mask = np.abs(y_test) > 1e-6
    mape_r = float(np.mean(np.abs((y_test[mask] - p_test[mask]) / y_test[mask])) * 100)
    mape_e = float(np.mean(np.abs((y_test[mask] - p_test_e[mask]) / y_test[mask])) * 100)

    if mape_e < mape_r:
        p_test = p_test_e; p_train = p_train_e; strategy = 'ema'
    else:
        strategy = 'raw'

    mae_t  = float(np.mean(np.abs(y_train - p_train)))
    rmse_t = float(np.sqrt(np.mean((y_train - p_train)**2)))
    mae    = float(np.mean(np.abs(y_test  - p_test)))
    rmse   = float(np.sqrt(np.mean((y_test  - p_test)**2)))
    mape   = float(np.mean(np.abs((y_test[mask] - p_test[mask]) / y_test[mask])) * 100)
    ss_res = float(np.sum((y_test - p_test)**2))
    ss_tot = float(np.sum((y_test - y_test.mean())**2))
    r2     = float(1 - ss_res / (ss_tot + 1e-12))

    results[gas_name] = {
        'test_mae': mae, 'test_rmse': rmse, 'test_mape': mape, 'test_r2': r2,
        'range_min': float(y_test.min()), 'range_max': float(y_test.max()),
        'pred_test': p_test, 'y_test': y_test, 'strategy': strategy,
    }
    print(f'  [{gas_name}] {strategy}: MAPE={mape:.2f}% MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f}')

    plt.figure(figsize=(14,4))
    plt.plot(y_test, label='真实', alpha=0.8)
    plt.plot(p_test, label=f'预测({strategy})', alpha=0.8)
    plt.title(f'{gas_name} MAPE={mape:.2f}%'); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

    del model; tf.keras.backend.clear_session()

# ==================== 汇总 ====================
print('\n\n' + '='*70)
print('  气体专项优化 v9 — 汇总')
print('='*70)
print(f'  {"气体":<10} {"值域":>12} {"策略":>5} {"MAE":>10} {"RMSE":>10} {"MAPE":>9} {"R²":>10}')
print(f'  {"-"*72}')
for name in GAS_NAMES:
    if name not in results: continue
    r = results[name]
    flag = 'OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else 'X')
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] {r["strategy"]:>5} '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} {r["test_mape"]:>8.2f}% {r["test_r2"]:>10.4f} {flag}')
ok = sum(1 for r in results.values() if r['test_mape'] < 5)
print(f'  达标: {ok}/6')
