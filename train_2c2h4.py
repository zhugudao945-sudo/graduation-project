"""
只训练 2-C2H4 模型（最后一块）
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
PREDICT = os.path.join(BASE, 'data_predict_gas4')

df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())

raw_np = np.array(df)
GAS_NAMES = [c for c in df.columns if c != '时间'][9:]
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
print(f'train={train_x.shape} test={test_x.shape}')

gas_i = list(GAS_NAMES).index('2-C2H4')
print(f'\n训练 2-C2H4 (index={gas_i})')

train_y = train_x[:, -1, 9+gas_i:9+gas_i+1]
test_y  = test_x[:,  -1, 9+gas_i:9+gas_i+1]

model = Sequential([
    Conv1D(48, 3, padding='same', activation='relu',
           input_shape=(train_x.shape[1], train_x.shape[2])),
    BatchNormalization(), MaxPooling1D(1),
    Conv1D(48, 3, padding='same', activation='relu'),
    BatchNormalization(), MaxPooling1D(1),
    Flatten(), RepeatVector(1),
    GRU(64, return_sequences=True, recurrent_dropout=0.1),
    Dropout(0.3),
    GRU(32, return_sequences=False, recurrent_dropout=0.1),
    Dropout(0.3),
    Dense(20, activation='relu'),
    Dense(1, activation='linear'),
])
model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.002))
model.summary()

train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(300).batch(64).prefetch(tf.data.AUTOTUNE)
test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)).batch(64).prefetch(tf.data.AUTOTUNE)

ckpt = os.path.join(PREDICT, 'gas_2-C2H4_best.keras')
callbacks = [
    ModelCheckpoint(ckpt, monitor='val_loss', verbose=2, save_best_only=True, mode='min'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=500, verbose=2, mode='min', min_lr=1e-6)
]

history = model.fit(train_ds, epochs=6000, validation_data=test_ds, verbose=2, shuffle=False, callbacks=callbacks)
model.save(os.path.join(PREDICT, 'gas_2-C2H4_model.keras'))

# 评估
def ema_predict(preds, alpha=0.3):
    ema = np.zeros_like(preds, dtype=np.float64)
    ema[0] = preds[0]
    for i in range(1, len(preds)):
        ema[i] = alpha * preds[i] + (1 - alpha) * ema[i-1]
    return ema

gas_max = all_max[9+gas_i]; gas_min = all_min[9+gas_i]
raw_test  = model.predict(test_x,  verbose=0)[:, 0].astype(np.float64)
raw_train = model.predict(train_x, verbose=0)[:, 0].astype(np.float64)
pred_test  = ema_predict(raw_test, alpha=0.3)
pred_train = ema_predict(raw_train, alpha=0.3)
pred_test_rev  = pred_test  * (gas_max - gas_min) + gas_min
pred_train_rev = pred_train * (gas_max - gas_min) + gas_min
y_test_rev     = test_y[:, 0]  * (gas_max - gas_min) + gas_min
y_train_rev    = train_y[:, 0] * (gas_max - gas_min) + gas_min

mae_t  = float(np.mean(np.abs(y_train_rev - pred_train_rev)))
rmse_t = float(np.sqrt(np.mean((y_train_rev - pred_train_rev)**2)))
mae    = float(np.mean(np.abs(y_test_rev  - pred_test_rev)))
rmse   = float(np.sqrt(np.mean((y_test_rev  - pred_test_rev)**2)))
mask   = np.abs(y_test_rev) > 1e-6
mape   = float(np.mean(np.abs((y_test_rev[mask] - pred_test_rev[mask]) / y_test_rev[mask])) * 100)
ss_res = float(np.sum((y_test_rev - pred_test_rev)**2))
ss_tot = float(np.sum((y_test_rev - y_test_rev.mean())**2))
r2     = float(1 - ss_res / (ss_tot + 1e-12))

print(f'\n  [2-C2H4] Train: MAE={mae_t:.4f} RMSE={rmse_t:.4f}')
print(f'  [2-C2H4] Test:  MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}% R2={r2:.4f}')

plt.figure(figsize=(14,4))
plt.plot(y_test_rev, label='真实值', alpha=0.9)
plt.plot(pred_test, label='预测(EMA)', alpha=0.9)
plt.plot(raw_test, label='预测(原始)', alpha=0.4)
plt.title(f'2-C2H4 测试集 MAPE={mape:.2f}%'); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(PREDICT, 'compare_2-C2H4.png'), dpi=150); plt.close()

plt.figure()
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('2-C2H4 Loss'); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(PREDICT, 'loss_2-C2H4.png'), dpi=150); plt.close()

print('\n  Done!')
