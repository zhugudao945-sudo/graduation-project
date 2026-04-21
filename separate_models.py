"""
分组建模脚本：温度(9特征) + 气体(6特征) 分别独立训练
保持原 MinMax 归一化，每个组独立调参，最后合并预测结果
"""
import os
import random
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from datetime import datetime
from keras.models import Sequential
from keras.models import load_model
from keras.layers import Dense, Flatten, RepeatVector
from keras.layers import Conv1D, MaxPooling1D
from keras.layers import LSTM, GRU
from keras.layers import Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

mpl.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

def setup_seed(seed=21):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

setup_seed(21)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print('GPU:', gpus[0])
        # Enable XLA JIT compilation for faster GPU utilization
        tf.config.optimizer.set_jit(True)
        # Enable mixed precision training (TF 2.x style)
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print('Mixed precision (float16) and XLA JIT enabled')
    except RuntimeError as e:
        print('GPU error:', e)
else:
    print('No GPU detected.')

# ==================== 数据加载 ====================
path = r'E:\毕设\数据.csv'
OUTPUT_BASE_DIR = os.path.join(os.path.dirname(path), 'outputs')
RUN_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, datetime.now().strftime('%Y%m%d_%H%M%S'))
MODEL_DIR = os.path.join(RUN_OUTPUT_DIR, 'model')
LOSS_DIR = os.path.join(RUN_OUTPUT_DIR, 'data_loss')
PREDICT_DIR = os.path.join(RUN_OUTPUT_DIR, 'data_predict')
FIGURE_DIR = os.path.join(RUN_OUTPUT_DIR, 'figures')
for folder in [RUN_OUTPUT_DIR, MODEL_DIR, LOSS_DIR, PREDICT_DIR, FIGURE_DIR]:
    os.makedirs(folder, exist_ok=True)
print('Output:', RUN_OUTPUT_DIR)

df1 = pd.read_csv(path, encoding='gbk')
for j in range(len(df1.columns)):
    df1.iloc[:, j] = df1.iloc[:, j].fillna(df1.iloc[:, j].mean())

# ==================== MinMax 归一化（保持原方案） ====================
df1_np = np.array(df1)
df_Max_list, df_Min_list = [], []
for i in range(1, df1_np.shape[1]):
    df_Max_list.append(max(df1_np[:, i]))
    df_Min_list.append(min(df1_np[:, i]))
    df1_np[:, i] = (df1_np[:, i] - df_Min_list[-1]) / (df_Max_list[-1] - df_Min_list[-1])
df_Max = np.array(df_Max_list)
df_Min = np.array(df_Min_list)

# ==================== 特征分组 ====================
# 原始数据列（去除时间后）: 1-9=温度, 9-14=CO/C2H4
TEMP_INDICES   = list(range(0, 9))   # 温度: 索引0-8（共9个）
GAS_INDICES    = list(range(9, 15))  # 气体: 索引9-14（共6个）
ALL_INDICES    = list(range(15))     # 全部: 索引0-14（共15个）

print(f'Temperature features: {TEMP_INDICES.__len__()}')
print(f'Gas features:        {GAS_INDICES.__len__()}')

# ==================== 数据集划分 ====================
ratio = 0.9
datatrain = df1_np[0:int(len(df1_np) * ratio)]
datatest  = df1_np[int(len(df1_np) * ratio):]

def create_dataset(data, time_step, feature_indices):
    X, Y, time_final = [], [], []
    time = data[:, 0]
    lenth = data.shape[0] - time_step
    i = 0
    while i < lenth:
        if i + time_step < lenth and time[i + time_step] < time[i]:
            i = i + time_step
        x, y = [], []
        for j in range(i, i + time_step):
            xi = [data[j, k+1] for k in range(data.shape[1]-1)]
            x.append(xi)
        for l in feature_indices:
            y.append(data[i + time_step, l+1])
        time_final.append(time[i + time_step])
        X.append(x)
        Y.append(y)
        i += 1
    return np.array(X), np.array(Y), time_final

time_step = 10
train_x_all, _, _ = create_dataset(datatrain, time_step, ALL_INDICES)
test_x_all, _, _  = create_dataset(datatest,  time_step, ALL_INDICES)
train_y_temp = train_x_all[:, :, TEMP_INDICES][:, -1, :]  # 不对，直接从 datatrain 取
test_y_temp = test_x_all[:, :, TEMP_INDICES][:, -1, :]

# 重新用全量数据构造Y
def create_dataset_v2(data, time_step, feature_indices):
    """feature_indices: 基于原始15特征的索引(0~14)"""
    X, Y, time_final = [], [], []
    time_col = data[:, 0]
    n_features = data.shape[1] - 1  # 去掉时间列
    lenth = data.shape[0] - time_step
    i = 0
    while i < lenth:
        if i + time_step < lenth and time_col[i + time_step] < time_col[i]:
            i = i + time_step
        x, y = [], []
        for j in range(i, i + time_step):
            xi = [data[j, k] for k in range(1, n_features + 1)]
            x.append(xi)
        for l in feature_indices:
            y.append(data[i + time_step, l + 1])
        time_final.append(time_col[i + time_step])
        X.append(x)
        Y.append(y)
        i += 1
    return np.array(X), np.array(Y), time_final

# 用全量数据重新生成
all_data_for_Y = df1_np.copy()
train_x, train_y_all, _ = create_dataset_v2(datatrain, time_step, ALL_INDICES)
test_x,  test_y_all,  _ = create_dataset_v2(datatest,  time_step, ALL_INDICES)

train_y_temp = train_y_all[:, TEMP_INDICES]
train_y_gas  = train_y_all[:, GAS_INDICES]
test_y_temp  = test_y_all[:, TEMP_INDICES]
test_y_gas   = test_y_all[:, GAS_INDICES]

n_temp = len(TEMP_INDICES)   # 9
n_gas  = len(GAS_INDICES)   # 6

print(f'X shape: train={train_x.shape}, test={test_x.shape}')
print(f'Y temp shape: train={train_y_temp.shape}, test={test_y_temp.shape}')
print(f'Y gas shape:  train={train_y_gas.shape},  test={test_y_gas.shape}')


# ==================== 训练函数 ====================
def build_train(model_name, train_x, train_y, test_x, test_y,
                n_out, epochs, batch_size,
                checkpoint_name, reduce_lr_patience=200):
    """通用训练函数"""
    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                       .shuffle(buffer_size=4096) \
                       .batch(batch_size) \
                       .prefetch(tf.data.AUTOTUNE)
    test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                       .batch(batch_size) \
                       .prefetch(tf.data.AUTOTUNE)

    model = Sequential()

    if model_name == 'gru_temp':
        model.add(GRU(80, return_sequences=True, recurrent_dropout=0.1,
                       input_shape=(train_x.shape[1], train_x.shape[2])))
        model.add(Dropout(0.3))
        model.add(GRU(50, return_sequences=False, recurrent_dropout=0.1))
        model.add(Dropout(0.3))
        model.add(Dense(30, activation='relu'))
        model.add(Dense(n_out, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.001))

    elif model_name == 'lstm_temp':
        model.add(LSTM(80, return_sequences=True, recurrent_dropout=0.1,
                       input_shape=(train_x.shape[1], train_x.shape[2])))
        model.add(Dropout(0.3))
        model.add(LSTM(50, return_sequences=False, recurrent_dropout=0.1))
        model.add(Dropout(0.3))
        model.add(Dense(30, activation='relu'))
        model.add(Dense(n_out, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.001))

    elif model_name == 'cnnlstm_gas':
        model.add(Conv1D(64, 1, padding='same', activation='relu',
                          input_shape=(train_x.shape[1], train_x.shape[2])))
        model.add(MaxPooling1D(1))
        model.add(Conv1D(64, 1, padding='same', activation='relu'))
        model.add(MaxPooling1D(1))
        model.add(Flatten())
        model.add(RepeatVector(1))
        model.add(LSTM(100, return_sequences=True, recurrent_dropout=0.1))
        model.add(Dropout(0.4))
        model.add(LSTM(80, return_sequences=False, recurrent_dropout=0.1))
        model.add(Dropout(0.4))
        model.add(Dense(40, activation='relu'))
        model.add(Dense(n_out, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.001))

    elif model_name == 'gru_gas':
        model.add(GRU(100, return_sequences=True, recurrent_dropout=0.1,
                       input_shape=(train_x.shape[1], train_x.shape[2])))
        model.add(Dropout(0.3))
        model.add(GRU(80, return_sequences=False, recurrent_dropout=0.1))
        model.add(Dropout(0.3))
        model.add(Dense(50, activation='relu'))
        model.add(Dense(n_out, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.001))

    model.summary()

    ckpt_path = os.path.join(MODEL_DIR, checkpoint_name)
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor='val_loss', verbose=2,
                       save_best_only=True, mode='min', save_weights_only=False),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=reduce_lr_patience,
                          verbose=2, mode='min', min_lr=1e-6)
    ]

    history = model.fit(train_ds, epochs=epochs,
                        validation_data=test_ds, verbose=2, shuffle=False,
                        callbacks=callbacks)
    return model, history


# ==================== 训练温度组 ====================
print('\n' + '='*70)
print('  训练温度组模型 (9 features)')
print('='*70)

for name, epochs, batch in [('gru_temp', 2000, 256), ('lstm_temp', 2000, 256)]:
    print(f'\n--- {name} ---')
    _, history = build_train(
        model_name=name,
        train_x=train_x, train_y=train_y_temp,
        test_x=test_x,  test_y=test_y_temp,
        n_out=n_temp, epochs=epochs, batch_size=batch,
        checkpoint_name=f'{name}_best.keras',
        reduce_lr_patience=200
    )
    model_path = os.path.join(MODEL_DIR, f'{name}_model.keras')
    tf.keras.models.save_model(tf.keras.models.load_model(
        os.path.join(MODEL_DIR, f'{name}_best.keras')), model_path)
    pd.DataFrame(history.history['loss']).to_csv(
        os.path.join(LOSS_DIR, f'loss_{name}.csv'), index=False)
    plt.figure()
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title(f'{name} Loss')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'{name}_loss.png'), dpi=150)
    print(f'{name} DONE')


# ==================== 训练气体组 ====================
print('\n' + '='*70)
print('  训练气体组模型 (6 features)')
print('='*70)

for name, epochs, batch in [('cnnlstm_gas', 3000, 256), ('gru_gas', 3000, 256)]:
    print(f'\n--- {name} ---')
    _, history = build_train(
        model_name=name,
        train_x=train_x, train_y=train_y_gas,
        test_x=test_x,  test_y=test_y_gas,
        n_out=n_gas, epochs=epochs, batch_size=batch,
        checkpoint_name=f'{name}_best.keras',
        reduce_lr_patience=300
    )
    model_path = os.path.join(MODEL_DIR, f'{name}_model.keras')
    tf.keras.models.save_model(tf.keras.models.load_model(
        os.path.join(MODEL_DIR, f'{name}_best.keras')), model_path)
    pd.DataFrame(history.history['loss']).to_csv(
        os.path.join(LOSS_DIR, f'loss_{name}.csv'), index=False)
    plt.figure()
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title(f'{name} Loss')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'{name}_loss.png'), dpi=150)
    print(f'{name} DONE')


# ==================== 评估 & 合并结果 ====================
print('\n' + '='*70)
print('  评估 — 合并分组建模结果')
print('='*70)

df_orig = pd.read_csv(path, encoding='gbk')
feature_names = [c for c in df_orig.columns if c != '时间']

# 反归一化
def reverse_normalize(y_norm, max_arr, min_arr):
    return y_norm * (max_arr - min_arr) + min_arr

# 加载最好的温度模型
best_temp_name = 'gru_temp'
temp_model = load_model(os.path.join(MODEL_DIR, f'{best_temp_name}_best.keras'))

# 加载最好的气体模型
best_gas_name = 'cnnlstm_gas'
gas_model = load_model(os.path.join(MODEL_DIR, f'{best_gas_name}_best.keras'))

# 预测
for sname, x, y_all in [('train', train_x, train_y_all), ('test', test_x, test_y_all)]:
    pred_temp = temp_model.predict(x, verbose=0)
    pred_gas  = gas_model.predict(x, verbose=0)

    # 合并
    pred_all = np.zeros_like(y_all)
    for i, idx in enumerate(TEMP_INDICES):
        pred_all[:, idx] = pred_temp[:, i]
    for i, idx in enumerate(GAS_INDICES):
        pred_all[:, idx] = pred_gas[:, i]

    # 反归一化到原始尺度
    pred_rev = reverse_normalize(pred_all, df_Max, df_Min)
    y_rev    = reverse_normalize(y_all,      df_Max, df_Min)

    # 保存
    pd.DataFrame(pred_rev).to_csv(
        os.path.join(PREDICT_DIR, f'predt_separate_{sname}.csv'),
        index=False, encoding='utf-8')
    pd.DataFrame(y_rev).to_csv(
        os.path.join(PREDICT_DIR, f'mesure_{sname}.csv'),
        index=False, encoding='utf-8')

    # 计算指标
    mae  = np.mean(np.abs(y_rev - pred_rev))
    mse  = np.mean((y_rev - pred_rev)**2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_rev - pred_rev)**2)
    ss_tot = np.sum((y_rev - y_rev.mean(axis=0))**2)
    r2 = 1 - ss_res / (ss_tot + 1e-12)

    print(f'\n  [{sname.upper()}] Combined MAE={mae:.4f}  MSE={mse:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}')

    # 分组指标
    for group_name, indices in [('Temperature', TEMP_INDICES), ('Gas', GAS_INDICES)]:
        mae_g  = np.mean(np.abs(y_rev[:, indices] - pred_rev[:, indices]))
        mse_g  = np.mean((y_rev[:, indices] - pred_rev[:, indices])**2)
        rmse_g = np.sqrt(mse_g)
        ss_res_g = np.sum((y_rev[:, indices] - pred_rev[:, indices])**2)
        ss_tot_g = np.sum((y_rev[:, indices] - y_rev[:, indices].mean(axis=0))**2)
        r2_g = 1 - ss_res_g / (ss_tot_g + 1e-12)
        print(f'    {group_name}: MAE={mae_g:.4f}  RMSE={rmse_g:.4f}  R2={r2_g:.4f}')

    # Per-feature
    print(f'\n  [{sname.upper()} per-feature RMSE]')
    print(f'  {"Feature":<12} {"Range":>14} {"RMSE":>10} {"MAE":>10} {"R2":>10}')
    print(f'  {"-"*50}')
    feat_data = []
    for i, fname in enumerate(feature_names):
        t = y_rev[:, i]
        p = pred_rev[:, i]
        rmse_f = np.sqrt(np.mean((t - p)**2))
        mae_f  = np.mean(np.abs(t - p))
        ss_res_f = np.sum((t - p)**2)
        ss_tot_f = np.sum((t - t.mean())**2)
        r2_f = 1 - ss_res_f / (ss_tot_f + 1e-12)
        feat_data.append((fname, t.min(), t.max(), rmse_f, mae_f, r2_f))
    feat_data.sort(key=lambda x: x[3], reverse=True)
    for fname, vmin, vmax, rmse_f, mae_f, r2_f in feat_data:
        print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {rmse_f:>10.4f} {mae_f:>10.4f} {r2_f:>10.4f}')

print('\n  Done. Output:', RUN_OUTPUT_DIR)
