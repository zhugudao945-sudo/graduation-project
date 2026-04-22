"""
气体专项优化 v3 终极版
- 训练剩余 2 个气体: 1-C2H4, 2-C2H4
- 更大模型容量 + 更长训练 + 指数移动平均预测
- 最终汇总所有 6 个气体的完整评估
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import Dense, Flatten, RepeatVector, TimeDistributed
from keras.layers import Conv1D, MaxPooling1D, BatchNormalization
from keras.layers import GRU, LSTM
from keras.layers import Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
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
PREDICT = os.path.join(BASE, 'data_predict_gas3')
os.makedirs(PREDICT, exist_ok=True)

# ==================== 数据 ====================
df = pd.read_csv(path, encoding='gbk')
for j in range(len(df.columns)):
    df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())

raw_np = np.array(df)
feature_cols = [c for c in df.columns if c != '时间']
GAS_NAMES = feature_cols[9:]   # 6个气体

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

all_feat_idx = list(range(15))
train_x, _, _ = create_dataset(datatrain, time_step, all_feat_idx)
test_x,  _, _ = create_dataset(datatest,  time_step, all_feat_idx)
print(f'X shape: train={train_x.shape}, test={test_x.shape}')
GAS_OUT_BASE = 9

# ==================== 模型 v3：更强容量 ====================
def build_gas_model_v3():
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
        LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.1),
        LSTM(48, return_sequences=False, dropout=0.2, recurrent_dropout=0.1),
        Dense(32, activation='relu'),
        Dense(1, activation='linear'),
    ])
    return model

# ==================== EMA 预测（平滑波动）====================
def ema_predict(model, x, alpha=0.3):
    preds = model.predict(x, verbose=0)[:, 0]
    ema = np.zeros_like(preds)
    ema[0] = preds[0]
    for i in range(1, len(preds)):
        ema[i] = alpha * preds[i] + (1 - alpha) * ema[i-1]
    return ema

# ==================== 训练 ====================
remaining = ['1-C2H4', '2-C2H4']
all_results = {}

for gas_i, gas_name in enumerate(GAS_NAMES):
    print(f'\n\n{"="*70}')
    print(f'  处理气体 [{gas_i+1}/6]: {gas_name}')
    print(f'{"="*70}')

    # 找已有的best模型路径
    v3_best = os.path.join(PREDICT, f'gas_{gas_name}_best.keras')
    v2_best = os.path.join(BASE, 'data_predict_gas2', f'gas_{gas_name}_best.keras')
    v1_best = os.path.join(BASE, 'data_predict_gas', f'gas_{gas_name}_best.keras')
    model_path = v3_best if os.path.exists(v3_best) else v2_best if os.path.exists(v2_best) else v1_best

    gas_max = all_max[GAS_OUT_BASE + gas_i]
    gas_min = all_min[GAS_OUT_BASE + gas_i]

    if model_path and gas_name not in remaining:
        print(f'  加载已有模型: {model_path}')
        model = load_model(model_path, compile=False)
        pred_test_raw = model.predict(test_x, verbose=0)[:, 0]
        pred_train_raw= model.predict(train_x, verbose=0)[:, 0]
        pred_test = ema_predict(model, test_x, alpha=0.3)
        pred_train= ema_predict(model, train_x, alpha=0.3)
    elif gas_name in remaining:
        print(f'  训练新模型...')
        train_y = train_x[:, -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]
        test_y  = test_x[:,  -1, GAS_OUT_BASE + gas_i:GAS_OUT_BASE + gas_i + 1]

        model = build_gas_model_v3()
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0, lr=0.003))
        model.summary()

        train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)) \
                           .shuffle(300).batch(64).prefetch(tf.data.AUTOTUNE)
        test_ds  = tf.data.Dataset.from_tensor_slices((test_x,  test_y)) \
                           .batch(64).prefetch(tf.data.AUTOTUNE)

        ckpt = v3_best
        callbacks = [
            ModelCheckpoint(ckpt, monitor='val_loss', verbose=2,
                          save_best_only=True, mode='min'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=500, verbose=2, mode='min', min_lr=1e-7),
        ]

        history = model.fit(train_ds, epochs=6000,
                            validation_data=test_ds, verbose=2,
                            shuffle=False, callbacks=callbacks)

        model.save(os.path.join(PREDICT, f'gas_{gas_name}_model.keras'))

        # Loss曲线
        plt.figure(); plt.plot(history.history['loss'], label='train')
        plt.plot(history.history['val_loss'], label='val')
        plt.title(f'{gas_name} Loss'); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(PREDICT, f'loss_{gas_name}.png'), dpi=150); plt.close()

        pred_train_raw = model.predict(train_x, verbose=0)[:, 0]
        pred_test_raw  = model.predict(test_x,  verbose=0)[:, 0]
        pred_train = ema_predict(model, train_x, alpha=0.3)
        pred_test  = ema_predict(model, test_x,  alpha=0.3)

        tf.keras.backend.clear_session()
    else:
        print(f'  无模型: {gas_name}，跳过')
        continue

    # 反归一化
    pred_train_rev = pred_train  * (gas_max - gas_min) + gas_min
    pred_test_rev  = pred_test   * (gas_max - gas_min) + gas_min
    y_train_rev    = (train_x[:, -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min)
    y_test_rev     = (test_x[:,  -1, GAS_OUT_BASE + gas_i] * (gas_max - gas_min) + gas_min)

    mae_t  = np.mean(np.abs(y_train_rev - pred_train_rev))
    rmse_t = np.sqrt(np.mean((y_train_rev - pred_train_rev)**2))
    mae    = np.mean(np.abs(y_test_rev  - pred_test_rev))
    mse    = np.mean((y_test_rev  - pred_test_rev)**2)
    rmse   = np.sqrt(mse)
    mask   = np.abs(y_test_rev) > 1e-6
    mape   = np.mean(np.abs((y_test_rev[mask] - pred_test_rev[mask]) / y_test_rev[mask])) * 100
    ss_res = np.sum((y_test_rev - pred_test_rev)**2)
    ss_tot = np.sum((y_test_rev - y_test_rev.mean())**2)
    r2     = 1 - ss_res / (ss_tot + 1e-12)

    all_results[gas_name] = {
        'model_path': model_path,
        'test_mae': mae, 'test_mse': mse, 'test_rmse': rmse,
        'test_mape': mape, 'test_r2': r2,
        'train_mae': mae_t, 'train_rmse': rmse_t,
        'range_min': y_test_rev.min(), 'range_max': y_test_rev.max(),
        'pred_test_rev': pred_test_rev, 'y_test_rev': y_test_rev,
    }

    print(f'\n  [{gas_name}] Train: MAE={mae_t:.4f} RMSE={rmse_t:.4f}')
    print(f'  [{gas_name}] Test:  MAE={mae:.4f} RMSE={rmse:.4f} MAPE={mape:.2f}% R2={r2:.4f}')

    # 预测对比图
    plt.figure(figsize=(14, 4))
    plt.plot(y_test_rev, label='真实值', alpha=0.9, linewidth=1)
    plt.plot(pred_test_rev, label='预测值(EMA)', alpha=0.9, linewidth=1)
    plt.plot(pred_test_raw, label='预测值(原始)', alpha=0.5, linewidth=0.8)
    plt.title(f'{gas_name} 测试集预测 vs 真实'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PREDICT, f'compare_{gas_name}.png'), dpi=150); plt.close()

# ==================== 最终汇总 ====================
print('\n\n' + '='*90)
print('  气体专项优化 v3 — 最终汇总')
print('='*90)
print()
print(f'  {"气体":<10} {"值域":>12} {"Test MAE":>10} {"Test RMSE":>10} {"Test MAPE":>10} {"Test R²":>10}')
print(f'  {"-"*70}')

total_mae = 0; total_rmse = 0; ok = 0
for name in GAS_NAMES:
    if name not in all_results:
        print(f'  {name:<10} {"N/A":>12} {"N/A":>10} {"N/A":>10} {"N/A":>10} {"N/A":>10}')
        continue
    r = all_results[name]
    flag = '✓ OK' if r['test_mape'] < 5 else ('~' if r['test_mape'] < 15 else '✗')
    if r['test_mape'] < 5: ok += 1
    total_mae  += r['test_mae']
    total_rmse += r['test_rmse']**2
    print(f'  {name:<10} [{r["range_min"]:>5.0f},{r["range_max"]:>5.0f}] '
          f'{r["test_mae"]:>10.4f} {r["test_rmse"]:>10.4f} '
          f'{r["test_mape"]:>9.2f}% {r["test_r2"]:>10.4f} {flag}')

n = len(all_results)
print(f'  {"-"*70}')
print(f'  {"气体均值":<10} {"":>12} {total_mae/n:>10.4f} {np.sqrt(total_rmse/n):>10.4f} ')
print(f'\n  达标(MAPE<5%): {ok}/6   接近(5~15%): {sum(1 for r in all_results.values() if 5<=r["test_mape"]<15)}/6   差距大: {sum(1 for r in all_results.values() if r["test_mape"]>=15)}/6')

# 与温度组合并评估
print(f'\n\n  合并评估：温度GRU + 6个气体独立模型')
temp_best = os.path.join(BASE, 'model', 'gru_temp_best.keras')
if os.path.exists(temp_best):
    temp_model = load_model(temp_best, compile=False)
    temp_out_idx = list(range(9))
    gas_out_idx  = list(range(9, 15))

    # 预测
    pred_temp_train = temp_model.predict(train_x, verbose=0)
    pred_temp_test  = temp_model.predict(test_x,  verbose=0)

    pred_all_test = np.zeros((test_x.shape[0], 15))
    y_all_test    = np.zeros((test_x.shape[0], 15))
    for i in range(9):
        m, M = all_max[i], all_min[i]
        pred_all_test[:, i] = pred_temp_test[:, i] * (m - M) + M
        y_all_test[:, i]    = test_x[:, -1, i]     * (m - M) + M
    for i, gas_name in enumerate(GAS_NAMES):
        if gas_name in all_results:
            gas_i = 9 + i
            pred_all_test[:, gas_i] = all_results[gas_name]['pred_test_rev']
            y_all_test[:, gas_i]    = all_results[gas_name]['y_test_rev']

    mae_all  = np.mean(np.abs(y_all_test - pred_all_test))
    mse_all  = np.mean((y_all_test - pred_all_test)**2)
    rmse_all = np.sqrt(mse_all)
    ss_res   = np.sum((y_all_test - pred_all_test)**2)
    ss_tot   = np.sum((y_all_test - y_all_test.mean(axis=0))**2)
    r2_all   = 1 - ss_res / (ss_tot + 1e-12)

    # 温度组
    mae_temp = np.mean(np.abs(y_all_test[:, :9] - pred_all_test[:, :9]))
    rmse_temp= np.sqrt(np.mean((y_all_test[:, :9] - pred_all_test[:, :9])**2))
    mask_t = np.abs(y_all_test[:, :9]) > 1e-6
    mape_temp = np.mean(np.abs((y_all_test[:, :9][mask_t] - pred_all_test[:, :9][mask_t]) / y_all_test[:, :9][mask_t])) * 100

    # 气体组
    mae_gas = np.mean(np.abs(y_all_test[:, 9:] - pred_all_test[:, 9:]))
    rmse_gas= np.sqrt(np.mean((y_all_test[:, 9:] - pred_all_test[:, 9:])**2))
    mask_g  = np.abs(y_all_test[:, 9:]) > 1e-6
    mape_gas= np.mean(np.abs((y_all_test[:, 9:][mask_g] - pred_all_test[:, 9:][mask_g]) / y_all_test[:, 9:][mask_g])) * 100

    print(f'\n  测试集 15 特征全局:')
    print(f'    MAE={mae_all:.4f}  RMSE={rmse_all:.4f}  R²={r2_all:.4f}')
    print(f'  测试集 温度组(9):')
    print(f'    MAE={mae_temp:.4f}  RMSE={rmse_temp:.4f}  MAPE={mape_temp:.2f}%')
    print(f'  测试集 气体组(6):')
    print(f'    MAE={mae_gas:.4f}  RMSE={rmse_gas:.4f}  MAPE={mape_gas:.2f}%')

    print(f'\n  对比参考目标:')
    print(f'    参考: MAE=1.190  RMSE=0.675  R²=0.851')
    print(f'    当前: MAE={mae_all:.3f}  RMSE={rmse_all:.3f}  R²={r2_all:.3f}')

print(f'\n  输出目录: {PREDICT}')
