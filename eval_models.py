import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import load_model

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

GAS_INDICES = list(range(9, 15))

path = r'E:\毕设\数据.csv'
df1 = pd.read_csv(path, encoding='gbk')

def my_fillnan(df):
    for j in range(len(df.columns)):
        df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())
    return df

df1 = my_fillnan(df1)
df1_np = np.array(df1, dtype=np.float64)
raw = df1_np[:, 1:].copy()
df_mean = np.mean(raw, axis=0)
df_std = np.std(raw, axis=0)
df_std[df_std == 0] = 1.0

raw[:, GAS_INDICES] = np.log1p(raw[:, GAS_INDICES])
normalized = (raw - df_mean) / df_std
df1_np[:, 1:] = normalized

ratio = 0.9
time_step = 10

def create_dataset(data):
    X, Y, time_final = [], [], []
    time = data[:, 0]
    lenth = data.shape[0] - time_step
    i = 0
    while i < lenth:
        if i + time_step < lenth and time[i + time_step] < time[i]:
            i = i + time_step
        x, y = [], []
        for j in range(i, i + time_step):
            xi = [data[j, k] for k in range(1, data.shape[1])]
            x.append(xi)
        for l in range(1, data.shape[1]):
            y.append(data[i + time_step, l])
        time_final.append(time[i + time_step])
        X.append(x)
        Y.append(y)
        i += 1
    return np.array(X), np.array(Y), time_final

train_x, train_y, _ = create_dataset(df1_np[0:int(len(df1_np) * ratio)])
test_x, test_y, _ = create_dataset(df1_np[int(len(df1_np) * ratio):])

output_dir = r'E:\毕设\outputs\20260421_111406'
os.makedirs(os.path.join(output_dir, 'data_predict'), exist_ok=True)
os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

def reverse(y, mean, std):
    result = y * std + mean
    result[:, GAS_INDICES] = np.expm1(result[:, GAS_INDICES])
    return result

models = {
    'cnnlstm': os.path.join(output_dir, 'model', 'cnnlstm_best_model.keras'),
    'cnn':     os.path.join(output_dir, 'model', 'cnn_best_model.keras'),
    'bp':      os.path.join(output_dir, 'model', 'bp_best_model.keras'),
}

for name, path_model in models.items():
    if not os.path.exists(path_model):
        print(f"  [SKIP] {name}: model not found at {path_model}")
        continue

    print(f"  Loading {name}...")
    model = load_model(path_model)

    for sname, x, y in [('train', train_x, train_y), ('test', test_x, test_y)]:
        pred = model.predict(x, verbose=0)
        pred_rev = reverse(pred, df_mean, df_std)
        y_rev   = reverse(y.copy(), df_mean, df_std)

        pred_df = pd.DataFrame(pred_rev)
        pred_df.insert(0, 'time', range(len(pred_rev)))
        pred_df.to_csv(os.path.join(output_dir, 'data_predict', f'predt_{name}_{sname}.csv'),
                       index=False, encoding='utf-8')

        true_df = pd.DataFrame(y_rev)
        true_df.insert(0, 'time', range(len(y_rev)))
        true_df.to_csv(os.path.join(output_dir, 'data_predict', f'mesure_{sname}.csv'),
                       index=False, encoding='utf-8')

        mae  = np.mean(np.abs(y_rev - pred_rev))
        mse  = np.mean((y_rev - pred_rev)**2)
        rmse = np.sqrt(mse)
        print(f"    {name} / {sname}: MAE={mae:.4f}  MSE={mse:.4f}  RMSE={rmse:.4f}")

print()
print("=" * 70)
print("  Evaluation complete! Results saved to:")
print(f"  {os.path.join(output_dir, 'data_predict')}")
print("=" * 70)
