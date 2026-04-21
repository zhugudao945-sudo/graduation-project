import os
import numpy as np
import pandas as pd

base = r'E:\毕设\outputs\20260421_005809'
models = ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']
sets = [('train', 'train'), ('test', 'test')]

for sname, suffix in sets:
    true_df = pd.read_csv(os.path.join(base, 'data_predict', f'mesure_{sname}.csv'))
    true = true_df.iloc[:, 1:].values  # drop time col

    print(f'\n{"="*60}')
    print(f'  {sname.upper()} SET — 5 Models Evaluation')
    print(f'{"="*60}')
    print(f'  {"Model":<10} {"MAE":>12} {"MSE":>12} {"RMSE":>12} {"MAPE":>12} {"R2":>12}')
    print(f'  {"-"*70}')

    for m in models:
        pred_df = pd.read_csv(os.path.join(base, 'data_predict', f'predt_{m}_{sname}.csv'))
        pred = pred_df.iloc[:, 1:].values

        mae  = np.mean(np.abs(true - pred))
        mse  = np.mean((true - pred)**2)
        rmse = np.sqrt(mse)
        # MAPE: skip zero true values
        mask = np.abs(true) > 1e-8
        mape = np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
        ss_res = np.sum((true - pred)**2)
        ss_tot = np.sum((true - true.mean())**2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)

        print(f'  {m:<10} {mae:>12.6f} {mse:>12.6f} {rmse:>12.6f} {mape:>11.2f}% {r2:>12.6f}')

print()
