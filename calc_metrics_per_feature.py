import os
import numpy as np
import pandas as pd

base = r'E:\毕设\outputs\20260421_005809'
df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
feature_names = [c for c in df.columns if c != '时间']
print(f'特征数: {len(feature_names)}  特征名: {feature_names}\n')

models = ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']
sets = [('train', 'train'), ('test', 'test')]

for sname, suffix in sets:
    true_df = pd.read_csv(os.path.join(base, 'data_predict', f'mesure_{sname}.csv'))
    true = true_df.iloc[:, 1:].values

    print(f'\n{"="*75}')
    print(f'  {sname.upper()} SET — 各特征指标')
    print(f'{"="*75}')

    for m in models:
        pred_df = pd.read_csv(os.path.join(base, 'data_predict', f'predt_{m}_{sname}.csv'))
        pred = pred_df.iloc[:, 1:].values

        print(f'\n  【{m.upper()}】')
        print(f'  {"特征":<12} {"MAE":>10} {"MSE":>10} {"RMSE":>10} {"MAPE":>10} {"R2":>10}')
        print(f'  {"-"*62}')

        for i, fname in enumerate(feature_names):
            t = true[:, i]
            p = pred[:, i]

            mae  = np.mean(np.abs(t - p))
            mse  = np.mean((t - p)**2)
            rmse = np.sqrt(mse)
            mask = np.abs(t) > 1e-6
            if mask.sum() > 0:
                mape = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100
            else:
                mape = np.nan
            ss_res = np.sum((t - p)**2)
            ss_tot = np.sum((t - t.mean())**2)
            r2 = 1 - ss_res / (ss_tot + 1e-12)

            mape_str = f'{mape:>8.2f}%' if not np.isnan(mape) else f'{"N/A":>9}'
            print(f'  {fname:<12} {mae:>10.4f} {mse:>10.4f} {rmse:>10.4f} {mape_str:>10} {r2:>10.4f}')

        # Overall
        mae_all = np.mean(np.abs(true - pred))
        mse_all = np.mean((true - pred)**2)
        rmse_all = np.sqrt(mse_all)
        mask_all = np.abs(true) > 1e-6
        mape_all = np.mean(np.abs((true[mask_all] - pred[mask_all]) / true[mask_all])) * 100 if mask_all.sum() > 0 else np.nan
        ss_res = np.sum((true - pred)**2)
        ss_tot = np.sum((true - true.mean(axis=0))**2)
        r2_all = 1 - np.sum(ss_res) / (np.sum(ss_tot) + 1e-12)

        mape_str = f'{mape_all:>8.2f}%' if not np.isnan(mape_all) else f'{"N/A":>9}'
        print(f'  {"-"*62}')
        print(f'  {"OVERALL":<12} {mae_all:>10.4f} {mse_all:>10.4f} {rmse_all:>10.4f} {mape_str:>10} {r2_all:>10.4f}')

print('\n')
