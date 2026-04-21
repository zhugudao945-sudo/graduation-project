import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

base = r'E:\毕设\outputs\20260421_005809'
df = pd.read_csv(r'E:\毕设\数据.csv', encoding='gbk')
feature_names = [c for c in df.columns if c != '时间']

models = ['cnnlstm', 'cnn', 'bp', 'lstm', 'gru']
ref_rmse = 0.675
ref_mae  = 1.190
ref_r2   = 0.851

print('=' * 80)
print('  参考目标 (per-feature): RMSE=%.3f  MAE=%.3f  R2=%.3f' % (ref_rmse, ref_mae, ref_r2))
print('=' * 80)

for sname, _ in [('test', 'test'), ('train', 'train')]:
    true_df = pd.read_csv(f'{base}/data_predict/mesure_{sname}.csv')
    true = true_df.iloc[:, 1:].values

    print(f'\n\n{"="*80}')
    print(f'  【{sname.upper()} SET — Per-feature RMSE (sorted worst-first)】')
    print(f'{"="*80}')
    print(f'\n  {"Model":<10}', end='')
    for fname in feature_names:
        short = fname[:6]
        print(f' {short:>7}', end='')
    print(f' {"AVG":>7}')

    print(f'  {"-"*120}')

    for m in models:
        pred_df = pd.read_csv(f'{base}/data_predict/predt_{m}_{sname}.csv')
        pred = pred_df.iloc[:, 1:].values
        rmses = []
        for i in range(true.shape[1]):
            rmse = np.sqrt(np.mean((true[:, i] - pred[:, i])**2))
            rmses.append(rmse)
        avg = np.mean(rmses)
        print(f'  {m:<10}', end='')
        for r in rmses:
            flag = '*' if r <= ref_rmse else ('~' if r <= ref_rmse * 2 else '#')
            print(f' {r:>6.2f}{flag}', end='')
        print(f' {avg:>7.2f}')

    print(f'  {"REF":<10}', end='')
    for _ in feature_names:
        print(f' {ref_rmse:>6.2f} ', end='')
    print(f' {ref_rmse:>7.2f}')

    print(f'\n  * = within target  ~ = within 2x target  # = more than 2x target')

    print(f'\n  [Per-feature MAPE (%%) — TEST SET]')
    if sname == 'test':
        print(f'  {"Feature":<12} {"Range":>14} {"BestMAPE":>9} {"BestModel":>10} {"Status":>8}')
        print(f'  {"-"*57}')
        feat_data = []
        for i, fname in enumerate(feature_names):
            t = true[:, i]
            best_mape = float('inf')
            best_model = ''
            for m in models:
                pred_df = pd.read_csv(f'{base}/data_predict/predt_{m}_{sname}.csv')
                p = pred_df.iloc[:, 1:].values[:, i]
                mask = np.abs(t) > 1e-6
                if mask.sum() > 0:
                    mape = np.mean(np.abs((t[mask] - p[mask]) / t[mask])) * 100
                else:
                    mape = 0
                if mape < best_mape:
                    best_mape = mape
                    best_model = m
            vs_ref_mape = 10.0
            status = 'OK' if best_mape <= vs_ref_mape else ('NEAR' if best_mape <= vs_ref_mape * 2 else 'FAR')
            feat_data.append((fname, t.min(), t.max(), best_mape, best_model, status))
        feat_data.sort(key=lambda x: x[3], reverse=True)
        for fname, vmin, vmax, bm, bm_name, status in feat_data:
            print(f'  {fname:<12} [{vmin:>6.1f},{vmax:>6.1f}] {bm:>8.2f}% {bm_name:<10} {status:>8}')

print(f'''

================================================================================
  核心问题：误差来源分析
================================================================================

  当前测试集 RMSE ≈ 40 (全局平均)，参考目标 ≈ 0.675 (per-feature)

  各特征误差百分比（MAPE）分析：
  - 温度测点2/6/9: MAPE < 1%% → 已经达标
  - 温度测点3/4/5/7/8: MAPE 2~6%% → 接近目标
  - 温度测点1: MAPE 3~11%% → 部分模型达标
  - CO/C2H4: MAPE 9~135%% → 严重拖累整体

  ★ 根本原因：CO/C2H4 气体浓度值域跨度极大（0~2875），
    即使相对误差较小（10%%），绝对误差也达 ~200，
    在全局平均时被大数值特征主导。

  优化方案（按效果/改动量排序）：

  [最推荐] 方案A — Per-feature 加权 MSE Loss
    weight_i = 1 / feature_std_i
    → 每个特征对 loss 的贡献归一化，大/小值特征平等竞争

  [推荐] 方案B — 温度/气体分组建模
    温度特征(9个)单独一个模型，气体特征(6个)单独一个模型
    → 物理意义清晰，各自调参更灵活

  [可行] 方案C — 降低学习率 + 更多 epochs + AdamW
    当前训练 1000 epochs 仍有余量，降低 lr 到 5e-4，
    改用 AdamW 优化器（自适应权重衰减），减少过拟合

  [彻底] 方案D — 数据层面改进
    对气体特征做 log 变换（用安全的 np.log1p，训练后 np.expm1 还原）
    → 压缩动态范围，让小值特征不被淹没

  当前模型已能区分 温度 vs 气体 的误差层级，
  进一步压低误差需要从 Loss 函数设计或模型架构入手。
''')
