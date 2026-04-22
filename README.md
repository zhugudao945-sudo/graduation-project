# 煤自燃预测深度学习模型

基于时间序列预测的煤自燃倾向性预测研究，使用多种深度学习架构对比实验。

## 项目简介

本项目针对煤矿开采中的煤自燃预测问题，使用多变量时间序列数据（温度、气体浓度）进行预测。对比了多种传统机器学习和深度学习模型的预测性能，并提出了优化的深度学习架构。

### 模型对比

| 模型 | 说明 |
|------|------|
| Random Forest / XGBoost | 传统机器学习模型 |
| Simple LSTM/GRU/CNN/BP | 基准深度学习模型 |
| CNN-LSTM | CNN 提取局部特征 + LSTM 建模时序 |
| CNN-LSTM-Attention | 加入注意力机制 |
| CNN-BiGRU-Attention | 双向 GRU + 注意力 |
| **TCN** | 时序卷积网络（新增）|
| **TCN-BiGRU-Attention** | TCN + 双向 GRU + 注意力（新增）|
| GasSpecialized | 专门针对气体浓度预测优化的模型 |

## 项目结构

```
.
├── .claude/                    # Claude Managed Agent 配置
│   └── agent.json              # 煤自燃预测优化助手 Agent 配置
├── config/                     # 配置模块
│   └── default_config.py       # 默认参数配置
├── tools/                      # 工具模块
│   ├── data_processor.py       # 数据处理工具
│   ├── model_optimizer.py      # 超参数优化
│   └── github_sync.py          # GitHub 同步
├── skills/                     # 文档处理技能
│   ├── pdf_handler.py          # PDF 处理
│   ├── excel_handler.py        # Excel 处理
│   └── word_handler.py         # Word 文档处理
├── utils/                      # 工具函数
│   ├── logging.py              # 日志工具
│   └── validation.py           # 验证和评估指标
├── scripts/                    # 辅助脚本
│   ├── setup_env.py            # 环境检查
│   └── validate_improvements.py # 改进验证
├── docs/                       # 项目文档
│   ├── API.md                  # API 文档
│   ├── USAGE.md                # 使用指南
│   └── OPTIMIZATION_NOTES.md   # 优化记录
├── train_multisite_forecast.py    # 传统机器学习模型训练
├── train_proposal_optimized_models.py # 深度学习模型训练
├── hyperparameter_optimization.py  # 贝叶斯超参数优化
├── visualize_forecast_results.py    # 结果可视化
├── app.py                      # Flask Web 预测应用
└── 数据.csv                    # 原始数据
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- flask

安装依赖：

```bash
pip install -r requirements-complete.txt
```

## 快速开始

### 1. 训练传统机器学习模型

```bash
python train_multisite_forecast.py --data "数据.csv"
```

### 2. 训练深度学习模型

```bash
# 训练所有模型
python train_proposal_optimized_models.py --data "数据.csv" --history-steps 10 --output-dir forecast_outputs_proposal_opt

# 只训练特定模型（如 CNN-BiGRU-Attention）
python train_proposal_optimized_models.py --data "数据.csv" --model cnn_bigru_attention
```

### 3. 超参数优化

```bash
python hyperparameter_optimization.py --data "数据.csv" --model cnn_bigru_attention --n-trials 50
```

### 4. 可视化结果

```bash
python visualize_forecast_results.py --input forecast_outputs_proposal_opt/metrics_summary.csv
```

### 5. 启动 Web 应用

```bash
python app.py
# 访问 http://localhost:5000
```

## 评估指标

我们使用四个核心评估指标：

| 指标 | 说明 | 优化目标 |
|------|------|----------|
| RMSE | 均方根误差 | 越小越好 |
| MAE | 平均绝对误差 | 越小越好 |
| R² | 决定系数 | 越大越好 (0-1) |
| MAPE | 平均绝对百分比误差 | 越小越好 |

## 当前进展（2026-04-21）

### 已完成的实验

#### 五种基础深度学习模型对比（TensorFlow/Keras）

- LSTM、GRU、CNN、BP、CNN-LSTM 五种模型对比实验
- 验证了 Dropout 正则化对不同容量模型的影响
- 详见 [docs/five_model_comparison_results.md](docs/five_model_comparison_results.md)

#### 深度学习优化模型训练（PyTorch）

- LSTM/GRU 温度预测模型（data_predict_gas）
- GasSpecialized 气体浓度预测模型（气体：CO, C2H4, 综合预测）
- 输出路径：`outputs/20260421_131131/`
- 训练了 gas_light、lstm_temp、gru_temp、cnnlstm_gas 等多组模型
- 保存了多个 `.keras` 权重文件用于后续分析

### 模型文件

| 文件 | 说明 |
|------|------|
| `outputs/20260421_131131/model/` | 各模型最终权重 |
| `outputs/20260421_131131/data_predict_gas*/` | 气体预测结果 |
| `outputs/20260421_131131/figures/` | 对比图和损失曲线 |

## 优化方向

本项目使用 **Claude Managed Agent** 持续优化，当前优化进度：

- [x] 特征工程改进（差分、滚动统计、交叉特征）
- [x] 多种模型架构实现
- [x] 加入 TCN (Temporal Convolutional Network)
- [ ] 添加 Transformer 编码器
- [x] Dropout 正则化
- [ ] L2 权重衰减调优
- [x] 提前停止策略
- [ ] 超参数贝叶斯优化
- [ ] 集成学习 / 模型堆叠

详见 [docs/OPTIMIZATION_NOTES.md](docs/OPTIMIZATION_NOTES.md)

## 使用 Managed Agent

本项目配置了 `煤自燃预测优化助手` Managed Agent，可以通过 Claude Code 启动进行持续优化：

```bash
# 在 Claude Code 中
# 工作目录切换到项目后，Agent 会自动加载
# 直接提问："分析当前代码，推荐改进方向"
```

## 数据说明

数据包含多个测点的温度读数和气体浓度（CO, C2H4 等），用于预测未来时间步的数值变化。

## 许可证

毕业项目 - 仅供学术研究使用。

## 作者

冯宝林 - 毕业论文项目
