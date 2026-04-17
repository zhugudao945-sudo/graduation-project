# 使用指南

## 快速开始

### 训练传统机器学习模型

```bash
python train_multisite_forecast.py
```

### 训练深度学习模型

```bash
python train_proposal_optimized_models.py
```

### 运行超参数优化

```bash
python hyperparameter_optimization.py
```

### 可视化结果

```bash
python visualize_forecast_results.py
```

## 模型优化流程

使用 `煤自燃预测优化助手` Managed Agent 进行优化：

### 1. 代码分析

代理会自动扫描所有 Python 文件，分析：
- 代码结构问题
- 潜在的过拟合
- 数据预处理问题
- 训练循环问题

### 2. 数据预处理优化

- 异常值检测和处理
- 特征选择基于重要性
- 比较不同特征缩放方法

### 3. 模型改进

建议的改进方向：
- 添加正则化（Dropout, L1/L2）
- 调整网络架构
- 尝试先进架构（Transformer, TCN）
- 集成学习模型堆叠

### 4. 验证

每次改进后验证：
- 保持相同的训练/测试划分
- 对比 RMSE, MAE, R², MAPE
- 记录改进百分比

## 目录说明

```
.
├── config/             # 配置文件
│   └── default_config.py  # 默认参数配置
├── tools/              # 自定义工具
│   ├── data_processor.py    # 数据处理
│   ├── model_optimizer.py  # 模型优化
│   └── github_sync.py       # GitHub 同步
├── skills/             # 文档处理技能
│   ├── pdf_handler.py      # PDF 处理
│   ├── excel_handler.py    # Excel 处理
│   └── word_handler.py     # Word 处理
├── utils/              # 工具函数
│   ├── logging.py          # 日志
│   └── validation.py       # 验证
├── scripts/            # 辅助脚本
│   ├── setup_env.py        # 环境检查
│   └── validate_improvements.py  # 改进验证
├── docs/               # 文档
├── forecast_outputs*/  # 输出目录（各次实验）
├── data.csv            # 原始数据
├── train_multisite_forecast.py             # 传统模型训练
├── train_proposal_optimized_models.py     # 深度学习模型训练
└── app.py              # Flask Web 应用
```

## 评估指标

我们使用四个评估指标：

| 指标 | 说明 | 优化目标 |
|------|------|----------|
| RMSE | 均方根误差 | 越小越好 |
| MAE | 平均绝对误差 | 越小越好 |
| R² | 决定系数 | 越大越好 (0-1) |
| MAPE | 平均绝对百分比误差 | 越小越好 |

## 结果对比

使用验证脚本对比优化前后：

```bash
python scripts/validate_improvements.py \
  --original predictions_original.csv \
  --optimized predictions_optimized.csv \
  --output comparison.json
```

## Git 使用建议

- 每个逻辑更改单独提交
- 使用清晰的提交信息描述改进内容
- 在新分支上进行实验，稳定后合并到 main

## 常见问题

**Q: 训练时出现 CUDA 内存不足**
A: 减小 batch size，或者使用 CPU 训练（本项目数据集不大，CPU 训练也可接受）

**Q: 如何添加新模型？**
A: 在 `train_proposal_optimized_models.py` 中添加模型定义，保持接口一致（fit/predict）

**Q: 如何处理缺失值？**
A: 查看 `tools/data_processor.py` 中的异常值检测方法，可以基于 IQR 或 Z-score
