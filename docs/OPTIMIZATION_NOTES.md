# 优化记录

本文件记录每次优化尝试和结果。

## 概述

项目：煤自燃预测模型
目标：通过改进代码结构和模型架构提升预测准确率

---

## 优化记录模板

每次优化使用一个新章节：

---

## YYYY-MM-DD: [优化描述]

### 改进内容

- [x] 改进点 1
- [x] 改进点 2

### 代码变化

文件 | 变化
-----|-----
`file.py` | 描述改动

### 结果对比

| 指标 | 优化前 | 优化后 | 改进 |
|------|---------|---------|-------|
| RMSE |  |  |  |
| MAE |  |  |  |
| R² |  |  |  |
| MAPE |  |  |  |

### 结论

...

---

## 2026-04-17: 添加 TCN 模型架构 + 代码清理

### 改进内容

- [x] 修复重复代码问题（重复定义的函数和类）
- [x] 添加 TCN (Temporal Convolutional Network) 模型
- [x] 添加 TCN-BiGRU-Attention 混合模型
- [x] 完成项目模块化重构（config/tools/skills/utils/scripts）
- [x] 创建完整项目文档（README, API, USAGE）

### 代码变化

文件 | 变化
-----|-----
`train_proposal_optimized_models.py` | 删除重复定义，添加 TCN 和 TCN-BiGRU-Attention 模型
`E:\毕设\.claude\agent.json` | 创建 Managed Agent 配置
`config/default_config.py` | 新建默认配置模块
`tools/*.py` | 新建 data_processor, model_optimizer, github_sync 工具
`skills/*.py` | 新建 pdf_handler, excel_handler, word_handler 技能
`utils/*.py` | 新建 logging, validation 工具
`scripts/*.py` | 新建 setup_env, validate_improvements 脚本
`docs/*.md` | 新建完整文档
`README.md` | 新建项目说明

### 新增模型说明

**TCN (Temporal Convolutional Network)**:
- 使用膨胀因果卷积捕捉长距离时序依赖
- 支持全并行计算，比 RNN 更高效
- 残差连接帮助训练深层网络

**TCN-BiGRU-Attention**:
- TCN 提取高层特征
- BiGRU 进一步建模序列依赖
- 注意力池化聚焦关键时间步
- 结合了两种架构的优点

### 结论

代码结构现在更加清晰模块化，新增了两种先进的时序预测架构可以用于对比实验。

---

## 2026-04-21: 气体浓度预测模型训练 + 温度预测模型优化

### 改进内容

- [x] LSTM 温度预测模型训练（loss_lstm_temp.csv）
- [x] GRU 温度预测模型训练（loss_gru_temp.csv）
- [x] GasSpecialized 气体浓度预测模型（loss_gas_light.csv）
- [x] 多组气体预测实验（CO, C2H4 单变量和多变量预测）
- [x] CNN-LSTM-GasSpecialized 混合模型训练
- [x] 模型保存为 Keras 格式（gas_*_best.keras, gas_*_model.keras）

### 代码变化

文件 | 变化
-----|-----
`gas_optimize_v*.py` | 新增多版本气体预测优化脚本
`train_2c2h4.py` | 新增 C2H4 气体专项训练
`gas_eval.py` | 气体预测评估脚本
`gas_final.py` | 气体预测主脚本

### 输出文件

路径 | 内容
------|------
`outputs/20260421_131131/data_loss/` | 训练损失曲线数据
`outputs/20260421_131131/data_predict_gas*/` | 各组气体预测结果
`outputs/20260421_131131/model/` | 各模型权重文件
`outputs/20260421_131131/figures/` | 预测对比图和损失曲线图

### 结论

完成了气体浓度预测和温度预测的深度学习模型训练，为后续集成学习和模型对比提供了丰富的实验基础。

---

## 当前已有优化

### 1. 数据预处理优化

- [x] 特征选择 - 基于随机森林特征重要性
- [ ] 异常值处理
- [ ] 比较不同特征缩放方法

### 2. 模型架构改进

- [x] CNN-BiGRU-Attention
- [ ] 添加 Transformer 编码器
- [x] TCN (Temporal Convolutional Network)
- [x] TCN-BiGRU-Attention 混合模型

### 3. 正则化改进

- [x] 添加 Dropout
- [x] L2 权重衰减（AdamW 中使用）
- [x] 提前停止策略优化（已实现 patience=600）

### 4. 超参数优化

- [ ] 学习率搜索
- [ ] 隐藏层大小搜索
- [ ] 批量大小搜索

### 5. 集成学习

- [ ] 模型堆叠
- [ ] 加权平均

---

## 结论与下一步

- [ ] ...
