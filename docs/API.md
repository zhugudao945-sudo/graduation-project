# API 文档

## Web API (Flask)

### 端点列表

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页 |
| `/predict` | POST | 执行预测 |
| `/models` | GET | 获取可用模型列表 |
| `/health` | GET | 健康检查 |

### 预测端点用法

```
POST /predict
Content-Type: application/json

{
  "features": {
    "temperature": [...],
    "gas_concentration": [...]
  }
}
```

响应：

```json
{
  "success": true,
  "prediction": 0.45,
  "model_used": "cnn_bigru_attention"
}
```

## Python API

### `tools.data_processor.DataProcessor`

```python
from tools.data_processor import DataProcessor

dp = DataProcessor()

# 读取各种格式
text = dp.read_word_doc("document.docx")
text = dp.read_pdf("paper.pdf")
df = dp.read_excel("data.xlsx")
df = dp.read_csv_data("数据.csv")

# 特征工程
df_scaled, scaler = dp.scale_features(df, method="standard")
selected = dp.select_features(X, y, threshold=0.01)
```

### `tools.model_optimizer.ModelOptimizer`

```python
from tools.model_optimizer import ModelOptimizer, evaluate_model

opt = ModelOptimizer(
    X_train, y_train, X_val, y_val,
    model_builder=lambda params: MyModel(**params),
    study_name="my-model"
)

results = opt.optimize(n_trials=50)
print(results["best_value"])
best_model = opt.get_best_model()

metrics = evaluate_model(best_model, X_test, y_test)
print(metrics)
```

### `skills.word_handler.WordHandler`

```python
from skills.word_handler import WordHandler

wh = WordHandler()
text = wh.extract_text("thesis.docx")
wh.replace_text("thesis.docx", "old text", "new text")
wh.add_paragraph("thesis.docx", "New results", bold=True)
```

### `utils.validation`

```python
from utils.validation import calculate_metrics, compare_metrics

metrics = calculate_metrics(y_true, y_pred)
comparison = compare_metrics(original, optimized)
```

## 模块依赖图

```
┌─────────────────────────────────────────────────────────┐
│                     config/default_config                  │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│                     utils/logging + validation           │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│  tools (data_processor, model_optimizer, github_sync)   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│        skills (pdf_handler, excel_handler, word_handler)│
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│                   scripts/setup_env + validate           │
└─────────────────────────────────────────────────────────┘
```
