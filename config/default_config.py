"""
默认配置参数
煤自燃预测模型优化项目
"""

from typing import List, Dict, Any, Optional

# 数据配置
DATA_CONFIG = {
    "data_path": "数据.csv",
    "test_size": 0.2,
    "val_size": 0.1,
    "random_seed": 42,
    "time_series_split": True,  # 按时间顺序分割，不随机打乱
}

# 模型配置
MODEL_CONFIG = {
    "default_max_epochs": 100,
    "early_stopping_patience": 10,
    "batch_size": 32,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
}

# 优化配置
OPTIMIZATION_CONFIG = {
    "n_trials": 50,
    "study_name": "coal_spontaneous_combustion_optimization",
    "storage": None,  # 如果需要使用数据库存储可以在这里设置
    "direction": "minimize",  # 最小化 RMSE
}

# 输出配置
OUTPUT_CONFIG = {
    "base_dir": "forecast_outputs_optimized",
    "model_dir": "models",
    "prediction_dir": "predictions",
    "figure_dir": "figures",
    "log_dir": "logs",
}

# 特征工程配置
FEATURE_CONFIG = {
    "window_sizes": [5, 10, 15, 20, 30],
    "use_feature_selection": True,
    "feature_importance_threshold": 0.01,
    "scale_method": "standard",  # standard, robust, power
}


def get_config() -> Dict[str, Any]:
    """获取完整配置"""
    return {
        "data": DATA_CONFIG,
        "model": MODEL_CONFIG,
        "optimization": OPTIMIZATION_CONFIG,
        "output": OUTPUT_CONFIG,
        "feature": FEATURE_CONFIG,
    }


def update_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    """更新配置"""
    config = get_config()
    for section, section_updates in updates.items():
        if section in config and isinstance(config[section], dict):
            config[section].update(section_updates)
        else:
            config[section] = section_updates
    return config
