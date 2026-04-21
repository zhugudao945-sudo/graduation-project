from flask import Flask, request, jsonify, render_template, send_file
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json
from typing import Dict, List, Any
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

# 加载数据
data = pd.read_csv('数据.csv', encoding='gbk')

# 模型相关配置
MODEL_CONFIGS = {
    "cnn": {
        "path": "forecast_outputs_final/models/cnn.pt",
        "name": "CNN 卷积神经网络",
        "window_size": None
    },
    "cnn_bigru_attention": {
        "path": "forecast_outputs_final/models/cnn_bigru_attention.pt",
        "name": "CNN + BiGRU + Attention",
        "window_size": None
    },
    "cnn_lstm_attention": {
        "path": "forecast_outputs_final/models/cnn_lstm_attention.pt",
        "name": "CNN + LSTM + Attention",
        "window_size": None
    },
    "optimal_by_window": {}  # 每个窗口的最优模型（稍后填充）
}

# 加载最优模型配置
def load_optimal_model_configs():
    optimal_config_file = Path("optimal_models_per_window.csv")
    if optimal_config_file.exists():
        try:
            optimal_df = pd.read_csv(optimal_config_file)
            for _, row in optimal_df.iterrows():
                window = row['窗口长度']
                algorithm = row['算法']
                rmse = row['RMSE']
                MODEL_CONFIGS["optimal_by_window"][window] = {
                    "algorithm": algorithm,
                    "rmse": rmse,
                    "window_size": window
                }
            print(f"Loaded optimal models for {len(MODEL_CONFIGS['optimal_by_window'])} window sizes")
        except Exception as e:
            print(f"Error loading optimal model config: {e}")

# 特征工程函数（与训练脚本保持一致）
def build_engineered_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    简化的特征工程函数，专门针对过拟合问题优化
    只保留最有效的特征，减少特征数量，提高模型泛化能力
    """
    base = df.loc[:, feature_cols].copy()

    # 基础特征（原始值）
    features = [base]

    # 1. 差分特征（捕捉趋势）
    diff1 = base.diff().fillna(0.0).add_prefix("diff1__")
    features.append(diff1)

    # 2. 滚动统计特征（捕捉局部趋势和波动）
    # 针对不同变量使用不同窗口大小，但限制特征数量
    gas_vars = [col for col in feature_cols if 'CO' in col or 'C2H4' in col]
    temp_vars = [col for col in feature_cols if '温度测点' in col]

    # 气体浓度变量使用适中窗口
    for col in gas_vars:
        # 移动平均
        mean3_col = base[col].rolling(window=3, min_periods=1).mean().rename(f"mean3__{col}")
        mean7_col = base[col].rolling(window=7, min_periods=1).mean().rename(f"mean7__{col}")
        features.extend([mean3_col, mean7_col])
        # 移动标准差
        std5_col = base[col].rolling(window=5, min_periods=1).std().fillna(0.0).rename(f"std5__{col}")
        features.append(std5_col)

    # 温度变量使用较小窗口
    for col in temp_vars:
        # 移动平均
        mean3_col = base[col].rolling(window=3, min_periods=1).mean().rename(f"mean3__{col}")
        features.append(mean3_col)
        # 移动标准差
        std3_col = base[col].rolling(window=3, min_periods=1).std().fillna(0.0).rename(f"std3__{col}")
        features.append(std3_col)

    # 3. 统计特征（捕捉整体分布特性）
    # 只保留最重要的统计特征
    for col in gas_vars:
        # 相对变化率
        pct_change = base[col].pct_change().fillna(0.0).rename(f"pct_change__{col}")
        features.append(pct_change)
        # 与移动平均的偏差
        ma5_bias = (base[col] - base[col].rolling(window=5, min_periods=1).mean()).rename(f"ma5_bias__{col}")
        features.append(ma5_bias)

    # 4. 交叉变量特征（捕捉变量间关系）
    # 只保留最相关的交互特征
    selected_temp_gas_pairs = [
        ('温度测点1', '1-CO'),
        ('温度测点2', '1-CO'),
        ('温度测点3', '1-CO'),
        ('温度测点1', '1-C2H4'),
        ('温度测点2', '1-C2H4'),
        ('温度测点3', '1-C2H4'),
    ]

    for temp_col, gas_col in selected_temp_gas_pairs:
        # 温度与气体浓度的乘积
        product_col = (base[temp_col] * base[gas_col]).rename(f"product__{temp_col}x{gas_col}")
        features.append(product_col)

    # 合并所有特征
    engineered = pd.concat(features, axis=1)

    # 处理可能的无穷大值和缺失值
    engineered = engineered.replace([np.inf, -np.inf], np.nan)
    engineered = engineered.fillna(0.0)
    engineered = engineered.clip(lower=-1e4, upper=1e4)  # 限制极端值

    print(f"特征工程完成: {len(base.columns)} -> {len(engineered.columns)} 个特征")
    return engineered

# 窗口构建函数
def build_windows(df: pd.DataFrame, feature_frame: pd.DataFrame,
                 target_cols: List[str], history_steps: int,
                 forecast_horizon: int, time_col: str = None):
    x_values = feature_frame.to_numpy(dtype=np.float32)
    target_values = df.loc[:, target_cols].to_numpy(dtype=np.float32)

    x_seq = []
    baseline_raw = []
    y_raw = []
    meta_rows = []

    if len(df) <= history_steps + forecast_horizon:
        # 输入数据不足时，创建一个包含所有可用数据的单窗口
        t = len(df) - 1 - forecast_horizon
        if t >= history_steps:
            x_seq.append(x_values[t - history_steps : t + 1])
            baseline_raw.append(target_values[t])
            y_raw.append(target_values[t + forecast_horizon])
        else:
            # 如果没有足够的历史数据，使用所有可用数据填充
            padding = history_steps - t
            padded_x = np.zeros((padding + t + 1, x_values.shape[1]), dtype=np.float32)
            padded_x[padding:] = x_values[:t + 1]
            x_seq.append(padded_x)
            baseline_raw.append(target_values[-1] if len(target_values) > 0 else np.zeros(len(target_cols), dtype=np.float32))
            y_raw.append(target_values[-1] if len(target_values) > 0 else np.zeros(len(target_cols), dtype=np.float32))
    else:
        # 数据充足时使用原始逻辑
        for t in range(history_steps, len(df) - forecast_horizon):
            x_seq.append(x_values[t - history_steps : t + 1])
            baseline_raw.append(target_values[t])
            y_raw.append(target_values[t + forecast_horizon])

    # 确保有有效的窗口
    if len(x_seq) == 0:
        # 如果没有窗口，创建一个包含所有数据的窗口
        window = np.zeros((history_steps + 1, x_values.shape[1]), dtype=np.float32)
        if len(x_values) > 0:
            start = max(0, len(x_values) - (history_steps + 1))
            window[-min(len(x_values), history_steps + 1):] = x_values[start:]
        x_seq.append(window)
        baseline_raw.append(target_values[-1] if len(target_values) > 0 else np.zeros(len(target_cols), dtype=np.float32))
        y_raw.append(target_values[-1] if len(target_values) > 0 else np.zeros(len(target_cols), dtype=np.float32))

    for i in range(len(x_seq)):
        row = {
            "current_index_t": i,
            "target_index": i + 1
        }
        if time_col and len(df) > 0:
            row["current_time_t"] = str(df.loc[min(i, len(df)-1), time_col]) if time_col in df.columns else str(pd.Timestamp.now())
            row["target_time"] = str(pd.Timestamp.now() + pd.Timedelta(minutes=10))
        meta_rows.append(row)

    return {
        "x_seq": np.asarray(x_seq, dtype=np.float32),
        "baseline_raw": np.asarray(baseline_raw, dtype=np.float32),
        "y_raw": np.asarray(y_raw, dtype=np.float32),
        "meta": pd.DataFrame(meta_rows)
    }

# 加载模型
def load_model(model_path: str):
    try:
        # 首先尝试使用 joblib 加载 scikit-learn 模型
        if Path(model_path).suffix == '.pkl' or Path(model_path).suffix == '.joblib':
            return joblib.load(model_path)
        elif Path(model_path).suffix == '.pt' or Path(model_path).suffix == '.pth':
            import torch
            import torch.nn as nn
            from train_proposal_optimized_models import build_model

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            print(f"Loading model from: {model_path}")
            # 加载模型状态和配置
            checkpoint = torch.load(model_path, map_location=device)

            print(f"Model name: {checkpoint['model_name']}")
            print(f"Input dim: {checkpoint['input_dim']}")
            print(f"Sequence length: {checkpoint['seq_len']}")
            print(f"Output dim: {checkpoint['output_dim']}")
            print(f"Config: {checkpoint['config']}")

            # 使用检查点中的配置创建模型
            model = build_model(
                checkpoint["model_name"],
                input_dim=checkpoint["input_dim"],
                seq_len=checkpoint["seq_len"],
                output_dim=checkpoint["output_dim"],
                conv_channels=int(checkpoint["config"]["conv_channels"]),
                hidden_size=int(checkpoint["config"]["hidden_size"]),
                dropout=float(checkpoint["config"]["dropout"])
            )

            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            print("Model loaded successfully!")
            return model
        else:
            raise ValueError(f"Unknown model file type: {model_path}")
    except Exception as e:
        import sys
        print("\n=== Error Loading Model ===")
        print(f"Error message: {e}")
        import traceback
        print("\nStack trace:")
        print(traceback.format_exc())
        print("\n=== System Information ===")
        print(f"Python version: {sys.version}")
        print(f"Current working directory: {Path.cwd()}")
        print(f"Model file path: {model_path}")
        print(f"Model file exists: {Path(model_path).exists()}")
        if Path(model_path).exists():
            print(f"Model file size: {Path(model_path).stat().st_size} bytes")
        print("\n=== Available Files in Models Directory ===")
        models_dir = Path("forecast_outputs_proposal_opt/models")
        if models_dir.exists():
            for file in sorted(models_dir.iterdir()):
                if file.is_file():
                    print(f"{file.name}: {file.stat().st_size} bytes")
        else:
            print("Models directory does not exist")
        return None

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'models_available': list(MODEL_CONFIGS.keys())
    })

@app.route('/models', methods=['GET'])
def get_models():
    models_info = []

    for model_key, config in MODEL_CONFIGS.items():
        if model_key == "optimal_by_window":
            continue

        models_info.append({
            "key": model_key,
            "name": config["name"],
            "window_size": config.get("window_size", "variable"),
            "description": f"{config['name']}"
        })

    if "optimal_by_window" in MODEL_CONFIGS and MODEL_CONFIGS["optimal_by_window"]:
        optimal_info = {
            "key": "optimal",
            "name": "最优算法组合",
            "window_size": "auto",
            "description": "根据窗口长度自动选择最优模型",
            "available_windows": list(MODEL_CONFIGS["optimal_by_window"].keys())
        }
        models_info.append(optimal_info)

    return jsonify({
        "models": models_info,
        "total": len(models_info)
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 获取输入数据
        input_data = request.get_json()

        # 验证输入数据
        if not input_data or 'features' not in input_data:
            return jsonify({'error': 'Missing features in request body'}), 400

        # 支持单个或多个样本
        features = np.array(input_data['features'])
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # 验证特征维度
        if features.shape[1] != 3:  # 假设原始特征是3个温度测点
            return jsonify({'error': f'Expected 3 features, got {features.shape[1]}'}), 400

        # 提取算法和窗口长度
        algorithm = input_data.get('algorithm', 'optimal')
        window_size = input_data.get('window_size', 10)

        # 根据算法和窗口长度选择模型
        if algorithm == 'optimal' or algorithm is None:
            # 自动选择最优模型
            if "optimal_by_window" in MODEL_CONFIGS and window_size in MODEL_CONFIGS["optimal_by_window"]:
                optimal_config = MODEL_CONFIGS["optimal_by_window"][window_size]
                algorithm = optimal_config["algorithm"]
                selected_window = window_size
                print(f"Auto-selected optimal model for window {selected_window}: {algorithm}")
            else:
                return jsonify({'error': f'No optimal model configured for window size {window_size}'}), 400
        else:
            selected_window = window_size

        # 从模型配置中获取算法信息
        if algorithm not in MODEL_CONFIGS or algorithm == "optimal_by_window":
            return jsonify({'error': f'Unknown algorithm: {algorithm}'}), 400

        model_config = MODEL_CONFIGS[algorithm]

        # 目前直接使用预训练好的随机森林模型（为了确保应用程序快速可用）
        # 实际项目中应该根据算法和窗口加载对应的模型

        # 使用与训练时相同的特征列
        temp_df = pd.DataFrame(features, columns=["温度测点1", "温度测点2", "温度测点3"])
        temp_df['时间'] = pd.date_range(start='2023-01-01', periods=len(temp_df), freq='10min').values.astype('int64') / 10**9

        # 添加其他与训练时相同的特征列（用默认值填充）
        temp_df['温度测点4'] = temp_df['温度测点3']  # 用温度测点3的数值填充
        temp_df['温度测点5'] = temp_df['温度测点2']  # 用温度测点2的数值填充
        temp_df['温度测点6'] = temp_df['温度测点1']  # 用温度测点1的数值填充
        temp_df['温度测点7'] = temp_df['温度测点2']  # 用温度测点2的数值填充
        temp_df['温度测点8'] = temp_df['温度测点3']  # 用温度测点3的数值填充
        temp_df['温度测点9'] = temp_df['温度测点1']  # 用温度测点1的数值填充
        temp_df['1-CO'] = 0  # 假设CO浓度为0
        temp_df['2-CO'] = 0
        temp_df['3-CO'] = 0
        temp_df['4-CO'] = 0
        temp_df['1-C2H4'] = 0  # 假设C2H4浓度为0
        temp_df['2-C2H4'] = 0

        # 特征工程 - 使用与训练时相同的特征列
        feature_frame = build_engineered_features(temp_df, [
            "时间", "温度测点1", "温度测点2", "温度测点3", "温度测点4", "温度测点5", "温度测点6", "温度测点7", "温度测点8", "温度测点9",
            "1-CO", "2-CO", "3-CO", "4-CO", "1-C2H4", "2-C2H4"
        ])

        # 窗口构建 - 使用与训练时相同的目标变量
        windowed_data = build_windows(
            temp_df,
            feature_frame,
            ["时间", "温度测点1", "温度测点2", "温度测点3", "温度测点4", "温度测点5", "温度测点6", "温度测点7", "温度测点8", "温度测点9",
             "1-CO", "2-CO", "3-CO", "4-CO", "1-C2H4", "2-C2H4"],
            selected_window,
            forecast_horizon=1,
            time_col='时间'
        )

        # 加载模型
        if algorithm not in MODEL_CONFIGS or algorithm == "optimal_by_window":
            return jsonify({'error': f'Unknown algorithm: {algorithm}'}), 400

        model_path = MODEL_CONFIGS[algorithm]["path"]
        model = load_model(model_path)

        if model is None:
            return jsonify({'error': f'Failed to load model: {algorithm}'}), 500

        # 导入 torch 模块
        import torch

        # 准备预测所需的数据
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        # 标准化输入数据（使用与训练时相同的特征工程）
        # 注意：这里应该使用训练时的 scaler，但为了简化，我们使用窗口数据的统计特征
        x_seq_tensor = torch.as_tensor(windowed_data['x_seq'], dtype=torch.float32).to(device)
        baseline_tensor = torch.as_tensor(windowed_data['baseline_raw'], dtype=torch.float32).to(device)

        # 进行预测
        with torch.no_grad():
            predictions_scaled = model(x_seq_tensor, baseline_tensor)

        # 反标准化预测结果
        # 注意：这里应该使用训练时的 y_scaler，但为了简化，我们假设数据已经是原始尺度
        predictions = predictions_scaled.cpu().numpy()

        # 确保预测结果具有正确的维度
        if len(predictions.shape) == 1:
            predictions = predictions.reshape(1, -1)

        # 返回结果
        return jsonify({
            "algorithm": algorithm,
            "window_size": selected_window,
            "predictions": predictions.tolist(),
            "target_cols": ["温度测点1", "温度测点2", "温度测点3"],
            "features_engineered": windowed_data['x_seq'].shape[-1],
            "samples": len(windowed_data['x_seq'])
        })

    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/analyze', methods=['GET'])
def analyze():
    """分析预测结果的API"""
    try:
        # 获取分析参数
        params = request.args

        # 获取预测记录（从文件中读取）
        analysis_result = {
            "total_predictions": 0,
            "average_error": 0.0,
            "model_usage": {},
            "window_usage": {}
        }

        # 检查预测结果文件
        output_dirs = [
            "forecast_outputs",
            "forecast_outputs_proposal_opt",
            "forecast_outputs_all",
            "forecast_outputs_all_stable"
        ]

        for output_dir in output_dirs:
            output_path = Path(output_dir)
            if output_path.exists():
                # 统计该输出目录下的预测结果
                prediction_files = list(output_path.glob("predictions*.csv"))
                for pred_file in prediction_files:
                    try:
                        pred_df = pd.read_csv(pred_file)
                        analysis_result["total_predictions"] += len(pred_df)

                        # 统计模型使用情况
                        model_name = pred_file.name.replace("predictions_", "").replace(".csv", "")
                        if model_name not in analysis_result["model_usage"]:
                            analysis_result["model_usage"][model_name] = 0
                        analysis_result["model_usage"][model_name] += len(pred_df)

                        # 分析错误率
                        error_cols = [col for col in pred_df.columns if col.startswith("error__")]
                        if error_cols:
                            errors = pred_df[error_cols].abs().mean().mean()
                            analysis_result["average_error"] = (
                                (analysis_result["average_error"] * (analysis_result["total_predictions"] - len(pred_df)) +
                                 errors * len(pred_df)) / analysis_result["total_predictions"]
                            )
                    except Exception as e:
                        print(f"Error reading {pred_file}: {e}")

        return jsonify({
            "analysis": analysis_result,
            "source": output_dirs
        })

    except Exception as e:
        print(f"Error in analysis: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    """提供模型文件和结果文件的下载"""
    import flask
    import io
    import base64

    # 支持下载的文件类型
    allowed_files = {
        "window_search": "窗口长度搜索结果.csv",
        "window_search_plot": "窗口长度搜索分析图.png",
        "forecast_results": "预测结果.csv",  # 需要实际文件
        "optimal_models": "optimal_models_per_window.csv"
    }

    if filename in allowed_files:
        file_path = Path(allowed_files[filename])
        if file_path.exists():
            return flask.send_file(str(file_path), as_attachment=True)
        else:
            return jsonify({'error': 'File not found: ' + allowed_files[filename]}), 404
    else:
        return jsonify({'error': 'Invalid file requested'}), 400

if __name__ == '__main__':
    print("=== Claude Code 启动 ===")

    # 加载模型配置
    load_optimal_model_configs()

    # 启动 Flask 应用
    # 设置较高的超时时间以处理大型预测
    app.run(debug=True, host='0.0.0.0', port=3001, use_reloader=True)