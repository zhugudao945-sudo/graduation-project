import torch
from train_proposal_optimized_models import build_model, save_model
import numpy as np
import pandas as pd

def test_model_load_and_predict():
    print("=== 测试模型加载 ===")
    model_path = "forecast_outputs_proposal_opt/models/cnn_bigru_attention.pt"

    try:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        print(f"模型名称: {checkpoint['model_name']}")
        print(f"输入维度: {checkpoint['input_dim']}")
        print(f"序列长度: {checkpoint['seq_len']}")
        print(f"输出维度: {checkpoint['output_dim']}")
        print(f"配置: {checkpoint['config']}")
    except Exception as e:
        print(f"加载检查点失败: {e}")
        return

    try:
        model = build_model(
            checkpoint['model_name'],
            input_dim=checkpoint['input_dim'],
            seq_len=checkpoint['seq_len'],
            output_dim=checkpoint['output_dim'],
            conv_channels=int(checkpoint['config']['conv_channels']),
            hidden_size=int(checkpoint['config']['hidden_size']),
            dropout=float(checkpoint['config']['dropout'])
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print("模型加载成功")
    except Exception as e:
        print(f"构建模型失败: {e}")
        import traceback
        print(traceback.format_exc())
        return

    print("\n=== 测试预测 ===")
    try:
        # 创建测试数据（使用与 app.py 相同的方法）
        features = np.array([
            [100, 90.8, 38.1],
            [99.9, 90.8, 38.1],
            [99.8, 90.7, 38.1]
        ])

        temp_df = pd.DataFrame(features, columns=["温度测点1", "温度测点2", "温度测点3"])
        temp_df['时间'] = pd.date_range(start='2023-01-01', periods=len(temp_df), freq='10min')

        temp_df['温度测点4'] = temp_df['温度测点3']
        temp_df['温度测点5'] = temp_df['温度测点2']
        temp_df['温度测点6'] = temp_df['温度测点1']
        temp_df['温度测点7'] = temp_df['温度测点2']
        temp_df['温度测点8'] = temp_df['温度测点3']
        temp_df['温度测点9'] = temp_df['温度测点1']
        temp_df['1-CO'] = 0
        temp_df['2-CO'] = 0
        temp_df['3-CO'] = 0
        temp_df['4-CO'] = 0
        temp_df['1-C2H4'] = 0
        temp_df['2-C2H4'] = 0

        temp_df['时间'] = temp_df['时间'].values.astype('int64') / 10**9

        from app import build_engineered_features, build_windows

        feature_frame = build_engineered_features(temp_df, [
            '时间', '温度测点1', '温度测点2', '温度测点3', '温度测点4', '温度测点5', '温度测点6', '温度测点7', '温度测点8', '温度测点9',
            '1-CO', '2-CO', '3-CO', '4-CO', '1-C2H4', '2-C2H4'
        ])

        windowed_data = build_windows(
            temp_df,
            feature_frame,
            ['时间', '温度测点1', '温度测点2', '温度测点3', '温度测点4', '温度测点5', '温度测点6', '温度测点7', '温度测点8', '温度测点9',
             '1-CO', '2-CO', '3-CO', '4-CO', '1-C2H4', '2-C2H4'],
            10,
            forecast_horizon=1,
            time_col='时间'
        )

        x_seq = torch.as_tensor(windowed_data['x_seq'], dtype=torch.float32)
        baseline = torch.as_tensor(windowed_data['baseline_raw'], dtype=torch.float32)

        with torch.no_grad():
            predictions = model(x_seq, baseline)
            print(f"预测值形状: {predictions.shape}")
            print(f"预测值: {predictions}")

        print("\n预测成功")
    except Exception as e:
        print(f"预测失败: {e}")
        import traceback
        print(traceback.format_exc())

if __name__ == "__main__":
    import torch
    import pandas as pd
    test_model_load_and_predict()
