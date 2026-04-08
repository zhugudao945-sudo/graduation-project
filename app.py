
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# 加载数据
data = pd.read_csv('数据.csv', encoding='gbk')

# 假设我们使用前80%的数据作为训练集，后20%作为测试集
train_ratio = 0.8
train_size = int(len(data) * train_ratio)
train_data = data[:train_size]
test_data = data[train_size:]

# 假设我们要预测的目标列是温度
target_cols = ['温度测点1', '温度测点2', '温度测点3']
feature_cols = [col for col in data.columns if col not in target_cols and col != '时间']

# 数据标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(train_data[feature_cols])
y_train = train_data[target_cols]
X_test = scaler.transform(test_data[feature_cols])
y_test = test_data[target_cols]

# 训练模型
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 获取输入数据
        input_data = request.get_json()

        # 验证输入数据
        if not input_data or 'features' not in input_data:
            return jsonify({'error': 'Missing features in request body'}), 400

        # 标准化输入数据
        features = np.array(input_data['features'])
        if len(features.shape) == 1:
            features = features.reshape(1, -1)

        # 预测
        predictions = model.predict(scaler.transform(features))

        # 返回预测结果
        return jsonify({
            'predictions': predictions.tolist(),
            'target_cols': target_cols
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    # 运行在3001端口
    app.run(debug=True, host='127.0.0.1', port=3001)
