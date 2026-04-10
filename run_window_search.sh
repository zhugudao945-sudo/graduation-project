#!/bin/bash
cd "D:\毕设"

# 定义要测试的时间窗长度
WINDOWS=(5 15 20 30)

# 原始参数
DATA_FILE="数据.csv"
TIME_COL="时间"
OUTPUT_BASE="forecast_outputs_window_search"

# 为每个时间窗创建输出目录并运行训练
for WINDOW in "${WINDOWS[@]}"
do
    OUTPUT_DIR="${OUTPUT_BASE}_${WINDOW}"
    echo "正在测试时间窗长度: ${WINDOW}，输出目录: ${OUTPUT_DIR}"

    # 运行训练脚本
    python train_proposal_optimized_models.py \
        --data "$DATA_FILE" \
        --time-col "$TIME_COL" \
        --history-steps "$WINDOW" \
        --epochs 160 \
        --batch-size 64 \
        --seed 42 \
        --output-dir "$OUTPUT_DIR"

    echo "时间窗 ${WINDOW} 测试完成"
    echo "--------------------------------------------------------"
done

echo "所有时间窗长度测试完成！"
echo "结果已保存到: forecast_outputs_window_search_5/、forecast_outputs_window_search_15/、forecast_outputs_window_search_20/、forecast_outputs_window_search_30/"