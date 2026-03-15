#!/bin/bash

# 温州话 ASR 项目快速启动脚本
# 1. 检查环境
# 2. 准备数据说明
# 3. 运行训练或推理

set -e

echo "===== Wenzhou ASR Project Quick Start ====="

# 检查 Python 环境
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is not installed."
    exit 1
fi

# 安装依赖 (可选，默认跳过)
if [ "$1" == "--install" ]; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# 检查模型文件夹
if [ ! -d "whisper" ]; then
    echo "Warning: './whisper' directory not found."
    echo "Please download the base model or update config.yaml"
fi

# 检查数据
if [ ! -f "dataset_v4_mandarin_cleaned.jsonl" ]; then
    echo "Warning: Training dataset not found."
    echo "Expected: dataset_v4_mandarin_cleaned.jsonl"
fi

# 运行训练 (示例)
echo ""
echo "To start training:"
echo "python train_two_stage.py"
echo ""
echo "To start inference:"
echo "python test_inference.py --audio sample.wav"
echo "==========================================="
