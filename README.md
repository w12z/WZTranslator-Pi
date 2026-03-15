# Wenzhou-ASR: 温州话语音识别项目

本项目致力于实现温州话到普通话的语音识别，采用 Whisper 模型作为基座，配合 LoRA 微调技术实现高效的方言转换。

## 🚀 项目结构

- `train_two_stage.py`: 核心训练脚本，采用两阶段训练（单字 -> 句子）。
- `test_inference.py`: 推理测试脚本。
- `process_wenzhou_asr.py`: 数据预处理脚本。
- `config.yaml`: 配置文件，管理模型路径与超参数。
- `quick_start.sh`: 快速启动脚本。
- `requirements.txt`: 环境依赖列表。

## 🛠️ 环境准备

1. 创建并激活虚拟环境 (建议 Python 3.8+)。
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 准备模型：
   本项目默认使用 `./whisper` 目录下的 Whisper 模型权重。

## 📈 训练流程

本项目采用两阶段微调策略：
- **Stage 1 (Single Characters)**: 在单字数据集（`dataset_single_char.jsonl`）上训练，让模型学习基本的发音映射。
- **Stage 2 (Full Sentences)**: 在完整句子数据集（`dataset_v4_mandarin_cleaned.jsonl`）上进行精调。

执行训练：
```bash
python train_two_stage.py
```

## 🧪 推理测试

使用训练好的权重进行识别：
```bash
python test_inference.py --audio YOUR_AUDIO_PATH.wav
```

## 📄 开源协议

本项目采用 MIT 协议。