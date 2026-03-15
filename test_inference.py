#!/usr/bin/env python3
import os
import csv
import random
import torch
import librosa

os.environ['LD_LIBRARY_PATH'] = '/gpfs/spack/opt/linux-rocky8-icelake/gcc-13.1.0/cuda-12.6.0-65s2yveepqjf756guqpn6tedu7avyzda/nsight-systems-2024.4.2/host-linux-x64:/lib64:/usr/lib64'

from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

BASE_DIR = "/gpfs/work/aac/haiyangjin24/WZH"
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio_unzipped", "audio")
CSV_FILE = os.path.join(BASE_DIR, "wenzhou_anki_output.csv")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints", "wenzhou-asr-v1", "checkpoint-2000")
WHISPER_MODEL = "/gpfs/work/aac/haiyangjin24/WZH/whisper"

print("加载模型...")
processor = WhisperProcessor.from_pretrained(WHISPER_MODEL)
base_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL)
model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL)
model = PeftModel.from_pretrained(model, CHECKPOINT_DIR)
model.set_adapter("default")
model.half()
model.eval()

data = []
with open(CSV_FILE, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        audio_file = row['本地文件名'].strip()
        if audio_file:
            audio_path = os.path.join(AUDIO_DIR, audio_file)
            if os.path.exists(audio_path):
                data.append({
                    'audio_path': audio_path,
                    'ground_truth': row['义项'].strip(),
                    'filename': audio_file
                })

print(f"有效音频文件数：{len(data)}")

if len(data) == 0:
    print("错误：没有找到有效的音频文件！")
    exit(1)

random.seed(42)
test_samples = random.sample(data, min(5, len(data)))

print("\n" + "="*60)
print("温州话语音识别测试（5 条随机样本）")
print("="*60 + "\n")

correct = 0
for i, sample in enumerate(test_samples, 1):
    print(f"样本{i}:")
    try:
        audio, sr = librosa.load(sample['audio_path'], sr=16000)
        input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.half()
        input_features = input_features.to(model.device)
        
        with torch.no_grad():
            predicted_ids = model.generate(input_features)
            predicted = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        print(f"  音频文件：{sample['filename']}")
        print(f"  实际（义项）：{sample['ground_truth']}")
        print(f"  预测：{predicted}")
        
        if predicted == sample['ground_truth']:
            correct += 1
            print(f"  ✓ 正确")
        else:
            print(f"  ✗ 错误")
    except Exception as e:
        print(f"  错误：{e}")
    print()

print("="*60)
print(f"准确率：{correct}/{len(test_samples)} = {correct/len(test_samples)*100:.1f}%")
print("="*60)
