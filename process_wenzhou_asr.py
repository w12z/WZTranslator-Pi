#!/usr/bin/env python3
"""
温州话到普通话语音识别训练脚本 - 使用whisper-small模型
训练链路：声音 (Audio) → 义项 (Meaning) → 字项 (Character) → 语法拼接 → 输出句子
"""
import os
import csv
import torch
import datasets
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset, Features, Value
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

# 禁用缓存以节省磁盘空间
datasets.disable_caching()

# 配置路径
BASE_DIR = "/gpfs/work/aac/haiyangjin24/WZH"
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio_unzipped", "audio")
CSV_FILE = os.path.join(BASE_DIR, "wenzhou_anki_output.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "checkpoints", "wenzhou-asr-v2")
WHISPER_MODEL = "/gpfs/work/aac/haiyangjin24/WZH/whisper-small-local"

def load_wenzhou_dataset():
    """从 CSV 加载温州话数据集"""
    data = []
    with open(CSV_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            audio_file = row['本地文件名'].strip()
            audio_path = os.path.join(AUDIO_DIR, audio_file)
            
            if not os.path.exists(audio_path):
                continue
            
            # 义项作为中间表示
            meaning = row['义项'].strip()
            # 字项作为最终输出
            character = row['字项'].strip()
            
            # 如果义项和字项都为空，跳过
            if not meaning and not character:
                continue
            
            # 优先使用字项，如果没有字项则使用义项
            target_text = character if character else meaning
            
            data.append({
                'audio': audio_path,
                'meaning': meaning,
                'character': character,
                'sentence': target_text
            })
    
    print(f"加载了 {len(data)} 条有效数据")
    return data

def prepare_dataset(batch, processor):
    """预处理数据集"""
    try:
        import librosa
        import numpy as np
        
        audio_path = batch["audio"]
        
        # 加载音频
        audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
        
        # 转换为 mono
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=0)
        
        # 归一化
        audio_array = audio_array.astype(np.float32)
        if np.max(np.abs(audio_array)) > 0:
            audio_array = audio_array / np.max(np.abs(audio_array)) * 0.8
        
        # 提取特征
        batch["input_features"] = processor.feature_extractor(
            audio_array, sampling_rate=sampling_rate
        ).input_features[0]
        
        # 编码文本
        batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
        
        return batch
    except Exception as e:
        print(f"处理音频失败 {batch['audio']}: {e}")
        return {"input_features": None, "labels": None}

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """数据 collator"""
    processor: Any
    
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        
        # 移除特殊的 start token
        decoder_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == decoder_start_id).all().cpu().item():
            labels = labels[:, 1:]
        elif (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        
        batch["labels"] = labels
        return batch

def train():
    """主训练函数"""
    print("="*60)
    print("温州话语音识别训练 - 使用whisper-small模型")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载数据
    print("\n加载数据集...")
    data = load_wenzhou_dataset()
    
    # 划分训练集和验证集 (90% / 10%)
    split_idx = int(len(data) * 0.9)
    train_data = data[:split_idx]
    eval_data = data[split_idx:]
    
    print(f"训练集：{len(train_data)} 条")
    print(f"验证集：{len(eval_data)} 条")
    
    # 保存为临时 JSONL 文件
    import json
    train_jsonl = os.path.join(BASE_DIR, "wenzhou_train.jsonl")
    eval_jsonl = os.path.join(BASE_DIR, "wenzhou_eval.jsonl")
    
    with open(train_jsonl, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps({'audio': item['audio'], 'sentence': item['sentence']}) + '\n')
    
    with open(eval_jsonl, 'w', encoding='utf-8') as f:
        for item in eval_data:
            f.write(json.dumps({'audio': item['audio'], 'sentence': item['sentence']}) + '\n')
    
    # 加载处理器
    print("\n加载 Whisper 处理器...")
    processor = WhisperProcessor.from_pretrained(WHISPER_MODEL, language="zh", task="transcribe")
    
    # 加载数据集
    print("加载数据集...")
    features = Features({"audio": Value("string"), "sentence": Value("string")})
    
    train_dataset = load_dataset('json', data_files={'train': train_jsonl}, features=features, streaming=True)['train']
    eval_dataset = load_dataset('json', data_files={'train': eval_jsonl}, features=features, streaming=True)['train']
    
    # 预处理
    print("预处理数据...")
    train_dataset = train_dataset.map(lambda x: prepare_dataset(x, processor))
    eval_dataset = eval_dataset.map(lambda x: prepare_dataset(x, processor))
    
    # 过滤无效样本
    train_dataset = train_dataset.filter(lambda x: x["input_features"] is not None and x["labels"] is not None)
    eval_dataset = eval_dataset.filter(lambda x: x["input_features"] is not None and x["labels"] is not None)
    
    # 加载模型
    print("加载模型...")
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_MODEL,
        quantization_config=quantization_config,
        device_map="auto"
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    
    # 配置 LoRA
    model = prepare_model_for_kbit_training(model)
    config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    
    # 训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=4,
        learning_rate=1e-4,
        warmup_steps=100,
        max_steps=2000,
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="steps",
        eval_steps=100,
        logging_steps=50,
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        optim="adamw_bnb_8bit",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        ignore_data_skip=True,
    )
    
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    
    # 创建训练器
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )
    
    # 开始训练
    print("\n开始训练...")
    trainer.train()
    
    # 保存最终模型
    final_path = os.path.join(OUTPUT_DIR, "final")
    print(f"保存模型到 {final_path}")
    model.save_pretrained(final_path)
    
    print("\n训练完成！")
    print(f"模型保存在：{final_path}")

if __name__ == "__main__":
    train()