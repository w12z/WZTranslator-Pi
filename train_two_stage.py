import os
import torch
import datasets
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset, Audio, Features, Value, IterableDataset
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

# Disable caching to save disk space
datasets.disable_caching()

def create_data_collator(processor):
    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            input_features = [{"input_features": feature["input_features"]} for feature in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
            
            label_features = [{"input_ids": feature["labels"]} for feature in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            
            decoder_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            if (labels[:, 0] == decoder_start_id).all().cpu().item():
                labels = labels[:, 1:]
            elif (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
                
            batch["labels"] = labels
            return batch
    
    return DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

import re

def clean_sentence(sentence):
    """移除所有 [xxx] 格式的标注"""
    return re.sub(r'\[[^\]]+\]', '', sentence).strip()

def prepare_dataset(batch, processor):
    try:
        import librosa
        import numpy as np
        
        audio_data = batch["audio"]
        
        # Handle different audio data formats
        if isinstance(audio_data, dict):
            if "array" in audio_data:
                audio_array = audio_data["array"]
                sampling_rate = audio_data.get("sampling_rate", 16000)
            elif "path" in audio_data:
                audio_array, sampling_rate = librosa.load(audio_data["path"], sr=16000)
            else:
                # If it's a dict but doesn't have expected keys, try treating it as something librosa might handle
                # but it's unlikely. Let's just fail or try to find a path.
                path = audio_data.get("path", None)
                if path:
                    audio_array, sampling_rate = librosa.load(path, sr=16000)
                else:
                    raise ValueError(f"Unexpected audio dict format: {audio_data.keys()}")
        elif isinstance(audio_data, str):
            # Direct path string
            audio_array, sampling_rate = librosa.load(audio_data, sr=16000)
        else:
            # If it's the problematic AudioDecoder or something else, try to see if it has a 'path' or 'array'
            if hasattr(audio_data, 'path'):
                audio_array, sampling_rate = librosa.load(audio_data.path, sr=16000)
            elif hasattr(audio_data, 'array'):
                audio_array = audio_data.array
                sampling_rate = getattr(audio_data, 'sampling_rate', 16000)
            else:
                # Last resort: try to convert to string and load (might fail)
                audio_array, sampling_rate = librosa.load(str(audio_data), sr=16000)
        
        # Ensure proper audio format
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=0)  # Convert stereo to mono
        
        # Normalize audio
        audio_array = audio_array.astype(np.float32)
        if np.max(np.abs(audio_array)) > 0:
            audio_array = audio_array / np.max(np.abs(audio_array)) * 0.8  # Prevent clipping
        
        batch["input_features"] = processor.feature_extractor(
            audio_array, sampling_rate=sampling_rate
        ).input_features[0]
        
        clean_text = clean_sentence(batch["sentence"])
        batch["labels"] = processor.tokenizer(clean_text).input_ids
        return batch
    except Exception as e:
        print(f"Error processing audio: {e}")
        return {"input_features": None, "labels": None}

def train_stage1_single_chars():
    """Stage 1: Train on single characters to learn basic pronunciation"""
    print("\n" + "="*60)
    print("STAGE 1: Single Character Training")
    print("="*60)
    
    model_name_or_path = "/gpfs/work/aac/haiyangjin24/WZH/whisper"
    dataset_name = "dataset_single_char.jsonl"
    output_dir = "./checkpoints/whisper-dialect-mandarin-stage1"
    
    # Load processor
    processor = WhisperProcessor.from_pretrained(model_name_or_path, language="zh", task="transcribe")
    
    # Load single character dataset with streaming
    print("Loading single character dataset with streaming...")
    features = Features({"audio": Value("string"), "sentence": Value("string")})
    # Use streaming=True to avoid disk caching
    full_dataset = load_dataset('json', data_files={'train': dataset_name}, features=features, streaming=True)['train']
    
    # Manually split for streaming dataset
    # 558 samples for evaluation
    eval_dataset = full_dataset.take(558)
    train_dataset = full_dataset.skip(558)
    
    # Preprocess with map on streaming dataset
    train_dataset = train_dataset.map(lambda x: prepare_dataset(x, processor))
    eval_dataset = eval_dataset.map(lambda x: prepare_dataset(x, processor))
    
    # Filter valid samples on streaming dataset - check both input_features and labels
    train_dataset = train_dataset.filter(lambda x: x["input_features"] is not None and x["labels"] is not None)
    eval_dataset = eval_dataset.filter(lambda x: x["input_features"] is not None and x["labels"] is not None)
    
    # Load model
    print("Loading base model in 8-bit...")
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name_or_path, 
        quantization_config=quantization_config, 
        device_map="auto"
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    
    # Initialize LoRA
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
    
    # Training arguments for Stage 1 (FAST VERSION)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=4,
        learning_rate=2e-4,
        warmup_steps=200,
        max_steps=1500,
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="steps",
        eval_steps=150,
        logging_steps=50,
        save_steps=150,
        save_total_limit=1,                    # Only keep the best checkpoint
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        optim="adamw_bnb_8bit",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        ignore_data_skip=True,                 # Required for streaming
    )
    
    data_collator = create_data_collator(processor)
    
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )
    
    print("Starting Stage 1 training...")
    trainer.train()
    
    # Save stage 1 checkpoint
    stage1_path = output_dir
    print(f"Saving Stage 1 checkpoint to {stage1_path}")
    model.save_pretrained(stage1_path)
    
    return stage1_path

def train_stage2_sentences(stage1_checkpoint):
    """Stage 2: Fine-tune on sentences using Stage 1 weights"""
    print("\n" + "="*60)
    print("STAGE 2: Sentence Training")
    print("="*60)
    
    model_name_or_path = "/gpfs/work/aac/haiyangjin24/WZH/whisper"
    dataset_name = "dataset_v4_mandarin_cleaned.jsonl"
    output_dir = "./checkpoints/whisper-dialect-mandarin-final"
    
    # Load processor
    processor = WhisperProcessor.from_pretrained(model_name_or_path, language="zh", task="transcribe")
    
    # Load sentence dataset with streaming
    print("Loading sentence dataset with streaming...")
    features = Features({"audio": Value("string"), "sentence": Value("string")})
    full_dataset = load_dataset('json', data_files={'train': dataset_name}, features=features, streaming=True)['train']
    
    # Manually split for streaming dataset
    # 150 samples for evaluation
    eval_dataset = full_dataset.take(150)
    train_dataset = full_dataset.skip(150)
    
    # Preprocess with map on streaming dataset
    train_dataset = train_dataset.map(lambda x: prepare_dataset(x, processor))
    eval_dataset = eval_dataset.map(lambda x: prepare_dataset(x, processor))
    
    # Filter valid samples on streaming dataset
    train_dataset = train_dataset.filter(lambda x: x["input_features"] is not None)
    eval_dataset = eval_dataset.filter(lambda x: x["input_features"] is not None)
    
    # Load model from Stage 1 checkpoint
    print(f"Loading model from Stage 1 checkpoint: {stage1_checkpoint}")
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name_or_path, 
        quantization_config=quantization_config, 
        device_map="auto"
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    
    # Load Stage 1 LoRA weights
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, stage1_checkpoint, is_trainable=True)
    
    # Training arguments for Stage 2 (9 HOURS TRAINING)
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=4,
        learning_rate=5e-5,
        warmup_steps=100,
        max_steps=1500,
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="steps",
        eval_steps=150,
        logging_steps=50,
        save_steps=300,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        optim="adamw_bnb_8bit",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        ignore_data_skip=True,
        deepspeed=None,
    )
    
    data_collator = create_data_collator(processor)
    
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )
    
    print("Starting Stage 2 training...")
    trainer.train()
    
    # Save final checkpoint
    print(f"Saving final checkpoint to {output_dir}")
    model.save_pretrained(output_dir)

if __name__ == "__main__":
    # Use existing Stage 1 checkpoint instead of retraining
    stage1_path = "./checkpoints/whisper-dialect-mandarin-stage1"
    
    if os.path.exists(stage1_path):
        print(f"Found existing Stage 1 checkpoint at {stage1_path}. Skipping Stage 1 training.")
        train_stage2_sentences(stage1_path)
    else:
        print(f"Stage 1 checkpoint not found at {stage1_path}. Starting from scratch...")
        stage1_path = train_stage1_single_chars()
        train_stage2_sentences(stage1_path)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Stage 1 (Single chars): {stage1_path}")
    print(f"Stage 2 (Final): ./checkpoints/whisper-dialect-mandarin-final")
