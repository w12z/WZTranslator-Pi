import torch
import torchaudio
import json
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from peft import PeftModel, PeftConfig

class ASRModel:
    def __init__(self, model_path, base_model_path=None, device='cpu'):
        self.device = device
        self.processor, self.model = self.load_model(model_path, base_model_path)

    def load_model(self, model_path, base_model_path=None):
        # 加载基础模型的配置或直接加载
        config = PeftConfig.from_pretrained(model_path)
        
        # 如果未提供 base_model_path，则使用微调配置中记录的路径
        if base_model_path is None:
            base_model_path = config.base_model_name_or_path
        
        # 加载本地的基底模型和 Processor，通过 local_files_only=True 防止它去线上找
        processor = AutoProcessor.from_pretrained(base_model_path, local_files_only=True)
        base_model = AutoModelForSpeechSeq2Seq.from_pretrained(base_model_path, local_files_only=True)

        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.to(self.device)
        model.eval()
        return processor, model

    def transcribe(self, audio_path):
        import wave
        import numpy as np
        import torch

        # 使用 Python 原生标准库 wave 读取音频，彻底告别所有奇怪的音频库和底层 C 报错
        with wave.open(audio_path, 'rb') as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            
            audio_bytes = wf.readframes(n_frames)
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # 将音频缩放到 -1.0 到 1.0 的浮点数范围
        waveform_np = audio_np.astype(np.float32) / 32768.0
        waveform = torch.from_numpy(waveform_np)

        # 提取特征时，自动转换音频流的 dtype 为原本微调时模型记录的 dtype(如 FP16)
        model_dtype = next(self.model.parameters()).dtype
        inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device=self.device, dtype=model_dtype)
        
        # 避免新版报警告
        attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None
        
        with torch.no_grad():
            # 明确指定生成任务是 "transcribe" (转录) 以及语言为中文 "zh"
            # 基于树莓派性能的强制打断限制
            predicted_ids = self.model.generate(
                input_features, 
                attention_mask=attention_mask,
                language="zh", 
                task="transcribe",
                # 防止无声或噪音导致的幻觉，强制只生成最多50个汉字（对于一次按键这往往足够了）
                max_new_tokens=100,
                # 避免一些重复循环
                repetition_penalty=1.2
            )
            
        return self.decode(predicted_ids)

    def decode(self, predicted_ids):
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
        return transcription[0]

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config

if __name__ == "__main__":
    model_path = '../models/checkpoint-2000'
    
    base_model_path = '../models/whisper-base'
    
    model = ASRModel(model_path, base_model_path=base_model_path)
