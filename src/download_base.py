import os
# PS: 这个脚本由 AI 生成
# 设置 Hugging Face 镜像加速下载（解决国内网络/代理导致的报错）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

def download_whisper_base(model_name="openai/whisper-large-v3-turbo", save_dir="../models/whisper-base"):
    """
    下载 HuggingFace 上的 Whisper 基底模型到本地目录
    """
    print(f"正在从 HuggingFace 下载 {model_name} 模型...")
    os.makedirs(save_dir, exist_ok=True)
    
    # 下载 processor (包含 feature extractor 和 tokenizer)
    processor = AutoProcessor.from_pretrained(model_name)
    processor.save_pretrained(save_dir)
    print("Processor 下载并保存完成。")
    
    # 下载模型权重
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name)
    model.save_pretrained(save_dir)
    print(f"基底模型下载并保存完成！路径: {save_dir}")

if __name__ == "__main__":
    # 使用 openai/whisper-large-v3-turbo 基底模型
    base_model_name = "openai/whisper-large-v3-turbo" 
    
    # 动态获取当前脚本所在目录的上一级（即项目根目录），拼接存放路径
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_save_path = os.path.join(base_dir, "models", "whisper-base")
    
    download_whisper_base(base_model_name, local_save_path)
