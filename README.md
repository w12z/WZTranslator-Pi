# 树莓派 5 温州话语音识别部署 (Wenzhou ASR for Raspberry Pi 5)

本项目实现了在树莓派 5（或类似 ARM 设备）上本地离线运行基于 Whisper 微调（LoRA）的温州话语音识别模型。
支持通过按键起止录音，并将采集到的音频转交本地模型推理，最终输出文本。

## 硬件要求 / Hardware Requirements
* 树莓派 5 (推荐 4GB/8GB 内存 / Raspberry Pi 5 4GB+)
* USB 麦克风 (因为树莓派主板没有内置麦克风)

## 环境准备与依赖安装 / Installation

由于树莓派的架构与普通系统存在差异，请严格按照以下步骤在树莓派系统终端内配置底层驱动和隔离环境。

### 1. 系统级音频依赖库 (System Audio Drivers)
安装底层的驱动使得 Python 的声卡包能捕获声音：
```bash
sudo apt update
sudo apt install -y libportaudio2 portaudio19-dev libasound2-dev ffmpeg
```

### 2. Python 虚拟环境 (Virtual Environment)
为避免破坏树莓派的默认环境，建议创建独立虚拟环境：
```bash
cd wenzhou-asr-pi
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖包 (Python Dependencies)
树莓派（ARM 架构）没有专用的显卡支持，所以我们需要指定下载纯净的 CPU 版本 PyTorch：
```bash
# 1. 安装针对 CPU 轻量化的 PyTorch (非常关键，防止下错成几GB含CUDA的，那个东西对于树莓派来说还是太逆天了)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2. 安装其余核心类库与大模型生态包
pip install -r requirements.txt
pip install transformers peft sounddevice
```

## 运行方式 / Usage

确保 USB 麦克风已插入，并在已激活的 `(.venv)` 环境中执行，并且 models 文件已经正确放在了项目根目录下面

```bash
# 通过开启系统多线程并行，迫使模型利用满全部 CPU 核心，能够成倍加快解码速度！
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 src/main.py
```

### 操作说明：
1. 启动后，等待数十秒至模型初始化和合并（LoRA）结束。
2. 按照屏幕提示，按下 `[Enter] 回车键`，此时程序开始录制你的声音。
3. 说话完毕后，再次按下 `[Enter] 回车键`，程序将停止录制。
4. 程序将自动进行预处理和推理流（由于在树莓派上使用 800M+ 的大模型进行 CPU 硬算需要数十秒，请耐心等待！）。
5. 成功后，你将看到翻译好的温州方言文本。

*(由于本项目的树莓派还没配置外置专用按钮，暂时所连接电脑的键盘进行操控，但是模型是完全部署在树莓派上并且用树莓派进行运行的)*

## 项目结构
```
wenzhou-asr-pi
├── src
│   ├── main.py          # 包含带麦克风输入的人机交互主循环
│   ├── inference.py     # 处理模型权重的组合、读取并进行 Whisper 格式的预处理。
│   └── download_base.py # 用于从 Huggingface 预先下载大模型基座，对于已经自带 Whisper 基座的版本可以忽略
└── README.md
```