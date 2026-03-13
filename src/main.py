import os
import sounddevice as sd
import numpy as np
import wave
import queue
import threading
from inference import ASRModel

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'checkpoint-2000')
    base_model_path = os.path.join(base_dir, 'models', 'whisper-base')

    print("正在加载 Whisper 模型，请稍候...")
    model = ASRModel(model_path, base_model_path=base_model_path)
    print("模型加载完成！\n")

    # 使用 USB 麦克风通常支持的默认重采样率（如44.1kHz或48kHz），防止报错
    # 我们会在后面通过代码将其转为模型所需的 16kHz
    sample_rate_device = 44100 
    sample_rate_model = 16000
    channels = 1
    while True:
        try:
            input("==== 按下 [Enter] 键开始录音 (按 Ctrl+C 退出程序) ====")
            
            q = queue.Queue()
            def callback(indata, frames, time, status):
                if status:
                    print(status, flush=True)
                q.put(indata.copy())

            # 开始录音流 (使用设备的采样率)
            stream = sd.InputStream(samplerate=sample_rate_device, channels=channels, callback=callback)
            with stream:
                print("正在录音... (再次按下 [Enter] 键结束录制)")
                input()
            
            print("录音结束，正在处理识别，请稍候...")
            
            # 将队列中的音频数据拼起来
            audio_data = []
            while not q.empty():
                audio_data.append(q.get())
            audio_data = np.concatenate(audio_data, axis=0)
            # 必须进行采样率转换是因为廉价麦克风大概率是锁死在 44100Hz 或 48000Hz 的，而模型需要 16000Hz，否则会报错采样率不匹配
            import scipy.signal
            number_of_samples = round(len(audio_data) * float(sample_rate_model) / sample_rate_device)
            audio_data = scipy.signal.resample(audio_data, number_of_samples)

            # 保存为临时文件
            temp_wav = os.path.join(base_dir, 'temp_record.wav')
            with wave.open(temp_wav, 'wb') as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate_model)
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())

            # 预测输出
            result = model.transcribe(temp_wav)
            print("\n-------------------------")
            print(f"识别结果: {result}")
            print("-------------------------\n")
            
        except KeyboardInterrupt:
            print("\n退出程序。")
            break

if __name__ == "__main__":
    main()