"""
服务配置
"""
import torch


class ServerConfig:
    """WebSocket 服务配置"""

    # 服务监听地址
    HOST = "0.0.0.0"
    PORT = 10095

    # 模型配置
    MODEL_DIR = "./models/Fun-ASR-Nano-2512"

    # 设备配置
    DEVICE = "cuda:0"

    # 并发控制
    MAX_CONCURRENT = 4  # 最大并发推理数

    # 音频配置
    SAMPLE_RATE = 16000
    CHUNK_DURATION = 0.72  # 流式处理的音频块时长（秒），与 demo2.py 一致

    # VAD 配置
    VAD_SILENCE_BUFFER = 2000  # VAD 检测到语音结束后的静音缓冲（毫秒）
    
    # 日志配置
    LOG_LEVEL = "INFO"

    