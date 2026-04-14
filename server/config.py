"""
服务配置
"""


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

    # VAD 模型参数（通过 vad_kwargs 传递给 fsmn-vad）
    VAD_MAX_END_SILENCE_TIME = 2000  # VAD: 连续静音多久触发分段（毫秒）
    VAD_SPEECH_TO_SIL_TIME_THRES = 300  # VAD: 从语音到静音需要的时间（毫秒）
    VAD_MAX_SINGLE_SEGMENT_TIME = 60000  # VAD: 单段最大时长（毫秒）
    
    # 日志配置
    LOG_LEVEL = "INFO"

    