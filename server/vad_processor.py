"""
VAD (Voice Activity Detection) 语音活动检测处理器

使用 funasr 内置的 fsmn-vad 模型检测语音开始和结束
"""
import logging
import tempfile
import torch
from typing import Optional, List
from funasr import AutoModel

logger = logging.getLogger(__name__)


class VADProcessor:
    """
    VAD 语音活动检测处理器

    使用 funasr 内置的 fsmn-vad 模型检测语音分段
    """

    def __init__(self, device: str = "cuda:0", silence_buffer_ms: int = 500):
        """
        初始化 VAD 处理器

        Args:
            device: 运行设备
            silence_buffer_ms: 静音缓冲时长（毫秒），检测到语音结束后等待的静音时长
        """
        self.device = device
        self.silence_buffer_ms = silence_buffer_ms
        self.vad_model = None
        self.segments: List[List[int]] = []  # VAD 分段结果 [[start_ms, end_ms], ...]
        self.last_end_time = 0  # 上次检测到的语音结束时间
        self._model_loaded = False

    def load_model(self):
        """加载 VAD 模型（在服务启动时调用）"""
        if self._model_loaded:
            return
        try:
            logger.info(f"Loading VAD model on {self.device}...")
            self.vad_model = AutoModel(
                model="fsmn-vad",
                device=self.device,
                # disable_update=True,
                # disable_log=True,     # 禁用日志输出
                disable_pbar=True      # 禁用进度条和速度统计
            )
            self._model_loaded = True
            logger.info("VAD model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load VAD model: {e}")
            raise

    def process(self, audio_tensor: torch.Tensor, sample_rate: int = 16000) -> Optional[str]:
        """
        处理音频，返回 VAD 状态变化

        Args:
            audio_tensor: 累积音频张量 (torch.Tensor), shape: (samples,)
            sample_rate: 采样率

        Returns:
            "speech_end": 检测到语音结束（触发 offline 识别）
            None: 无状态变化
        """
        self.load_model()

        audio_duration_ms = int(len(audio_tensor) / sample_rate * 1000)

        # 只有当音频长度超过一定阈值时才进行 VAD 检测
        if audio_duration_ms < 500:
            return None

        try:
            # funasr VAD 需要音频文件路径
            # 将音频保存到临时文件
            import numpy as np
            import os

            audio_np = audio_tensor.cpu().numpy()

            # 创建临时 WAV 文件
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_path = tmp_file.name

            try:
                # 写入 WAV 文件
                import wave
                with wave.open(tmp_path, 'wb') as wav_file:
                    wav_file.setnchannels(1)  # 单声道
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(sample_rate)
                    # 转换为 int16
                    audio_int16 = (audio_np * 32768).astype(np.int16)
                    wav_file.writeframes(audio_int16.tobytes())

                # 调用 VAD 模型
                result = self.vad_model.generate(
                    input=tmp_path,
                    cache={},
                    batch_size=1
                )
                
                # 解析 VAD 结果
                # result[0]["value"]: [[start_ms, end_ms], ...]
                if result and len(result) > 0:
                    value = result[0].get("value", [])
                    if isinstance(value, list):
                        self.segments = value

                        # 检查是否有新的语音段结束
                        for seg in self.segments:
                            if len(seg) >= 2:
                                start_ms, end_ms = seg[0], seg[1]
                                # 如果检测到语音段结束，且结束时间发生变化
                                if end_ms > self.last_end_time:
                                    # 检查之后是否有足够的静音
                                    if audio_duration_ms >= end_ms + self.silence_buffer_ms:
                                        self.last_end_time = end_ms
                                        logger.debug(f"VAD detected speech end at {end_ms}ms")
                                        return "speech_end"

            finally:
                # 清理临时文件
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        except Exception as e:
            logger.error(f"VAD processing error: {e}")

        return None

    def get_speech_segments(self) -> List[List[int]]:
        """
        获取检测到的语音分段

        Returns:
            语音分段列表 [[start_ms, end_ms], ...]
        """
        return self.segments

    def reset(self) -> None:
        """重置 VAD 状态（新一轮识别）"""
        self.segments = []
        self.last_end_time = 0
