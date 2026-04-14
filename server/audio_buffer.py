"""
音频缓冲区

累积接收的 PCM 二进制数据，返回累积音频张量
"""
import numpy as np
import torch
from typing import Generator, Optional


class AudioBuffer:
    """
    PCM 音频缓冲区

    累积接收的音频数据，返回从0到当前时刻的累积音频（用于流式识别）
    """

    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.72):
        """
        初始化音频缓冲区

        Args:
            sample_rate: 音频采样率
            chunk_duration: 流式处理的音频块时长（秒）
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.buffer = bytearray()
        self.bytes_per_sample = 2  # int16
        self.last_sent_duration = 0.0  # 上次发送到的时长位置

    def append(self, pcm_data: bytes) -> None:
        """
        添加 PCM 数据到缓冲区

        Args:
            pcm_data: PCM 格式的二进制音频数据（16-bit signed, little-endian）
        """
        self.buffer.extend(pcm_data)

    def get_cumulative_chunks(self) -> Generator[torch.Tensor, None, None]:
        """
        获取累积音频块（用于流式识别）

        每次返回从0到当前时刻的完整累积音频，不是增量。
        这与 demo2.py 的逻辑一致：每次读取 duration=cum_duration

        Yields:
            累积音频张量，shape: (samples,)
        """
        current_duration = len(self.buffer) / (self.sample_rate * self.bytes_per_sample)

        # 检查是否有新的完整 chunk
        while current_duration >= self.last_sent_duration + self.chunk_duration:
            self.last_sent_duration += self.chunk_duration
            # 返回从0到当前时刻的累积音频
            cum_bytes = int(self.last_sent_duration * self.sample_rate * self.bytes_per_sample)
            # 确保字节对齐（int16 需要 2 字节对齐）
            cum_bytes = (cum_bytes // 2) * 2
            if cum_bytes <= len(self.buffer):
                yield self._pcm_to_tensor(bytes(self.buffer[:cum_bytes]))

    def get_all_cumulative(self) -> torch.Tensor:
        """
        获取所有缓冲的累积音频（用于离线识别）

        Returns:
            完整累积音频张量，shape: (samples,)
        """
        # 确保字节对齐（int16 需要 2 字节对齐）
        aligned_len = (len(self.buffer) // 2) * 2
        return self._pcm_to_tensor(bytes(self.buffer[:aligned_len]))

    def get_duration(self) -> float:
        """
        获取当前缓冲的音频时长（秒）

        Returns:
            音频时长
        """
        return len(self.buffer) / (self.sample_rate * self.bytes_per_sample)

    def clear(self) -> None:
        """清空缓冲区"""
        self.buffer.clear()
        self.last_sent_duration = 0.0

    def _pcm_to_tensor(self, pcm_bytes: bytes) -> torch.Tensor:
        """
        PCM bytes 转 torch tensor

        Args:
            pcm_bytes: PCM 格式的二进制数据

        Returns:
            归一化的音频张量，范围 [-1.0, 1.0]
        """
        # 从 int16 转换为 float32，并归一化到 [-1.0, 1.0]
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.tensor(audio)
