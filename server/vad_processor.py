"""
VAD (Voice Activity Detection) 语音活动检测处理器

使用 funasr 内置的 fsmn-vad 模型检测语音开始和结束
重构版本：移除应用层参数，只使用 VAD 模型参数

架构说明：
- VADModel: 单例 VAD 模型（所有连接共享，类似 ASREngine）
- VADProcessor: 每连接独立的处理器（维护独立状态，类似 ConnectionState.prev_text）
"""
import tempfile
import json
import time
import os
import wave
import numpy as np
import torch
from typing import Optional, List, Dict, Any
from funasr import AutoModel
from .logger import get_logger

logger = get_logger(__name__)


class VADModel:
    """
    VAD 模型单例（所有连接共享）

    类似 ASREngine，负责模型推理，不维护连接状态
    """

    _instance = None
    _model = None
    _initialized = False

    def __new__(cls):
        """确保单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def load_model(
        cls,
        device: str = "cuda:0",
        max_end_silence_time: int = 2500,
        speech_to_sil_time_thres: int = 300,
        max_single_segment_time: int = 30000,
    ):
        """
        加载 VAD 模型（仅一次）

        Args:
            device: 运行设备
            max_end_silence_time: VAD 模型 - 连续静音多久触发分段（毫秒）
            speech_to_sil_time_thres: VAD 模型 - 从语音到静音需要的时间（毫秒）
            max_single_segment_time: VAD 模型 - 单段最大时长（毫秒）
        """
        if cls._initialized:
            return

        try:
            logger.info(f"Loading VAD model on {device} (shared singleton)...")
            logger.info(f"VAD parameters: max_end_silence_time={max_end_silence_time}ms, "
                       f"speech_to_sil_time_thres={speech_to_sil_time_thres}ms, "
                       f"max_single_segment_time={max_single_segment_time}ms")
            print(f"Loading VAD model on {device} (shared singleton)...")
            print(f"VAD parameters: max_end_silence_time={max_end_silence_time}ms, "
                       f"speech_to_sil_time_thres={speech_to_sil_time_thres}ms, "
                       f"max_single_segment_time={max_single_segment_time}ms")

            cls._model = AutoModel(
                model="fsmn-vad",
                device=device,
                disable_pbar=True,
                max_end_silence_time=max_end_silence_time,
                speech_to_sil_time_thres=speech_to_sil_time_thres,
                max_single_segment_time=max_single_segment_time,
            )
            cls._initialized = True
            logger.info("VAD model loaded successfully (shared singleton)")

            # 【调试】保存 VAD 配置
            cls._save_debug_config(
                device=device,
                max_end_silence_time=max_end_silence_time,
                speech_to_sil_time_thres=speech_to_sil_time_thres,
                max_single_segment_time=max_single_segment_time,
            )

        except Exception as e:
            logger.error(f"Failed to load VAD model: {e}")
            raise

    @classmethod
    def get_model(cls):
        """获取 VAD 模型实例"""
        if not cls._initialized:
            raise RuntimeError("VAD model not loaded. Call load_model() first.")
        return cls._model

    @classmethod
    def _save_debug_config(cls, device: str, max_end_silence_time: int,
                          speech_to_sil_time_thres: int, max_single_segment_time: int):
        """保存 VAD 配置到调试文件"""
        vad_config = {
            "device": device,
            "vad_model_params": {
                "max_end_silence_time": max_end_silence_time,
                "speech_to_sil_time_thres": speech_to_sil_time_thres,
                "max_single_segment_time": max_single_segment_time,
            },
            "timestamp": time.time(),
        }
        with open("debug_vad_config.json", "w", encoding="utf-8") as f:
            json.dump(vad_config, f, ensure_ascii=False, indent=2)
        logger.debug("VAD config saved to debug_vad_config.json")


class VADProcessor:
    """
    VAD 语音活动检测处理器（重构版）

    架构说明：
    - 使用共享的 VADModel 单例进行推理（类似 ASREngine）
    - 维护每个连接的独立状态（类似 ConnectionState.prev_text）
    - 状态包括：segments, last_end_time, _debug_counter

    核心改进：
    1. 移除应用层参数（silence_buffer_ms, min_audio_duration）
    2. 只使用 VAD 模型参数（通过 vad_kwargs 传递）
    3. 简化触发逻辑：VAD 返回分段 → 直接触发 offline
    4. 使用共享模型，避免每个连接重复加载
    """

    def __init__(
        self,
        device: str = "cuda:0",
        max_end_silence_time: int = 2500,
        speech_to_sil_time_thres: int = 300,
        max_single_segment_time: int = 30000,
    ):
        """
        初始化 VAD 处理器

        Args:
            device: 运行设备
            max_end_silence_time: VAD 模型 - 连续静音多久触发分段（毫秒）
            speech_to_sil_time_thres: VAD 模型 - 从语音到静音需要的时间（毫秒）
            max_single_segment_time: VAD 模型 - 单段最大时长（毫秒）
        """
        # 保存 VAD 参数（用于触发逻辑）
        self.max_end_silence_time = max_end_silence_time
        self.speech_to_sil_time_thres = speech_to_sil_time_thres
        self.max_single_segment_time = max_single_segment_time

        # 🔥 每连接独立的运行时状态（不包含模型）
        self.segments: List[List[int]] = []  # VAD 分段结果 [[start_ms, end_ms], ...]
        self.last_end_time = 0  # 上次检测到的语音结束时间
        self._debug_counter = 0  # 调试用：计数器

        # 确保 VAD 模型已加载（共享单例）
        VADModel.load_model(
            device=device,
            max_end_silence_time=max_end_silence_time,
            speech_to_sil_time_thres=speech_to_sil_time_thres,
            max_single_segment_time=max_single_segment_time,
        )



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
        audio_duration_ms = int(len(audio_tensor) / sample_rate * 1000)

        # 简化：只有当音频长度 ≥ 500ms 时才进行 VAD 检测
        # （过滤掉极短的音频，避免频繁调用）
        if audio_duration_ms < 500:
            return None

        try:
            # 保存到临时 WAV 文件（funasr VAD 需要文件路径）
            tmp_path = self._save_temp_wav(audio_tensor, sample_rate)

            try:
                # 获取共享 VAD 模型
                vad_model = VADModel.get_model()

                # 调用 VAD 模型
                result = vad_model.generate(
                    input=tmp_path,
                    cache={},
                    batch_size=1
                )

                # 保存原始结果
                self._save_debug_result(audio_duration_ms, result)

                # 解析 VAD 结果并检测 speech_end
                return self._parse_vad_result(result, audio_duration_ms)

            finally:
                # 清理临时文件
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        except Exception as e:
            logger.error(f"VAD processing error: {e}")
            return None

    def _save_temp_wav(self, audio_tensor: torch.Tensor, sample_rate: int) -> str:
        """保存音频到临时 WAV 文件"""
        audio_np = audio_tensor.cpu().numpy()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = tmp_file.name

        with wave.open(tmp_path, 'wb') as wav_file:
            wav_file.setnchannels(1)  # 单声道
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            # 转换为 int16
            audio_int16 = (audio_np * 32768).astype(np.int16)
            wav_file.writeframes(audio_int16.tobytes())

        return tmp_path

    def _save_debug_result(self, audio_duration_ms: int, result: Any):
        """保存 VAD 原始结果到调试文件"""
        self._debug_counter += 1
        debug_result = {
            "counter": self._debug_counter,
            "timestamp": time.time(),
            "audio_duration_ms": audio_duration_ms,
            "vad_raw_result": result[0] if result and len(result) > 0 else {},
            "segments_before_filter": self.segments,
        }
        with open("debug_vad_results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(debug_result, ensure_ascii=False) + "\n")

    def _parse_vad_result(self, result: Any, audio_duration_ms: int) -> Optional[str]:
        """
        解析 VAD 结果，检测 speech_end

        恢复之前可工作的逻辑，同时保留新的参数传递方式
        """
        if not result or len(result) == 0:
            return None

        value = result[0].get("value", [])
        if not isinstance(value, list):
            return None

        self.segments = value

        # 遍历所有段，检查是否有新的语音段结束
        for seg in self.segments:
            if len(seg) >= 2:
                start_ms, end_ms = seg[0], seg[1]
                # 如果检测到语音段结束，且结束时间发生变化
                if end_ms > self.last_end_time:
                    # 🔥 关键：检查音频时长是否已经超过该段结束 + 应用层缓冲
                    # 这里使用 max_end_silence_time 作为应用层缓冲时间
                    if audio_duration_ms >= end_ms + self.max_end_silence_time:
                        self.last_end_time = end_ms
                        logger.info(f"VAD detected speech end at {end_ms}ms "
                                   f"(segment: [{start_ms}, {end_ms}], "
                                   f"audio_duration: {audio_duration_ms}ms)")
                        return "speech_end"

        return None

    def _save_debug_analysis(self, analysis: Dict[str, Any]):
        """保存 VAD 分析结果到调试文件"""
        with open("debug_vad_analysis.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(analysis, ensure_ascii=False) + "\n")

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
        logger.debug("VAD state reset")
