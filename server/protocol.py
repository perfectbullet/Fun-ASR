"""
FunASR 协议编解码

处理客户端配置消息和服务端识别结果的编解码
"""
import json
from typing import Dict, Any


class FunASRProtocol:
    """FunASR WebSocket 协议处理器"""

    @staticmethod
    def parse_config(json_str: str) -> Dict[str, Any]:
        """
        解析客户端配置消息

        Args:
            json_str: JSON 格式的配置字符串

        Returns:
            解析后的配置字典

        客户端配置格式:
        {
            "mode": "2pass",
            "chunk_size": [5, 10, 5],
            "chunk_interval": 10,
            "encoder_chunk_look_back": 4,
            "decoder_chunk_look_back": 0,
            "wav_name": "demo",
            "is_speaking": true,
            "hotwords": "{\"词 20\"}",
            "itn": true,
            "audio_fs": 16000,
            "wav_format": "pcm"
        }
        """
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            # 解析失败，返回默认配置
            return {
                "mode": "2pass",
                "hotwords": "",
                "itn": True,
                "wav_name": "unknown",
                "is_speaking": True,
            }

        return {
            "mode": data.get("mode", "2pass"),
            "hotwords": data.get("hotwords", ""),
            "itn": data.get("itn", True),
            "wav_name": data.get("wav_name", "unknown"),
            "is_speaking": data.get("is_speaking", True),
            # 忽略的兼容参数
            "chunk_size": data.get("chunk_size", [5, 10, 5]),
            "chunk_interval": data.get("chunk_interval", 10),
            "encoder_chunk_look_back": data.get("encoder_chunk_look_back", 4),
            "decoder_chunk_look_back": data.get("decoder_chunk_look_back", 0),
            "audio_fs": data.get("audio_fs", 16000),
            "wav_format": data.get("wav_format", "pcm"),
        }

    @staticmethod
    def encode_result(text: str, wav_name: str, is_final: bool, mode: str = "2pass-online") -> str:
        """
        编码识别结果消息

        Args:
            text: 识别的文本内容
            wav_name: 音频文件名标识
            is_final: 是否为最终结果
            mode: 结果类型 ("2pass-online" 或 "2pass-offline")

        Returns:
            JSON 格式的结果字符串

        结果格式:
        {
            "mode": "2pass-online",
            "text": "识别出的文本内容",
            "wav_name": "demo",
            "is_final": false
        }
        """
        result = {
            "mode": mode,
            "text": text,
            "wav_name": wav_name,
            "is_final": is_final,
        }
        return json.dumps(result, ensure_ascii=False)

    @staticmethod
    def parse_hotwords(hotwords_str: str) -> list:
        """
        解析热词字符串

        Args:
            hotwords_str: 热词 JSON 字符串，格式如 "{\"词 20\", \"另一个词 10\"}"

        Returns:
            热词列表
        """
        if not hotwords_str:
            return []

        try:
            hotwords_data = json.loads(hotwords_str)
            if isinstance(hotwords_data, dict):
                return list(hotwords_data.keys())
            elif isinstance(hotwords_data, list):
                return hotwords_data
            return []
        except json.JSONDecodeError:
            # 如果不是 JSON 格式，尝试按逗号分割
            return [w.strip() for w in hotwords_str.split(",") if w.strip()]
