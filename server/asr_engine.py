"""
ASR 引擎封装

封装 FunASRNano 模型，提供流式和离线推理接口
"""
import torch
from typing import Dict, Any, Tuple, Optional, List
from model import FunASRNano
from .logger import get_logger

logger = get_logger(__name__)


class ASREngine:
    """
    ASR 模型引擎

    封装 FunASRNano 模型，提供流式和离线推理接口
    """

    def __init__(self, model_dir: str, device: str = "cuda:0"):
        """
        初始化 ASR 引擎

        Args:
            model_dir: 模型目录路径
            device: 运行设备
        """
        self.model_dir = model_dir
        self.device = device
        self.model = None
        self.kwargs = None
        self.tokenizer = None
        self._model_loaded = False

    def _load_model(self):
        """延迟加载模型"""
        if self._model_loaded:
            return

        try:
            logger.info(f"Loading ASR model from {self.model_dir} on {self.device}...")
            
            self.model, self.kwargs = FunASRNano.from_pretrained(
                model=self.model_dir,
                device=self.device,
            )
            self.model.eval()
            self.tokenizer = self.kwargs.get("tokenizer")
            self._model_loaded = True
            logger.info("ASR model loaded successfully")

            # 【调试】保存模型加载信息
            import json
            import time
            model_info = {
                "timestamp": time.time(),
                "model_dir": self.model_dir,
                "device": self.device,
                "tokenizer_type": str(type(self.tokenizer)),
                "vocab_size": getattr(self.tokenizer, "vocab_size", "unknown") if self.tokenizer else "none",
            }
            with open("debug_asr_model_info.json", "w", encoding="utf-8") as f:
                json.dump(model_info, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to load ASR model: {e}")
            raise

    def load_model(self):
        """加载模型（在服务启动时调用）"""
        self._load_model()

    def process_stream(
        self,
        audio_tensor: torch.Tensor,
        prev_text: str = "",
        hotwords: Optional[str] = None,
        itn: bool = True,
        language: str = "中文"
    ) -> Tuple[str, Dict[str, Any]]:
        """
        流式处理累积音频，返回中间结果

        注意：audio_tensor 是从0到当前时刻的累积音频，不是增量音频。
        每次 inference 都会重新编码整个累积音频（有重复计算，但保证准确性）。

        Args:
            audio_tensor: 累积音频张量
            prev_text: 之前识别的文本（用于保持上下文连续性）
            hotwords: 热词 JSON 字符串
            itn: 是否进行文本规整
            language: 目标语言

        Returns:
            (识别文本, 完整结果字典)
        """
        # self._load_model()
        
        # results, meta_data = self.model.inference(
        #     data_in=[audio_tensor],
        #     prev_text=prev_text,
        #     hotwords=hotwords,
        #     itn=itn,
        #     language=language,
        #     **self.kwargs
        # )
        # 按时间撮保存 results 为json文件用于观察推理结果
        # if results and len(results) > 0:
        #     text = results[0].get("text", "")

        #     # 【调试】保存推理结果
        #     import json
        #     import time
        #     debug_data = {
        #         "timestamp": time.time(),
        #         "audio_length_samples": len(audio_tensor),
        #         "audio_duration_sec": round(len(audio_tensor) / 16000, 3),
        #         "prev_text": prev_text,
        #         "prev_text_length": len(prev_text),
        #         "result_text": text,
        #         "result_text_length": len(text),
        #         "text_delta": text[len(prev_text):] if text.startswith(prev_text) else f"[not prefix, delta estimation: {text[:20]}...]",
        #         "hotwords": hotwords,
        #         "itn": itn,
        #         "language": language,
        #     }
        #     with open("debug_asr_stream_results.jsonl", "a", encoding="utf-8") as f:
        #         f.write(json.dumps(debug_data, ensure_ascii=False) + "\n")
        #     with open("debug_asr_stream_inference_results.jsonl", "a", encoding="utf-8") as f:
        #         f.write(json.dumps(results, ensure_ascii=False) + "\n")
        #     logger.info(f"process_stream text is: {text}")
        #     return text, results[0]
        logger.info("process_stream text is empty")
        return "", {}

    def process_final(
        self,
        audio_tensor: torch.Tensor,
        hotwords: Optional[str] = None,
        itn: bool = True,
        language: str = "中文"
    ) -> str:
        """
        完整音频识别，返回最终纠正结果

        这是 2pass 中的 offline 阶段，用于纠正流式结果的偏差。

        Args:
            audio_tensor: 完整音频张量
            hotwords: 热词 JSON 字符串
            itn: 是否进行文本规整
            language: 目标语言

        Returns:
            识别文本
        """
        self._load_model()

        # 从文件加载热词
        hotwords = self._load_hotwords_from_file()
        # hotwords = ["不等式", "求函数", "化简", "已知函数", "集合", "打断一下", "设函数", "已知"]
        logger.info(f"hotwords_list len is {len(hotwords)}")
        try:
            results, meta_data = self.model.inference(
                data_in=[audio_tensor],
                hotwords=hotwords,
                **self.kwargs
            )

            if results and len(results) > 0:
                return results[0].get("text", "")
            return ""

        except Exception as e:
            logger.error(f"Final processing error: {e}")
            return ""

    def _load_hotwords_from_file(self, filepath: str = "math_keywords_weighted.txt") -> List[str]:
        """
        从文件加载热词列表

        Args:
            filepath: 热词文件路径，每行一个热词

        Returns:
            热词列表
        """
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                hotwords = [line.strip() for line in f if line.strip()]
            logger.info(f"Loaded {len(hotwords)} hotwords from {filepath}")
            return hotwords
        except FileNotFoundError:
            logger.warning(f"Hotwords file {filepath} not found, using empty list")
            return []
        except Exception as e:
            logger.error(f"Error loading hotwords file: {e}")
            return []

    def _parse_hotwords(self, hotwords_str: Optional[str]) -> List[str]:
        """
        解析热词字符串

        Args:
            hotwords_str: 热词 JSON 字符串

        Returns:
            热词列表
        """
        if not hotwords_str:
            return []

        try:
            import json
            hotwords_data = json.loads(hotwords_str)
            if isinstance(hotwords_data, dict):
                return list(hotwords_data.keys())
            elif isinstance(hotwords_data, list):
                return hotwords_data
            return []
        except json.JSONDecodeError:
            # 如果不是 JSON 格式，尝试按逗号分割
            return [w.strip() for w in hotwords_str.split(",") if w.strip()]
