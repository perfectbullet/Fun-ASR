"""
WebSocket 服务主入口

实现 2pass 模式的 WebSocket 语音识别服务
"""
import os
import wave
import numpy as np
from datetime import datetime
from fastapi import WebSocket, WebSocketDisconnect

from .asr_engine import ASREngine
from .connection_manager import ConnectionManager, ConnectionState
from .protocol import FunASRProtocol
from .logger import get_logger

logger = get_logger(__name__)


class WebSocketServer:
    """
    WebSocket 语音识别服务

    实现 2pass 模式：
    - Online Pass: 流式返回中间结果
    - Offline Pass: 语音结束后返回最终纠正结果
    """

    def __init__(self, asr_engine: ASREngine, manager: ConnectionManager):
        """
        初始化 WebSocket 服务

        Args:
            asr_engine: ASR 引擎
            manager: 连接管理器
        """
        self.asr = asr_engine
        self.manager = manager
        self.protocol = FunASRProtocol()

    async def handle_client(self, websocket: WebSocket):
        """
        处理客户端连接

        Args:
            websocket: WebSocket 连接对象
        """
        state = await self.manager.connect(websocket)

        try:
            while True:
                message = await websocket.receive()

                # 检查连接是否关闭（FastAPI WebSocket 特性）
                if message.get("type") == "websocket.disconnect":
                    logger.info(f"Client {state.client_id} disconnected (disconnect message)")
                    break

                # JSON 配置消息
                if "text" in message:
                    await self._handle_config_message(websocket, state, message["text"])

                # 二进制音频消息
                elif "bytes" in message:
                    await self._handle_audio_message(websocket, state, message["bytes"])

        except WebSocketDisconnect:
            logger.info(f"Client {state.client_id} disconnected normally")
            self.manager.disconnect(websocket)

        except RuntimeError as e:
            # 处理 "Cannot call receive once a disconnect message has been received" 错误
            if "disconnect" in str(e):
                logger.info(f"Client {state.client_id} disconnected (RuntimeError)")
            else:
                logger.error(f"RuntimeError for client {state.client_id}: {e}")
            self.manager.disconnect(websocket)

        except Exception as e:
            logger.error(f"Error handling client {state.client_id}: {e}", exc_info=True)
            # 异常时返回空文本，不断开连接
            try:
                wav_name = state.config.get("wav_name", "unknown")
                response = self.protocol.encode_result("", wav_name, is_final=True)
                await websocket.send_text(response)
            except:
                pass
            self.manager.disconnect(websocket)

    async def _handle_config_message(self, websocket: WebSocket, state: ConnectionState, json_str: str):
        """
        处理配置消息

        Args:
            websocket: WebSocket 连接对象
            state: 连接状态
            json_str: JSON 格式的配置字符串
        """
        # 解析配置
        config = self.protocol.parse_config(json_str)
        logger.info(f"Client {state.client_id} config updated: json_str={json_str}")
        state.config.update(config)
        state.is_speaking = config.get("is_speaking", True)

        logger.info(f"Client {state.client_id} config updated: is_speaking={state.is_speaking}")

        # 收到结束信号 → 触发 offline 识别
        if not state.is_speaking:
            await self._send_offline_result(websocket, state)

    async def _handle_audio_message(self, websocket: WebSocket, state: ConnectionState, audio_data: bytes):
        """
        处理音频消息

        Args:
            websocket: WebSocket 连接对象
            state: 连接状态
            audio_data: PCM 格式的二进制音频数据
        """
        # 添加到缓冲区
        state.audio_buffer.append(audio_data)

        # VAD 检测
        try:
            vad_event = state.vad.process(
                state.audio_buffer.get_all_cumulative(),
                sample_rate=16000
            )
        except Exception as e:
            logger.error(f"VAD processing error for client {state.client_id}: {e}")
            vad_event = None

        # 流式处理 (online pass)
        if state.is_speaking:
            await self._process_online(websocket, state)

        # VAD 检测到语音结束 → 触发 offline 识别
        if vad_event == "speech_end":
            logger.info(f"Client {state.client_id}: VAD detected speech end, sending offline result")
            await self._send_offline_result(websocket, state)

    async def _process_online(self, websocket: WebSocket, state: ConnectionState):
        """
        Online Pass: 流式处理并发送中间结果

        参考逻辑 (demo2.py:29-35):
        - 每隔 0.72 秒处理一次累积音频
        - 使用 prev_text 保持上下文连续性
        - 发送 is_final=false 的中间结果

        Args:
            websocket: WebSocket 连接对象
            state: 连接状态
        """
        for cum_audio in state.audio_buffer.get_cumulative_chunks():
            try:
                # 解析热词
                hotwords = state.config.get("hotwords", "")
                itn = state.config.get("itn", True)
                # logger.info(f"_process_online hotwords is {hotwords}, prev_text is {state.prev_text}")
                logger.info(f"get cum_audio len is {len(cum_audio)}")
                # 流式识别
                text = ""
                # text, _ = self.asr.process_stream(
                #     cum_audio,
                #     prev_text=state.prev_text,
                #     hotwords=hotwords,
                #     itn=itn
                # )

                # 更新累积文本
                state.prev_text = text

                # 发送中间结果
                wav_name = state.config.get("wav_name", "unknown")
                response = self.protocol.encode_result(
                    text=text,
                    wav_name=wav_name,
                    is_final=False,
                    mode="2pass-online"
                )
                await websocket.send_text(response)
                logger.debug(f"Client {state.client_id}: sent online result: {text[:50]}...")

            except Exception as e:
                logger.error(f"Error in online processing for client {state.client_id}: {e}")

    async def _send_offline_result(self, websocket: WebSocket, state: ConnectionState):
        """
        Offline Pass: 发送最终离线识别结果（纠正）

        这是 2pass 中的第二阶段，用完整音频重新识别
        用于纠正流式结果的偏差（标点、末尾词等）

        Args:
            websocket: WebSocket 连接对象
            state: 连接状态
        """
        # 获取完整音频
        full_audio = state.audio_buffer.get_all_cumulative()

        # 【调试】保存完整音频到文件
        try:
            debug_dir = "full_audio"
            os.makedirs(debug_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            wav_filename = os.path.join(debug_dir, f"{timestamp}.wav")

            audio_np = full_audio.cpu().numpy()
            with wave.open(wav_filename, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                audio_int16 = (audio_np * 32768).astype(np.int16) if audio_np.max() <= 1.0 else audio_np.astype(np.int16)
                wf.writeframes(audio_int16.tobytes())
            logger.info(f"[DEBUG] Saved full audio to {wav_filename}")
        except Exception as e:
            logger.error(f"[DEBUG] Failed to save audio: {e}")

        # 如果音频太短，不处理
        if full_audio.numel() == 0:
            logger.warning(f"Client {state.client_id}: no audio data for offline processing")
            return

        try:
            # 离线识别
            final_text = self.asr.process_final(
                full_audio,
            )
            # 发送最终结果
            wav_name = state.config.get("wav_name", "unknown")
            response = self.protocol.encode_result(
                text=final_text,
                wav_name=wav_name,
                is_final=True,
                mode="2pass-offline"
            )
            await websocket.send_text(response)
            logger.info(f"Client {state.client_id}: sent offline result: {final_text}")

        except Exception as e:
            logger.error(f"Error in offline processing for client {state.client_id}: {e}")
            # 发送空文本作为错误处理
            wav_name = state.config.get("wav_name", "unknown")
            response = self.protocol.encode_result(
                text="",
                wav_name=wav_name,
                is_final=True,
                mode="2pass-offline"
            )
            await websocket.send_text(response)

        finally:
            # 重置状态，准备下一轮识别
            state.reset_for_new_utterance()
