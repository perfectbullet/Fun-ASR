"""
连接管理器

管理每个 WebSocket 连接的独立状态
"""

from typing import Dict, Optional
from fastapi import WebSocket

from .audio_buffer import AudioBuffer
from .vad_processor import VADProcessor
from .config import ServerConfig
from .logger import get_logger

logger = get_logger(__name__)


class ConnectionState:
    """
    每个连接的独立状态

    为每个 WebSocket 连接维护独立的配置和缓存
    """

    def __init__(self, websocket: WebSocket, chunk_duration: float = 0.72):
        """
        初始化连接状态

        Args:
            websocket: WebSocket 连接对象
            chunk_duration: 音频分块时长（秒）
        """
        self.websocket = websocket
        self.config = {"hotwords": ["化简", "集合"]}  # 客户端配置 (hotwords, itn 等)
        self.audio_buffer = AudioBuffer(chunk_duration=chunk_duration)
        self.vad = VADProcessor(
            device=ServerConfig.DEVICE,
            max_end_silence_time=ServerConfig.VAD_MAX_END_SILENCE_TIME,
            speech_to_sil_time_thres=ServerConfig.VAD_SPEECH_TO_SIL_TIME_THRES,
            max_single_segment_time=ServerConfig.VAD_MAX_SINGLE_SEGMENT_TIME,
        )
        self.prev_text = ""  # 流式累积文本
        self.is_speaking = True  # 是否继续说话
        self.client_id = id(websocket)  # 客户端唯一标识

    def reset_for_new_utterance(self):
        """重置状态，准备新一轮识别"""
        self.audio_buffer.clear()
        self.prev_text = ""
        self.is_speaking = True
        self.vad.reset()


class ConnectionManager:
    """
    管理所有 WebSocket 连接

    为每个连接维护独立的状态，支持多个客户端同时连接
    """

    def __init__(self, chunk_duration: float = 0.72):
        """
        初始化连接管理器

        Args:
            chunk_duration: 音频分块时长（秒）
        """
        self.connections: Dict[WebSocket, ConnectionState] = {}
        self.chunk_duration = chunk_duration

    async def connect(self, websocket: WebSocket) -> ConnectionState:
        """
        接受新连接

        Args:
            websocket: WebSocket 连接对象

        Returns:
            创建的连接状态对象
        """
        # 检查客户端请求的子协议
        requested_subprotocols = websocket.scope.get("subprotocols", [])
        logger.debug(f"Client requested subprotocols: {requested_subprotocols}")

        # 如果客户端请求了 "binary"，则使用它；否则不指定子协议
        if "binary" in requested_subprotocols:
            await websocket.accept(subprotocol="binary")
            logger.info(f"Accepted connection with subprotocol: binary")
        else:
            # 客户端没有请求 "binary"，接受连接但不指定子协议
            await websocket.accept()
            logger.info(f"Accepted connection without subprotocol")

        state = ConnectionState(websocket, chunk_duration=self.chunk_duration)
        self.connections[websocket] = state
        logger.info(
            f"Client {state.client_id} connected. Total connections: {len(self.connections)}"
        )
        return state

    def disconnect(self, websocket: WebSocket) -> Optional[ConnectionState]:
        """
        断开连接

        Args:
            websocket: WebSocket 连接对象

        Returns:
            断开的连接状态对象，如果连接不存在则返回 None
        """
        state = self.connections.pop(websocket, None)
        if state:
            logger.info(
                f"Client {state.client_id} disconnected. Total connections: {len(self.connections)}"
            )
        return state

    def get_state(self, websocket: WebSocket) -> Optional[ConnectionState]:
        """
        获取连接状态

        Args:
            websocket: WebSocket 连接对象

        Returns:
            连接状态对象，如果连接不存在则返回 None
        """
        return self.connections.get(websocket)

    def get_all_states(self) -> Dict[WebSocket, ConnectionState]:
        """
        获取所有连接状态

        Returns:
            所有连接状态的字典
        """
        return self.connections.copy()

    async def broadcast(self, message: str, exclude: Optional[WebSocket] = None):
        """
        向所有连接广播消息

        Args:
            message: 要广播的消息
            exclude: 要排除的连接
        """
        disconnected = []
        for websocket, state in self.connections.items():
            if websocket == exclude:
                continue
            try:
                await websocket.send_text(message)
            except Exception as e:
                logger.error(f"Error broadcasting to client {state.client_id}: {e}")
                disconnected.append(websocket)

        # 清理断开的连接
        for websocket in disconnected:
            self.disconnect(websocket)
