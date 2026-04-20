#!/usr/bin/env python3
"""
FunASR WebSocket 语音识别服务启动脚本

运行 WebSocket 服务，兼容 FunASR 客户端协议
"""
import argparse
import logging

import uvicorn

from fastapi import FastAPI, WebSocket
from fastapi.responses import PlainTextResponse

from server.config import ServerConfig
from server.websocket_server import WebSocketServer
from server.asr_engine import ASREngine
from server.connection_manager import ConnectionManager, ConnectionState
from server.vad_processor import VADModel
from server.logger import setup_logger, UVICORN_LOG_CONFIG

# 配置根日志（所有模块继承此配置）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = setup_logger(__name__)


def create_app(config: ServerConfig):
    """
    创建 FastAPI 应用

    Args:
        config: 服务配置

    Returns:
        FastAPI 应用实例
    """
    app = FastAPI(title="FunASR WebSocket Server", version="0.1.0")

    # 初始化 ASR 引擎（单例）
    logger.info("Initializing ASR engine...")
    asr_engine = ASREngine(config.MODEL_DIR, config.DEVICE)
    # 预加载模型
    asr_engine.load_model()
    logger.info("ASR engine initialized")

    # 初始化连接管理器
    manager = ConnectionManager(chunk_duration=config.CHUNK_DURATION)

    # 初始化 WebSocket 服务
    server = WebSocketServer(asr_engine, manager)

    # 预加载 VAD 模型（为第一个连接做准备）
    logger.info("Preloading VAD model...")
    try:
        VADModel.load_model(
            device=config.DEVICE,
            max_end_silence_time=config.VAD_MAX_END_SILENCE_TIME,
            speech_to_sil_time_thres=config.VAD_SPEECH_TO_SIL_TIME_THRES,
            max_single_segment_time=config.VAD_MAX_SINGLE_SEGMENT_TIME,
        )
        logger.info("VAD model preloaded successfully")
    except Exception as e:
        logger.warning(f"VAD model preload failed (will load on first connection): {e}")
        raise e

    @app.get("/")
    async def root():
        """根路径，返回服务信息"""
        return PlainTextResponse(
            "FunASR WebSocket Server is running.\n"
            f"Connect to ws://<host>:{config.PORT}/ws\n"
            f"Model: {config.MODEL_DIR}\n"
            f"Device: {config.DEVICE}"
        )

    @app.get("/health")
    async def health():
        """健康检查"""
        return {"status": "ok", "model": config.MODEL_DIR, "device": config.DEVICE}

    @app.websocket("/ws")
    @app.websocket("/")  # 支持根路径，兼容客户端连接到 ws://host:port
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket 端点"""
        await server.handle_client(websocket)

    return app


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="FunASR WebSocket Server")
    parser.add_argument("--host", type=str, default=ServerConfig.HOST,
                        help=f"Host to bind to (default: {ServerConfig.HOST})")
    parser.add_argument("--port", type=int, default=ServerConfig.PORT,
                        help=f"Port to bind to (default: {ServerConfig.PORT})")
    parser.add_argument("--model-dir", type=str, default=ServerConfig.MODEL_DIR,
                        help=f"Model directory (default: {ServerConfig.MODEL_DIR})")
    parser.add_argument("--device", type=str, default=None,
                        help=f"Device to use (default: auto-detect)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of worker processes (default: 1)")
    parser.add_argument("--log-level", type=str, default=ServerConfig.LOG_LEVEL,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Log level (default: INFO)")

    args = parser.parse_args()

    # 更新配置
    if args.device:
        ServerConfig.DEVICE = args.device
    ServerConfig.MODEL_DIR = args.model_dir
    ServerConfig.HOST = args.host
    ServerConfig.PORT = args.port
    ServerConfig.LOG_LEVEL = args.log_level

    # 更新日志级别
    logging.getLogger().setLevel(args.log_level)

    logger.info("=" * 60)
    logger.info("FunASR WebSocket Server")
    logger.info("=" * 60)
    logger.info(f"Host: {args.host}")
    logger.info(f"Port: {args.port}")
    logger.info(f"Model: {args.model_dir}")
    logger.info(f"Device: {ServerConfig.DEVICE}")
    logger.info(f"Workers: {args.workers}")
    logger.info("=" * 60)

    # 创建应用
    app = create_app(ServerConfig)

    # 启动服务
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level=args.log_level.lower(),
        log_config=UVICORN_LOG_CONFIG
    )


if __name__ == "__main__":
    main()
