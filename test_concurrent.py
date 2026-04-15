#!/usr/bin/env python3
"""
FunASR WebSocket 并发测试脚本

测试目标：
1. 验证多连接并发处理能力
2. 检测资源竞争和死锁
3. 验证识别结果正确性
4. 测试不同并发级别性能

使用示例:
    # 使用 2 个并发连接测试
    python test_concurrent.py --host localhost --port 10095 --concurrent 2

    # 使用 4 个并发连接，指定音频文件
    python test_concurrent.py --concurrent 4 --audio-files math_example.wav segment_1753_20260414_163839.wav

    # 测试不同并发级别并保存结果
    python test_concurrent.py --concurrent 8 --output results_8concurrent.json
"""
import asyncio
import websockets
import argparse
import json
import time
import wave
import logging
import traceback
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TestResult:
    """单个连接的测试结果"""
    client_id: str
    audio_file: str
    success: bool
    online_results: List[str]
    final_result: str
    duration: float
    error_message: Optional[str] = None
    connection_time: float = 0.0
    first_result_time: float = 0.0


class ConcurrentTester:
    """
    并发测试器

    基于 asyncio 和 websockets 的并发测试实现
    """

    def __init__(
        self,
        host: str,
        port: int,
        audio_dir: str,
        mode: str = "2pass",
        use_ssl: bool = False
    ):
        """
        初始化并发测试器

        Args:
            host: WebSocket 服务主机地址
            port: WebSocket 服务端口
            audio_dir: 测试音频文件目录
            mode: 识别模式 (2pass, online, offline)
            use_ssl: 是否使用 SSL/TLS
        """
        self.host = host
        self.port = port
        self.audio_dir = Path(audio_dir)
        self.mode = mode
        self.use_ssl = use_ssl
        self.results: List[TestResult] = []

    def get_audio_files(self) -> List[Path]:
        """
        获取测试音频文件列表

        Returns:
            音频文件路径列表
        """
        audio_files = []
        for pattern in ["*.wav", "*.pcm"]:
            audio_files.extend(self.audio_dir.glob(pattern))
        return sorted(audio_files)

    def read_wav_file(self, wav_path: Path) -> tuple[bytes, int]:
        """
        读取 WAV 文件，返回音频数据和采样率

        Args:
            wav_path: WAV 文件路径

        Returns:
            (音频数据, 采样率)
        """
        with wave.open(str(wav_path), 'rb') as wf:
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            return bytes(frames), sample_rate

    async def test_single_connection(
        self,
        client_id: str,
        audio_file: Path,
        chunk_interval: float = 0.2
    ) -> TestResult:
        """
        测试单个 WebSocket 连接

        Args:
            client_id: 客户端标识
            audio_file: 音频文件路径
            chunk_interval: 发送音频块的时间间隔（秒）

        Returns:
            TestResult: 测试结果
        """
        start_time = time.time()
        online_results = []
        final_result = ""
        error_message = None
        success = False
        connection_time = 0.0
        first_result_time = 0.0

        # 构建 WebSocket URI
        protocol = "wss" if self.use_ssl else "ws"
        uri = f"{protocol}://{self.host}:{self.port}"

        try:
            # 读取音频文件
            logger.info(f"[{client_id}] Loading audio: {audio_file.name}")
            audio_data, sample_rate = self.read_wav_file(audio_file)
            audio_duration = len(audio_data) / 2 / sample_rate  # 16-bit PCM

            # 计算分块大小（模拟实时流式发送）
            chunk_size = int(sample_rate * chunk_interval * 2)  # 2 bytes per sample
            total_chunks = (len(audio_data) - 1) // chunk_size + 1

            logger.debug(f"[{client_id}] Audio duration: {audio_duration:.2f}s, "
                        f"chunks: {total_chunks}, chunk_size: {chunk_size} bytes")

            connection_start = time.time()

            # 建立 WebSocket 连接
            logger.info(f"[{client_id}] Connecting to {uri}")
            async with websockets.connect(
                uri,
                subprotocols=["binary"],
                ping_interval=None,
                close_timeout=10
            ) as websocket:
                connection_time = time.time() - connection_start
                logger.info(f"[{client_id}] Connected in {connection_time:.3f}s")

                # 发送配置消息
                config_msg = json.dumps({
                    "mode": self.mode,
                    "chunk_size": [5, 10, 5],
                    "chunk_interval": 10,
                    "encoder_chunk_look_back": 4,
                    "decoder_chunk_look_back": 0,
                    "wav_name": audio_file.stem,
                    "is_speaking": True,
                    "hotwords": "",
                    "itn": True,
                })
                await websocket.send(config_msg)
                logger.debug(f"[{client_id}] Sent config message")

                # 启动消息接收任务
                receive_task = asyncio.create_task(
                    self.receive_messages(websocket, client_id, online_results)
                )

                # 流式发送音频数据
                for i in range(total_chunks):
                    start = i * chunk_size
                    end = min(start + chunk_size, len(audio_data))
                    chunk = audio_data[start:end]

                    await websocket.send(chunk)

                    # 检查是否收到第一个结果
                    if first_result_time == 0 and len(online_results) > 0:
                        first_result_time = time.time() - start_time
                        logger.debug(f"[{client_id}] First result at {first_result_time:.3f}s")

                    # 模拟实时发送（除了最后一个块）
                    if i < total_chunks - 1:
                        await asyncio.sleep(chunk_interval)

                # 发送结束信号
                end_msg = json.dumps({"is_speaking": False})
                await websocket.send(end_msg)
                logger.info(f"[{client_id}] Sent end signal, waiting for final result...")

                # 等待最终结果
                await receive_task

                # 提取最终结果（最后一个 offline 结果）
                if online_results:
                    final_result = online_results[-1]

                success = True
                duration = time.time() - start_time

                logger.info(f"[{client_id}] ✓ Test completed in {duration:.2f}s, "
                           f"result: {final_result[:30]}...")

        except Exception as e:
            error_message = str(e)
            duration = time.time() - start_time
            logger.error(f"[{client_id}] ✗ Test failed: {error_message}")
            logger.debug(f"[{client_id}] Traceback:\n{traceback.format_exc()}")

        return TestResult(
            client_id=client_id,
            audio_file=str(audio_file),
            success=success,
            online_results=online_results,
            final_result=final_result,
            duration=duration,
            error_message=error_message,
            connection_time=connection_time,
            first_result_time=first_result_time
        )

    async def receive_messages(
        self,
        websocket,
        client_id: str,
        results_list: List[str]
    ) -> None:
        """
        接收 WebSocket 消息

        Args:
            websocket: WebSocket 连接
            client_id: 客户端标识
            results_list: 存储接收到的结果列表
        """
        try:
            while True:
                message = await websocket.recv()
                data = json.loads(message)

                mode = data.get("mode", "")
                text = data.get("text", "")
                is_final = data.get("is_final", False)

                if mode == "2pass-online":
                    logger.debug(f"[{client_id}] [流式] {text}")
                    results_list.append(text)
                elif mode == "2pass-offline":
                    logger.info(f"[{client_id}] [最终] {text}")
                    results_list.append(text)

                    # 收到最终结果后退出
                    if is_final:
                        break
                elif mode == "online":
                    logger.debug(f"[{client_id}] [online] {text}")
                    results_list.append(text)
                elif mode == "offline":
                    logger.info(f"[{client_id}] [offline] {text}")
                    results_list.append(text)
                    break  # offline 模式直接退出

        except websockets.exceptions.ConnectionClosed:
            logger.warning(f"[{client_id}] Connection closed by server")
        except Exception as e:
            logger.error(f"[{client_id}] Error receiving messages: {e}")

    async def run_concurrent_test(
        self,
        num_connections: int,
        audio_files: Optional[List[Path]] = None,
        stagger_start: bool = True,
        stagger_delay: float = 0.5
    ) -> List[TestResult]:
        """
        运行并发测试

        Args:
            num_connections: 并发连接数
            audio_files: 测试音频文件列表（None 则使用所有文件）
            stagger_start: 是否错开连接时间（避免同时连接）
            stagger_delay: 错开连接的时间间隔（秒）

        Returns:
            List[TestResult]: 所有连接的测试结果
        """
        # 准备音频文件
        if audio_files is None:
            audio_files = self.get_audio_files()

        # 循环使用音频文件（如果连接数多于文件数）
        selected_files = []
        for i in range(num_connections):
            selected_files.append(audio_files[i % len(audio_files)])

        logger.info(f"Starting concurrent test with {num_connections} connections")
        logger.info(f"Audio files: {[f.name for f in selected_files]}")
        logger.info(f"Mode: {self.mode}, Stagger start: {stagger_start}")

        # 创建并发任务
        tasks = []
        for i, audio_file in enumerate(selected_files):
            client_id = f"client_{i:02d}"
            task = self.test_single_connection(client_id, audio_file)
            tasks.append(task)

        # 错开启动时间（避免同时连接造成资源竞争）
        if stagger_start:
            logger.info(f"Staggering connections with {stagger_delay}s delay")
            for i, task in enumerate(tasks):
                if i > 0:
                    await asyncio.sleep(stagger_delay)

        # 并发执行所有任务
        start_time = time.time()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        total_time = time.time() - start_time

        # 处理结果
        self.results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Task {i} raised exception: {result}")
                logger.debug(f"Exception details:\n{traceback.format_exc()}")
                self.results.append(TestResult(
                    client_id=f"client_{i:02d}",
                    audio_file=str(selected_files[i]),
                    success=False,
                    online_results=[],
                    final_result="",
                    duration=0,
                    error_message=str(result)
                ))
            else:
                self.results.append(result)

        logger.info(f"All connections completed in {total_time:.2f}s")

        return self.results

    def generate_report(self) -> str:
        """
        生成测试报告

        Returns:
            格式化的测试报告字符串
        """
        if not self.results:
            return "No test results available"

        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("FunASR WebSocket 并发测试报告")
        report_lines.append("=" * 80)
        report_lines.append(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"服务地址: {self.host}:{self.port}")
        report_lines.append(f"测试模式: {self.mode}")
        report_lines.append("")

        # 统计信息
        total_connections = len(self.results)
        successful_connections = sum(1 for r in self.results if r.success)
        failed_connections = total_connections - successful_connections

        report_lines.append("## 总体统计")
        report_lines.append(f"- 总连接数: {total_connections}")
        report_lines.append(f"- 成功: {successful_connections}")
        report_lines.append(f"- 失败: {failed_connections}")
        if total_connections > 0:
            report_lines.append(f"- 成功率: {successful_connections/total_connections*100:.1f}%")

        if successful_connections > 0:
            avg_duration = sum(r.duration for r in self.results if r.success) / successful_connections
            avg_connection_time = sum(r.connection_time for r in self.results if r.success) / successful_connections
            first_results = [r.first_result_time for r in self.results if r.success and r.first_result_time > 0]
            if first_results:
                avg_first_result_time = sum(first_results) / len(first_results)

            report_lines.append(f"\n## 性能指标")
            report_lines.append(f"- 平均处理时间: {avg_duration:.2f}s")
            report_lines.append(f"- 平均连接时间: {avg_connection_time:.3f}s")
            if first_results:
                report_lines.append(f"- 平均首字延迟: {avg_first_result_time:.3f}s")

        report_lines.append("")

        # 详细结果
        report_lines.append("## 详细结果")
        report_lines.append("-" * 80)

        for result in self.results:
            status = "✓ SUCCESS" if result.success else "✗ FAILED"
            report_lines.append(f"\n[{result.client_id}] {status}")
            report_lines.append(f"  音频文件: {Path(result.audio_file).name}")
            report_lines.append(f"  处理时间: {result.duration:.2f}s")
            report_lines.append(f"  连接时间: {result.connection_time:.3f}s")

            if result.success:
                if result.first_result_time > 0:
                    report_lines.append(f"  首字延迟: {result.first_result_time:.3f}s")
                report_lines.append(f"  识别结果: {result.final_result}")

                # 显示流式结果数量
                if len(result.online_results) > 1:
                    report_lines.append(f"  流式更新: {len(result.online_results)} 次")
            else:
                report_lines.append(f"  错误信息: {result.error_message}")

        report_lines.append("")
        report_lines.append("=" * 80)

        return "\n".join(report_lines)

    def save_detailed_results(self, output_file: str) -> None:
        """
        保存详细结果到 JSON 文件

        Args:
            output_file: 输出文件路径
        """
        results_data = []
        for r in self.results:
            results_data.append({
                "client_id": r.client_id,
                "audio_file": r.audio_file,
                "success": r.success,
                "final_result": r.final_result,
                "duration": r.duration,
                "connection_time": r.connection_time,
                "first_result_time": r.first_result_time,
                "error_message": r.error_message,
                "online_results_count": len(r.online_results),
            })

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "host": f"{self.host}:{self.port}",
                "mode": self.mode,
                "total_connections": len(self.results),
                "successful_connections": sum(1 for r in self.results if r.success),
                "results": results_data
            }, f, ensure_ascii=False, indent=2)

        logger.info(f"Detailed results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="FunASR WebSocket 并发测试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用 2 个并发连接测试
  python test_concurrent.py --host localhost --port 10095 --concurrent 2

  # 使用 4 个并发连接，指定音频文件
  python test_concurrent.py --host localhost --port 10095 --concurrent 4 \\
      --audio-files math_example.wav segment_1753_20260414_163839.wav

  # 测试不同并发级别
  python test_concurrent.py --concurrent 8 --stagger-delay 0.2

  # 保存详细结果
  python test_concurrent.py --concurrent 4 --output results.json
        """
    )

    # 服务配置
    parser.add_argument("--host", type=str, default="localhost",
                       help="WebSocket 服务主机地址")
    parser.add_argument("--port", type=int, default=10095,
                       help="WebSocket 服务端口")
    parser.add_argument("--ssl", action="store_true",
                       help="使用 WSS 连接")

    # 测试配置
    parser.add_argument("--concurrent", "-c", type=int, default=2,
                       help="并发连接数")
    parser.add_argument("--audio-dir", type=str, default="./audio_data_for_test",
                       help="测试音频文件目录")
    parser.add_argument("--audio-files", type=str, nargs="+",
                       help="指定测试音频文件（相对路径）")
    parser.add_argument("--mode", type=str, default="2pass",
                       choices=["2pass", "online", "offline"],
                       help="识别模式")

    # 测试策略
    parser.add_argument("--no-stagger", action="store_true",
                       help="不错开连接时间（所有连接同时启动）")
    parser.add_argument("--stagger-delay", type=float, default=0.5,
                       help="错开连接的时间间隔（秒）")
    parser.add_argument("--chunk-interval", type=float, default=0.2,
                       help="发送音频块的时间间隔（秒）")

    # 输出配置
    parser.add_argument("--output", "-o", type=str,
                       help="保存详细结果的 JSON 文件路径")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="显示详细日志")

    args = parser.parse_args()

    # 设置日志级别
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 创建测试器
    tester = ConcurrentTester(
        host=args.host,
        port=args.port,
        audio_dir=args.audio_dir,
        mode=args.mode,
        use_ssl=args.ssl
    )

    # 准备音频文件
    audio_files = None
    if args.audio_files:
        audio_files = [Path(args.audio_dir) / f for f in args.audio_files]
        for f in audio_files:
            if not f.exists():
                logger.error(f"Audio file not found: {f}")
                return

    # 运行测试
    logger.info(f"Starting concurrent test with {args.concurrent} connections")
    logger.info(f"Target: {args.host}:{args.port}")
    logger.info("")

    asyncio.run(tester.run_concurrent_test(
        num_connections=args.concurrent,
        audio_files=audio_files,
        stagger_start=not args.no_stagger,
        stagger_delay=args.stagger_delay
    ))

    # 生成报告
    report = tester.generate_report()
    print("\n" + report)

    # 保存详细结果
    if args.output:
        tester.save_detailed_results(args.output)


if __name__ == "__main__":
    main()
