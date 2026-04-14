#!/usr/bin/env python3
"""
VAD 处理器独立测试脚本

用于测试 VADProcessor 的核心功能，无需启动 WebSocket 服务

使用示例:
    python tests/test_vad_processor.py \
        --audio audio_data_for_test/vad_speech_1_20260408_074440_600000ms.wav \
        --max-end-silence 2500
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import wave
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from server.vad_processor import VADProcessor
from server.config import ServerConfig


def load_wav_file(wav_path: str) -> torch.Tensor:
    """
    加载 WAV 文件为 torch.Tensor

    Args:
        wav_path: WAV 文件路径

    Returns:
        归一化的音频张量，范围 [-1.0, 1.0]
    """
    with wave.open(wav_path, 'rb') as wav_file:
        params = wav_file.getparams()
        frames = wav_file.readframes(params.nframes)
        audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.tensor(audio_np)


def simulate_streaming_processing(
    vad_processor: VADProcessor,
    audio_tensor: torch.Tensor,
    sample_rate: int = 16000,
    chunk_duration: float = 0.5,
) -> dict:
    """
    模拟流式处理音频

    Args:
        vad_processor: VAD 处理器
        audio_tensor: 完整音频张量
        sample_rate: 采样率
        chunk_duration: 每次处理的音频块时长（秒）

    Returns:
        处理结果字典
    """
    results = {
        "total_duration_ms": int(len(audio_tensor) / sample_rate * 1000),
        "chunk_duration_ms": int(chunk_duration * 1000),
        "speech_end_events": [],
        "all_segments": [],
        "processing_log": [],
    }

    chunk_samples = int(chunk_duration * sample_rate)
    total_samples = len(audio_tensor)
    audio_tensor_cpu = audio_tensor.cpu()

    print(f"\n{'='*60}")
    print(f"模拟流式处理")
    print(f"总时长: {results['total_duration_ms']}ms ({results['total_duration_ms']/1000:.2f}秒)")
    print(f"处理块大小: {results['chunk_duration_ms']}ms")
    print(f"{'='*60}\n")

    for start_idx in range(0, total_samples, chunk_samples):
        end_idx = min(start_idx + chunk_samples, total_samples)
        # 累积音频（从 0 到当前位置）
        cum_audio = audio_tensor_cpu[:end_idx]
        current_duration_ms = int(end_idx / sample_rate * 1000)

        # 调用 VAD 处理
        vad_result = vad_processor.process(cum_audio, sample_rate)

        # 记录结果
        log_entry = {
            "chunk_index": len(results["processing_log"]),
            "start_ms": int(start_idx / sample_rate * 1000),
            "current_duration_ms": current_duration_ms,
            "vad_result": vad_result,
            "segments": vad_processor.get_speech_segments().copy(),
        }
        results["processing_log"].append(log_entry)

        # 检测到 speech_end
        if vad_result == "speech_end":
            event = {
                "timestamp_ms": current_duration_ms,
                "segments": vad_processor.get_speech_segments().copy(),
            }
            results["speech_end_events"].append(event)
            print(f"⚡ [{current_duration_ms:5d}ms] 检测到语音结束 (分段数: {len(vad_processor.get_speech_segments())})")

        # 进度显示（每 10% 或最后一次）
        progress = end_idx / total_samples * 100
        if int(progress) % 10 == 0 or end_idx == total_samples:
            print(f"📊 进度: {progress:5.1f}% ({current_duration_ms}/{results['total_duration_ms']}ms)")

    # 保存最终的 VAD 分段
    results["all_segments"] = vad_processor.get_speech_segments().copy()

    return results


def print_summary(results: dict):
    """打印测试结果摘要"""
    print(f"\n{'='*60}")
    print(f"测试结果摘要")
    print(f"{'='*60}")

    print(f"\n📁 音频信息:")
    print(f"  总时长: {results['total_duration_ms']}ms ({results['total_duration_ms']/1000:.2f}秒)")

    print(f"\n🎯 VAD 检测结果:")
    segments = results["all_segments"]
    print(f"  检测到 {len(segments)} 个语音段:")

    if len(segments) == 0:
        print(f"    ⚠️  未检测到语音段")
    else:
        for i, seg in enumerate(segments, 1):
            if len(seg) >= 2:
                start_ms, end_ms = seg[0], seg[1]
                duration_ms = end_ms - start_ms
                print(f"    段 {i}: [{start_ms:5d}, {end_ms:5d}]ms  时长: {duration_ms}ms")

    print(f"\n⚡ Speech End 事件:")
    print(f"  触发次数: {len(results['speech_end_events'])}")
    for i, event in enumerate(results['speech_end_events'], 1):
        timestamp_ms = event["timestamp_ms"]
        print(f"    事件 {i}: {timestamp_ms}ms")

    print(f"\n📊 处理统计:")
    print(f"  处理块数: {len(results['processing_log'])}")
    print(f"  块大小: {results['chunk_duration_ms']}ms")


def save_results_to_file(results: dict, wav_path: str, output_dir: str = "test_outputs"):
    """保存测试结果到文件"""
    os.makedirs(output_dir, exist_ok=True)

    wav_name = Path(wav_path).stem
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # 1. 保存完整结果（JSON）
    result_file = os.path.join(output_dir, f"vad_test_{wav_name}_{timestamp}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n💾 完整结果已保存: {result_file}")

    # 2. 保存分段列表（简化版）
    segments_file = os.path.join(output_dir, f"vad_segments_{wav_name}_{timestamp}.txt")
    with open(segments_file, "w", encoding="utf-8") as f:
        f.write(f"# VAD 分段结果\n")
        f.write(f"# 音频: {wav_path}\n")
        f.write(f"# 总时长: {results['total_duration_ms']}ms ({results['total_duration_ms']/1000:.2f}秒)\n")
        f.write(f"# 分段数: {len(results['all_segments'])}\n\n")
        for i, seg in enumerate(results['all_segments'], 1):
            if len(seg) >= 2:
                start_ms, end_ms = seg[0], seg[1]
                duration_ms = end_ms - start_ms
                f.write(f"段{i}: [{start_ms}, {end_ms}]  时长:{duration_ms}ms\n")
    print(f"💾 分段列表已保存: {segments_file}")

    # 3. 保存可视化时间轴
    timeline_file = os.path.join(output_dir, f"vad_timeline_{wav_name}_{timestamp}.txt")
    with open(timeline_file, "w", encoding="utf-8") as f:
        f.write(f"VAD 时间轴可视化\n")
        f.write(f"{'='*60}\n")
        f.write(f"音频: {wav_path}\n")
        f.write(f"总时长: {results['total_duration_ms']/1000:.2f}秒\n")
        f.write(f"分段数: {len(results['all_segments'])}\n\n")

        # 绘制时间轴
        timeline_scale = 10  # 每秒的字符数
        total_chars = int(results['total_duration_ms'] / 1000 * timeline_scale)

        f.write(f"时间轴 (每 {1/timeline_scale:.1f}秒 = 1 字符):\n")
        f.write(f"{'0'+' '*9}{'5'+' '*9}{'1'+' '*9}{'1'+' '*9}{'2'+' '*9}{'2'+' '*9}{'3'+' '*9}{'3'+' '*9}秒\n")
        f.write(f"{'.'*total_chars}\n")

        for i, seg in enumerate(results['all_segments'], 1):
            if len(seg) >= 2:
                start_ms, end_ms = seg[0], seg[1]
                start_char = int(start_ms / 1000 * timeline_scale)
                end_char = int(end_ms / 1000 * timeline_scale)
                duration_ms = end_ms - start_ms

                f.write(f"段{i}: [{start_ms/1000:.1f}s, {end_ms/1000:.1f}s] ({duration_ms}ms)\n")
                f.write(f"     {' '*start_char}{'█'*(end_char-start_char)}\n\n")
    print(f"💾 时间轴已保存: {timeline_file}")

    # 4. 保存处理日志（详细）
    log_file = os.path.join(output_dir, f"vad_processing_log_{wav_name}_{timestamp}.jsonl")
    with open(log_file, "w", encoding="utf-8") as f:
        for log_entry in results["processing_log"]:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    print(f"💾 处理日志已保存: {log_file}")


def main():
    parser = argparse.ArgumentParser(
        description="VAD 处理器独立测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 使用默认参数测试
    python tests/test_vad_processor.py --audio audio_data_for_test/vad_speech_1_20260408_074440_600000ms.wav

    # 自定义参数测试
    python tests/test_vad_processor.py --audio test.wav --max-end-silence 2500 --speech-to-sil-thres 300
        """
    )
    parser.add_argument("--audio", type=str, required=True, help="测试音频文件路径 (WAV)")
    parser.add_argument("--max-end-silence", type=int, default=2500,
                       help="VAD max_end_silence_time (毫秒), 默认: 2500")
    parser.add_argument("--speech-to-sil-thres", type=int, default=300,
                       help="VAD speech_to_sil_time_thres (毫秒), 默认: 300")
    parser.add_argument("--max-segment-time", type=int, default=60000,
                       help="VAD max_single_segment_time (毫秒), 默认: 60000")
    parser.add_argument("--chunk-duration", type=float, default=0.5,
                       help="模拟流式处理的块大小（秒）, 默认: 0.5")
    parser.add_argument("--output-dir", type=str, default="test_outputs",
                       help="输出目录, 默认: test_outputs")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="运行设备, 默认: cuda:0")

    args = parser.parse_args()

    # 检查音频文件
    if not os.path.exists(args.audio):
        print(f"❌ 错误: 音频文件不存在: {args.audio}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"VAD 处理器独立测试")
    print(f"{'='*60}")
    print(f"📁 音频文件: {args.audio}")
    print(f"⚙️  VAD 参数:")
    print(f"    max_end_silence_time: {args.max_end_silence}ms")
    print(f"    speech_to_sil_time_thres: {args.speech_to_sil_thres}ms")
    print(f"    max_single_segment_time: {args.max_segment_time}ms")
    print(f"📊 处理参数:")
    print(f"    chunk_duration: {args.chunk_duration}s")
    print(f"    device: {args.device}")

    try:
        # 1. 加载音频
        print(f"\n🔄 正在加载音频...")
        audio_tensor = load_wav_file(args.audio)
        print(f"✅ 音频加载成功: {len(audio_tensor)} 采样点")

        # 2. 创建 VAD 处理器
        print(f"\n🔄 正在初始化 VAD 处理器...")
        vad_processor = VADProcessor(
            device=args.device,
            max_end_silence_time=args.max_end_silence,
            speech_to_sil_time_thres=args.speech_to_sil_thres,
            max_single_segment_time=args.max_segment_time,
        )
        vad_processor.load_model()
        print(f"✅ VAD 处理器初始化成功")

        # 3. 模拟流式处理
        print(f"\n🔄 正在进行 VAD 检测...")
        results = simulate_streaming_processing(
            vad_processor=vad_processor,
            audio_tensor=audio_tensor,
            chunk_duration=args.chunk_duration,
        )

        # 4. 打印结果摘要
        print_summary(results)

        # 5. 保存结果到文件
        save_results_to_file(results, args.audio, args.output_dir)

        print(f"\n{'='*60}")
        print(f"✅ 测试完成")
        print(f"{'='*60}\n")

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
