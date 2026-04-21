# -*- encoding: utf-8 -*-
import os
import time
import websockets, ssl
import asyncio

# import threading
import argparse
import json
import traceback
from multiprocessing import Process
from queue import Queue
import wave
# from funasr.fileio.datadir_writer import DatadirWriter

import logging

logging.basicConfig(level=logging.ERROR)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--host",
    type=str,
    default="192.168.8.233",
    required=False,
    help="host ip, localhost, 0.0.0.0",
)
parser.add_argument(
    "--port", type=int, default=10095, required=False, help="grpc server port"
)
parser.add_argument("--chunk_size", type=str, default="5, 10, 5", help="chunk")
parser.add_argument("--encoder_chunk_look_back", type=int, default=4, help="chunk")
parser.add_argument("--decoder_chunk_look_back", type=int, default=0, help="chunk")
parser.add_argument("--chunk_interval", type=int, default=10, help="chunk")
parser.add_argument(
    "--hotword",
    type=str,
    default="",
    help="hotword file path, one hotword perline (e.g.:阿里巴巴 20)",
)
parser.add_argument("--audio_in", type=str, default=None, help="audio_in")
parser.add_argument("--audio_fs", type=int, default=16000, help="audio_fs")
parser.add_argument(
    "--send_without_sleep",
    action="store_true",
    default=True,
    help="if audio_in is set, send_without_sleep",
)
parser.add_argument("--thread_num", type=int, default=1, help="thread_num")
parser.add_argument("--words_max_print", type=int, default=10000, help="chunk")
parser.add_argument("--output_dir", type=str, default=None, help="output_dir")
parser.add_argument(
    "--ssl", type=int, default=0, help="1 for ssl connect, 0 for no ssl"
)
parser.add_argument(
    "--use_itn", type=int, default=1, help="1 for using itn, 0 for not itn"
)
parser.add_argument("--mode", type=str, default="2pass", help="offline, online, 2pass")

args = parser.parse_args()
args.chunk_size = [int(x) for x in args.chunk_size.split(",")]
print(args)

offline_msg_done = False

if args.output_dir is not None:
    # if os.path.exists(args.output_dir):
    #     os.remove(args.output_dir)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)


async def record_from_scp():

    wavs = [args.audio_in]
    print("wavs is ", wavs)

    wav_splits = wav.strip().split()

    wav_name = wav_splits[0] if len(wav_splits) > 1 else "demo"
    wav_path = wav_splits[1] if len(wav_splits) > 1 else wav_splits[0]

    with wave.open(wav_path, "rb") as wav_file:
        params = wav_file.getparams()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
        audio_bytes = bytes(frames)

    stride = (
        int(60 * args.chunk_size[1] / args.chunk_interval / 1000 * sample_rate * 2) * 20
    )
    chunk_num = (len(audio_bytes) - 1) // stride + 1
    print(f"stride: {stride}, chunk_num: {chunk_num}")

    # send first time
    message = json.dumps(
        {
            "mode": args.mode,
            "chunk_size": args.chunk_size,
            "chunk_interval": args.chunk_interval,
            "encoder_chunk_look_back": args.encoder_chunk_look_back,
            "decoder_chunk_look_back": args.decoder_chunk_look_back,
            "audio_fs": sample_rate,
            "wav_name": wav_name,
            "wav_format": "wav",
            "is_speaking": True,
        }
    )

    await websocket.send(message)
    is_speaking = True
    for i in range(chunk_num):
        beg = i * stride
        data = audio_bytes[beg : beg + stride]
        message = data
        await websocket.send(message)
        if i == chunk_num - 1:
            is_speaking = False
            message = json.dumps({"is_speaking": is_speaking})
            await websocket.send(message)

    global offline_msg_done
    while not offline_msg_done:
        await asyncio.sleep(1)

    await websocket.close()


async def message(msg_id="##"):
    global websocket, offline_msg_done
    text_print_final = ""  # 最终确定的文本（2pass-offline 或 offline）
    if args.output_dir is not None:
        ibest_writer = open(
            os.path.join(args.output_dir, "text.{}".format(msg_id)),
            "a",
            encoding="utf-8",
        )
    else:
        ibest_writer = None
    try:
        while True:
            meg = await websocket.recv()
            meg = json.loads(meg)
            print("message is ", meg)
            wav_name = meg.get("wav_name", "demo")
            text = meg["text"]
            timestamp = ""
            is_final = meg.get("is_final", False)
            offline_msg_done = is_final
            if "timestamp" in meg:
                timestamp = meg["timestamp"]

            if ibest_writer is not None:
                if timestamp != "":
                    text_write_line = "{}\t{}\t{}\n".format(wav_name, text, timestamp)
                else:
                    text_write_line = "{}\t{}\n".format(wav_name, text)
                ibest_writer.write(text_write_line)

            if "mode" not in meg:
                continue

            mode = meg["mode"]

            # 服务端返回的是全量累积文本，直接使用（不再累加）
            if mode == "2pass-online":
                # 流式中间结果，清屏打印
                # os.system("clear")
                print(f"\r{msg_id}: [流式] {text}")
            elif mode == "2pass-offline":
                # 最终结果，更新并打印
                # os.system("clear")
                print(f"\r{msg_id}: [最终] {text}")
            elif mode == "online":
                # os.system("clear")
                print(f"\r{msg_id}: [online] {text}")
            elif mode == "offline":
                text_print_final = text
                print(f"\r{msg_id}: [offline] {wav_name}: {text_print_final}")

    except Exception as e:
        print("Exception:", e)
        # traceback.print_exc()
        # await websocket.close()


async def ws_client():
    global websocket, offline_msg_done
    offline_msg_done = False
    if args.ssl == 1:
        ssl_context = ssl.SSLContext()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        uri = "wss://{}:{}".format(args.host, args.port)
    else:
        uri = "ws://{}:{}".format(args.host, args.port)
        ssl_context = None
    print("connect to", uri)
    async with websockets.connect(
        uri, subprotocols=["binary"], ping_interval=None, ssl=ssl_context
    ) as websocket:
        task = asyncio.create_task(record_from_scp())

        task3 = asyncio.create_task(message())  # processid+fileid
        await asyncio.gather(task, task3)
    exit(0)


def one_thread():
    asyncio.get_event_loop().run_until_complete(ws_client())
    asyncio.get_event_loop().run_forever()


if __name__ == "__main__":
    wav = args.audio_in
    wav_splits = wav.strip().split()
    wav_name = wav_splits[0] if len(wav_splits) > 1 else "demo"
    wav_path = wav_splits[1] if len(wav_splits) > 1 else wav_splits[0]
    audio_type = os.path.splitext(wav_path)[-1].lower()

    # process i handle wavs at chunk_begin and size of now_chunk_size
    p = Process(target=one_thread)
    p.start()
    p.join()

    print("end")
