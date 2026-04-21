# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Fun-ASR is an end-to-end speech recognition large model by Tongyi Lab supporting 31 languages including Chinese dialects, English, Japanese, Korean, Vietnamese, and more. The 800M parameter model is trained on tens of millions of hours of speech data.

This repository includes both the core model implementation and a production-ready WebSocket server for real-time streaming ASR.

## Environment Setup

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=2.9.0`, `transformers>=4.51.3`, `funasr>=1.3.0`, `fastapi`, `uvicorn`

## Model Architecture

The model (`FunASRNano` in [model.py](model.py)) consists of three components:
- **Audio Encoder**: FunASR encoder for audio feature extraction
- **Audio Adaptor**: Bridges audio encoder output to LLM dimension
- **LLM**: Qwen-based causal language model for text generation

The model uses FunASR's registration system (`@tables.register("model_classes", "FunASRNano")`).

## Inference

Two methods available:

### Using funasr AutoModel (recommended)
```python
from funasr import AutoModel
model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    trust_remote_code=True,
    remote_code="./model.py",
    device="cuda:0",
    hub="hf"  # or "ms" for ModelScope
)
res = model.generate(input=[wav_path], cache={}, batch_size=1, language="中文", itn=True)
```

### Direct inference
```python
from model import FunASRNano
m, kwargs = FunASRNano.from_pretrained(model=model_dir, device="cuda:0")
res = m.inference(data_in=[wav_path], **kwargs)
```

### Demo scripts

- **[demo_inference_funasrnano.py](demo_inference_funasrnano.py)**: Batch inference on audio files with hotwords
- `demo1.py`: Basic usage example
- `demo2.py`: Streaming recognition example

## Data Preparation

Training data uses ChatML format with messages. Convert from wav scp + text transcripts:

```bash
python tools/scp2jsonl.py \
  ++scp_file=data/train_wav.scp \
  ++transcript_file=data/train_text.txt \
  ++jsonl_file=data/train.jsonl
```

Each jsonl entry contains:
- `messages`: ChatML format with system/user/assistant roles
- `speech_length`: fbank frames (10ms per frame)
- `text_length`: tokens using Qwen/Qwen3-0.6B tokenizer

Audio path is wrapped in special tokens: `<|startofspeech|>!{wav_path}<|endofspeech|>`

## Training/Fine-tuning

```bash
bash finetune.sh
```

Configure which modules to train by setting `freeze=false` in `finetune.sh`:
- `audio_encoder_conf.freeze`: freeze/unfreeze audio encoder
- `audio_adaptor_conf.freeze`: freeze/unfreeze audio adaptor
- `llm_conf.freeze`: freeze/unfreeze LLM

**Training strategy by data size:**
- < 1000 hours: fine-tune audio_adaptor only
- < 5000 hours: fine-tune audio_encoder + audio_adaptor
- > 10000 hours: full-parameter fine-tuning

Training uses DeepSpeed with config in `deepspeed_conf/ds_stage1.json`.

## Evaluation

Decode validation set:
```bash
python decode.py \
  ++model_dir=/path/to/finetuned \
  ++scp_file=data/val_wav.scp \
  ++output_file=output.txt
```

Calculate WER (after text normalization):
```bash
python tools/whisper_mix_normalize.py data/val_text.txt data/val_norm.txt
python tools/whisper_mix_normalize.py output.txt output_norm.txt
compute-wer data/val_norm.txt output_norm.txt cer.txt
```

## Model Variants

- `Fun-ASR-Nano-2512`: Chinese, English, Japanese (800M params)
- `Fun-ASR-MLT-Nano-2512`: 31 languages including Korean, Vietnamese, Thai, etc. (800M params)

## WebSocket Server

The project includes a production-ready WebSocket server for real-time streaming ASR with 2-pass recognition:

### Architecture

The server ([server/](server/)) consists of:
- **[websocket_server.py](server/websocket_server.py)**: Main WebSocket handler implementing 2-pass mode
- **[asr_engine.py](server/asr_engine.py)**: ASR model wrapper with lazy loading
- **[vad_processor.py](server/vad_processor.py)**: Voice Activity Detection using fsmn-vad (singleton pattern)
- **[connection_manager.py](server/connection_manager.py)**: Per-connection state management
- **[audio_buffer.py](server/audio_buffer.py)**: Audio chunking and buffering (0.72s chunks)
- **[protocol.py](server/protocol.py)**: FunASR protocol encoding/decoding
- **[config.py](server/config.py)**: Server configuration

### 2-Pass Mode

- **Online Pass**: Streaming intermediate results every 0.72s
- **Offline Pass**: Final corrected result after speech ends (VAD or client signal)

### Running the Server

```bash
# Start server (background, with logs)
bash start_server.sh

# Stop server
bash stop_server.sh

# Restart server
bash restart_server.sh
```

Or directly:
```bash
python run_server.py --host 0.0.0.0 --port 10095 --device cuda:0
```

### Server Configuration

Edit [server/config.py](server/config.py):
- `PORT`: WebSocket server port (default: 10095)
- `MODEL_DIR`: Path to Fun-ASR-Nano-2512 model
- `DEVICE`: CUDA device
- `CHUNK_DURATION`: Streaming chunk size in seconds (default: 0.72)
- `VAD_MAX_END_SILENCE_TIME`: Silence duration to trigger speech end (ms)
- `MAX_CONCURRENT`: Maximum concurrent inference requests

### Hotwords

Hotwords are loaded from `math_keywords_weighted.txt` (one word per line). The ASR engine uses these for biasing recognition toward domain-specific terms.
