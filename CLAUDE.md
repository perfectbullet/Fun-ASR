# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Fun-ASR is an end-to-end speech recognition large model by Tongyi Lab supporting 31 languages including Chinese dialects, English, Japanese, Korean, Vietnamese, and more. The 800M parameter model is trained on tens of millions of hours of speech data.

## Environment Setup

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=2.9.0`, `transformers>=4.51.3`, `funasr>=1.3.0`

## Model Architecture

The model (`FunASRNano` in `model.py`) consists of three components:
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

See `demo1.py` and `demo2.py` for complete examples.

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
