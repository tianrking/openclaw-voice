#!/usr/bin/env python3
"""
sherpa-onnx ASR 包装脚本 —— 供 local-command 模式调用。

用法: python asr_sherpa.py <wav_file>
输出: 识别文本 (stdout)

配置示例 (config.yaml):
    asr:
      provider: local-command
      command: "python /path/to/scripts/asr_sherpa.py {input}"
"""

import sys
from pathlib import Path
import wave
import numpy as np
import sherpa_onnx

MODELS_DIR = Path(__file__).parent.parent / "models" / "sherpa"

# SenseVoice (中英文，推荐)
SENSE_VOICE_DIR = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"

def load_recognizer():
    model_file = SENSE_VOICE_DIR / "model.int8.onnx"
    tokens_file = SENSE_VOICE_DIR / "tokens.txt"
    if not model_file.exists():
        raise FileNotFoundError(
            f"模型文件不存在: {model_file}\n"
            "请先下载: bash scripts/download_models.sh"
        )
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_file),
        tokens=str(tokens_file),
        use_itn=True,
        debug=False,
        num_threads=2,
    )

def transcribe(wav_path: str) -> str:
    recognizer = load_recognizer()
    with wave.open(wav_path) as wf:
        sr = wf.getframerate()
        data = wf.readframes(wf.getnframes())
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: asr_sherpa.py <wav_file>", file=sys.stderr)
        sys.exit(1)
    print(transcribe(sys.argv[1]))
