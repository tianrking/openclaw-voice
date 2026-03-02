#!/usr/bin/env python3
"""
sherpa-onnx TTS 包装脚本 —— 供 local-command 模式调用。

用法: echo "文本" | python tts_sherpa.py <output_wav>
输出: WAV 文件写入 output_wav

配置示例 (config.yaml):
    tts:
      provider: local-command
      command: "python /path/to/scripts/tts_sherpa.py {output}"
"""

import sys
import wave
import numpy as np
import sherpa_onnx
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models" / "sherpa"

# VITS theresa (中文，804 音色)
VITS_DIR = MODELS_DIR / "vits-zh-hf-theresa"

def load_tts():
    model_file = VITS_DIR / "theresa.onnx"
    if not model_file.exists():
        raise FileNotFoundError(
            f"TTS 模型文件不存在: {model_file}\n"
            "请先下载: bash scripts/download_models.sh"
        )
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(VITS_DIR / "theresa.onnx"),
                lexicon=str(VITS_DIR / "lexicon.txt"),
                tokens=str(VITS_DIR / "tokens.txt"),
            )
        ),
        rule_fsts=str(VITS_DIR / "phone.fst") if (VITS_DIR / "phone.fst").exists() else "",
    )
    return sherpa_onnx.OfflineTts(config)

def synthesize(text: str, output_path: str, sid: int = 0, speed: float = 1.0):
    tts = load_tts()
    audio = tts.generate(text, sid=sid, speed=speed)
    samples = (np.array(audio.samples) * 32768).astype(np.int16)
    with wave.open(output_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(audio.sample_rate)
        wf.writeframes(samples.tobytes())

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: echo '文本' | tts_sherpa.py <output.wav>", file=sys.stderr)
        sys.exit(1)
    text = sys.stdin.read().strip()
    if not text:
        sys.exit(0)
    synthesize(text, sys.argv[1])
