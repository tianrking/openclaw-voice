#!/bin/bash
# 下载 sherpa-onnx ASR + TTS 模型 (从 GitHub Releases)
set -e

MODELS_DIR="$(dirname "$0")/../models/sherpa"
mkdir -p "$MODELS_DIR"
cd "$MODELS_DIR"

echo "=== 下载 SenseVoice ASR 模型 (中英文) ==="
if [ ! -d "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17" ]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
    tar xf sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
    rm sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2
    echo "ASR 模型下载完成"
else
    echo "ASR 模型已存在，跳过"
fi

echo ""
echo "=== 下载 VITS-theresa TTS 模型 (中文) ==="
if [ ! -d "vits-zh-hf-theresa" ]; then
    curl -SL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-zh-hf-theresa.tar.bz2
    tar xf vits-zh-hf-theresa.tar.bz2
    rm vits-zh-hf-theresa.tar.bz2
    echo "TTS 模型下载完成"
else
    echo "TTS 模型已存在，跳过"
fi

echo ""
echo "=== 全部完成 ==="
echo "ASR: $MODELS_DIR/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
echo "TTS: $MODELS_DIR/vits-zh-hf-theresa"
