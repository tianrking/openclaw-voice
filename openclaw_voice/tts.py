"""
TTS (语音合成) 接口 —— 可插拔 Provider 设计

标准接口: OpenAI TTS 兼容 API
  POST {api_base}/v1/audio/speech
  请求: {"model": "...", "input": "文本", "voice": "alloy"}
  响应: 音频 bytes (wav/mp3/pcm)

兼容的 TTS 服务 (可部署在 Jetson Thor 上):
  - OpenAI TTS API
  - CosyVoice HTTP server    (推荐中文, 阿里开源)
  - GPT-SoVITS API server
  - Piper TTS HTTP server    (轻量, 适合边缘设备)
  - ChatTTS server
  - 任何实现上述 API 的服务
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from .config import TTSConfig


class TTSProvider(ABC):
    """TTS 抽象基类 —— 所有 TTS 实现必须继承此类"""

    @abstractmethod
    async def synthesize(self, text: str) -> bytes:
        """
        将文本合成为音频。

        Args:
            text: 待合成的文本

        Returns:
            音频 bytes（格式取决于配置，默认 WAV）
        """


class OpenAICompatibleTTS(TTSProvider):
    """
    OpenAI TTS 兼容 API 实现。

    配置示例 (config.yaml):
        tts:
          provider: openai-api
          api_base: "http://192.168.1.100:8001"   # Jetson Thor
          model: "tts-1"
          voice: "alloy"
          response_format: "wav"
    """

    def __init__(self, config: TTSConfig):
        self.url = f"{config.api_base.rstrip('/')}/v1/audio/speech"
        self.api_key = config.api_key
        self.model = config.model
        self.voice = config.voice
        self.speed = config.speed
        self.response_format = config.response_format

    async def synthesize(self, text: str) -> bytes:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "speed": self.speed,
            "response_format": self.response_format,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.content


class LocalCommandTTS(TTSProvider):
    """
    本地命令行 TTS —— 调用已安装的二进制程序。

    配置示例 (config.yaml):
        tts:
          provider: local-command
          command: "piper --model zh_CN-huayan-medium --output_file {output}"

    从 stdin 读取文本，{output} 被替换为临时 WAV 文件路径。
    """

    def __init__(self, config: TTSConfig):
        if not config.command:
            raise ValueError("local-command TTS 需要配置 command 字段")
        self.command_template = config.command

    async def synthesize(self, text: str) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cmd = self.command_template.replace("{output}", tmp_path)
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(
                proc.communicate(input=text.encode("utf-8")), timeout=60
            )
            if proc.returncode != 0:
                err = stderr.decode().strip() if stderr else "未知错误"
                raise RuntimeError(f"TTS 命令失败: {err}")
            return Path(tmp_path).read_bytes()
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class VoiceAPITTS(TTSProvider):
    """
    ruzhila/voiceapi 兼容 TTS (sherpa-onnx 后端)。

    接口: POST /tts → binary WAV (16-bit PCM)
    请求: {"text": "...", "sid": 0, "samplerate": 16000, "speed": 1.0}

    配置示例 (config.yaml):
        tts:
          provider: voiceapi
          api_base: "http://localhost:8000"
          voice: "0"      # Speaker ID (可选，默认 0)
          speed: 1.0
    """

    def __init__(self, config: TTSConfig):
        self.url = f"{config.api_base.rstrip('/')}/tts"
        self.sid = int(config.voice) if config.voice.isdigit() else 0
        self.speed = config.speed

    async def synthesize(self, text: str) -> bytes:
        payload = {
            "text": text,
            "sid": self.sid,
            "samplerate": 16000,
            "speed": self.speed,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(self.url, json=payload)
            resp.raise_for_status()
            return resp.content


# ── 工厂函数 ────────────────────────────────────────────────


def create_tts(config: TTSConfig) -> TTSProvider:
    """根据配置创建 TTS Provider 实例"""
    providers = {
        "openai-api": OpenAICompatibleTTS,
        "local-command": LocalCommandTTS,
        "voiceapi": VoiceAPITTS,
    }
    cls = providers.get(config.provider)
    if cls is None:
        raise ValueError(
            f"未知 TTS provider: {config.provider!r}，"
            f"可选: {', '.join(providers)}"
        )
    return cls(config)
