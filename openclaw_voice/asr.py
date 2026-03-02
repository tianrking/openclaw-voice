"""
ASR (语音识别) 接口 —— 可插拔 Provider 设计

标准接口: OpenAI Whisper 兼容 API
  POST {api_base}/v1/audio/transcriptions
  请求: multipart/form-data (file + model + language)
  响应: {"text": "识别结果"}

兼容的 ASR 服务 (可直接部署在 Jetson Thor 上):
  - OpenAI Whisper API
  - faster-whisper-server  (推荐, GPU 加速)
  - whisper.cpp server     (--server 模式)
  - FunASR server
  - Paraformer server
  - 任何实现上述 API 的服务
"""

from __future__ import annotations

import asyncio
import shlex
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from .config import ASRConfig


class ASRProvider(ABC):
    """ASR 抽象基类 —— 所有 ASR 实现必须继承此类"""

    @abstractmethod
    async def transcribe(self, audio_wav: bytes) -> str:
        """
        将 WAV 音频转为文本。

        Args:
            audio_wav: 16kHz 16-bit mono WAV 格式的 bytes

        Returns:
            识别出的文本字符串
        """


class OpenAICompatibleASR(ASRProvider):
    """
    OpenAI Whisper 兼容 API 实现。

    配置示例 (config.yaml):
        asr:
          provider: openai-api
          api_base: "http://192.168.1.100:8000"   # Jetson Thor
          model: "whisper-large-v3"
          language: "zh"
    """

    def __init__(self, config: ASRConfig):
        self.url = f"{config.api_base.rstrip('/')}/v1/audio/transcriptions"
        self.api_key = config.api_key
        self.model = config.model
        self.language = config.language

    async def transcribe(self, audio_wav: bytes) -> str:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        files = {"file": ("audio.wav", audio_wav, "audio/wav")}
        data: dict[str, str] = {"model": self.model}
        if self.language:
            data["language"] = self.language

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self.url, headers=headers, files=files, data=data
            )
            resp.raise_for_status()
            result = resp.json()
            return result.get("text", "").strip()


class LocalCommandASR(ASRProvider):
    """
    本地命令行 ASR —— 调用已安装的二进制程序。

    配置示例 (config.yaml):
        asr:
          provider: local-command
          command: "whisper-cpp -m /path/to/model.bin -f {input} -l zh --no-timestamps"

    {input} 会被替换为临时 WAV 文件路径。
    命令的 stdout 即为识别结果。
    """

    def __init__(self, config: ASRConfig):
        if not config.command:
            raise ValueError("local-command ASR 需要配置 command 字段")
        self.command_template = config.command

    async def transcribe(self, audio_wav: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_wav)
            tmp_path = tmp.name

        try:
            cmd = self.command_template.replace("{input}", tmp_path)
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            if proc.returncode != 0:
                err = stderr.decode().strip() if stderr else "未知错误"
                raise RuntimeError(f"ASR 命令失败: {err}")
            return stdout.decode().strip()
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class VoiceAPIASR(ASRProvider):
    """
    ruzhila/voiceapi 兼容 ASR (sherpa-onnx 后端)。

    接口: POST /asr_file
    响应: {"segments": [{"text": "...", "start": 0.0, "end": 1.0}]}

    配置示例 (config.yaml):
        asr:
          provider: voiceapi
          api_base: "http://localhost:8000"
    """

    def __init__(self, config: ASRConfig):
        self.url = f"{config.api_base.rstrip('/')}/asr_file"

    async def transcribe(self, audio_wav: bytes) -> str:
        files = {"file": ("audio.wav", audio_wav, "audio/wav")}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(self.url, files=files)
            resp.raise_for_status()
            result = resp.json()
        segments = result.get("segments", [])
        return "".join(s["text"] for s in segments if s.get("text")).strip()


# ── 工厂函数 ────────────────────────────────────────────────


def create_asr(config: ASRConfig) -> ASRProvider:
    """根据配置创建 ASR Provider 实例"""
    providers = {
        "openai-api": OpenAICompatibleASR,
        "local-command": LocalCommandASR,
        "voiceapi": VoiceAPIASR,
    }
    cls = providers.get(config.provider)
    if cls is None:
        raise ValueError(
            f"未知 ASR provider: {config.provider!r}，"
            f"可选: {', '.join(providers)}"
        )
    return cls(config)
