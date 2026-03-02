"""配置加载 —— 从 YAML 文件读取并映射到 dataclass"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


# ── ASR (语音识别) ──────────────────────────────────────────


@dataclass
class ASRConfig:
    provider: str = "openai-api"
    api_base: str = "http://localhost:8000"
    api_key: str = ""
    model: str = "whisper-large-v3"
    language: str = "zh"
    command: str = ""  # local-command 模式


# ── TTS (语音合成) ──────────────────────────────────────────


@dataclass
class TTSConfig:
    provider: str = "openai-api"
    api_base: str = "http://localhost:8001"
    api_key: str = ""
    model: str = "tts-1"
    voice: str = "alloy"
    speed: float = 1.0
    response_format: str = "wav"
    command: str = ""  # local-command 模式


# ── Bridge (LLM 桥接) ──────────────────────────────────────


@dataclass
class BridgeConfig:
    provider: str = "openclaw-cli"
    session_id: str = "voice-linux"
    # openclaw-cli
    openclaw_bin: str = "openclaw"
    thinking: str = "low"
    timeout: int = 120
    # openai-api (直连 LLM)
    api_base: str = "http://localhost:8002"
    api_key: str = ""
    model: str = ""
    system_prompt: str = "你是一个有用的语音助手，请简洁回答，保持口语化。"


# ── 音频 ────────────────────────────────────────────────────


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    input_device: int | str | None = None
    output_device: int | str | None = None


# ── VAD (语音活动检测) ──────────────────────────────────────


@dataclass
class VADConfig:
    engine: str = "auto"  # auto | silero | webrtcvad | adaptive-energy | energy
    energy_threshold: float = 0.015  # energy 下是 RMS 阈值; silero 下是概率阈值
    silence_duration: float = 1.5
    min_duration: float = 0.3
    max_duration: float = 30.0
    prefix_duration: float = 0.3


# ── 总配置 ──────────────────────────────────────────────────


@dataclass
class AppConfig:
    asr: ASRConfig = field(default_factory=ASRConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        """从 YAML 文件加载配置，缺失字段使用默认值"""
        p = Path(path)
        if not p.exists():
            print(f"[!] 配置文件 {p} 不存在，使用默认配置")
            return cls()

        with open(p, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        def _merge(dc_cls: type, section: dict | None):
            if not section:
                return dc_cls()
            # 只保留 dataclass 中定义的字段
            valid = {f.name for f in dc_cls.__dataclass_fields__.values()}
            return dc_cls(**{k: v for k, v in section.items() if k in valid})

        return cls(
            asr=_merge(ASRConfig, raw.get("asr")),
            tts=_merge(TTSConfig, raw.get("tts")),
            bridge=_merge(BridgeConfig, raw.get("bridge")),
            audio=_merge(AudioConfig, raw.get("audio")),
            vad=_merge(VADConfig, raw.get("vad")),
        )
