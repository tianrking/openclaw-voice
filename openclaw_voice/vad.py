"""
VAD (语音活动检测) 引擎 —— 可插拔设计

三种方案，按推荐程度排列:

┌────────────┬────────────┬──────────┬──────────────────────────┐
│ 引擎        │ 准确度      │ CPU 开销  │ 说明                      │
├────────────┼────────────┼──────────┼──────────────────────────┤
│ silero     │ ★★★★★     │ 低        │ 神经网络 VAD，最推荐        │
│ webrtcvad  │ ★★★★      │ 极低      │ Google WebRTC VAD，经典    │
│ energy     │ ★★         │ 极低      │ RMS 能量阈值，仅供兜底      │
└────────────┴────────────┴──────────┴──────────────────────────┘

Silero VAD 在 Jetson Thor 上可以利用 GPU 加速 (torch.cuda)，
但 CPU 推理也足够快 (单帧 <1ms)。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import VADConfig


class VADEngine(ABC):
    """VAD 抽象基类 —— 判断一帧音频是否包含语音"""

    @abstractmethod
    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool:
        """
        Args:
            audio_chunk: float32 单声道音频帧 (shape: [samples] 或 [samples, 1])
            sample_rate: 采样率 (Hz)

        Returns:
            True = 该帧包含语音
        """

    def reset(self) -> None:
        """重置内部状态 (新一轮检测前调用)"""


# ── 方案 1: Silero VAD (推荐) ──────────────────────────────


class SileroVAD(VADEngine):
    """
    Silero VAD —— 基于轻量神经网络的语音活动检测。

    优点:
      - 最高准确度，几乎无误触发
      - 对噪声 (风扇/空调/键盘) 鲁棒
      - 单帧推理 <1ms (CPU)，Jetson GPU 更快
      - 支持 8kHz / 16kHz

    安装:
      pip install silero-vad    # 或 pip install torch torchaudio

    原理:
      滑动窗口 (512 samples @ 16kHz = 32ms)，
      输出 0~1 的语音概率，与阈值比较。
    """

    def __init__(self, config: VADConfig):
        self.threshold = config.energy_threshold  # 复用字段，Silero 下含义为概率阈值
        if self.threshold < 0.1:
            # energy_threshold 默认 0.015 太小，Silero 概率阈值建议 0.3~0.6
            self.threshold = 0.4

        try:
            import torch
            # silero-vad 包提供的加载方式
            try:
                from silero_vad import load_silero_vad
                self._model = load_silero_vad()
            except ImportError:
                # 回退: 通过 torch.hub 加载
                self._model, _ = torch.hub.load(
                    "snakers4/silero-vad", "silero_vad", trust_repo=True
                )
            self._torch = torch
        except ImportError as e:
            raise ImportError(
                "Silero VAD 需要安装 torch:\n"
                "  pip install silero-vad\n"
                "  或 pip install torch torchaudio"
            ) from e

    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool:
        # Silero 要求 512 samples @ 16kHz 或 256 @ 8kHz
        chunk = audio_chunk.flatten()

        # 确保长度是 512 的倍数 (16kHz 下)
        window = 512 if sample_rate == 16000 else 256
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))

        tensor = self._torch.from_numpy(chunk).float()
        prob = self._model(tensor, sample_rate).item()
        return prob > self.threshold

    def reset(self) -> None:
        self._model.reset_states()


# ── 方案 2: WebRTC VAD ─────────────────────────────────────


class WebRTCVAD(VADEngine):
    """
    Google WebRTC VAD —— 经典的基于 GMM 的语音活动检测。

    优点:
      - 极低 CPU 开销，纯 C 实现
      - 比纯能量阈值准确很多
      - 无需 GPU

    安装:
      pip install webrtcvad

    aggressiveness (0~3):
      0 = 最宽松 (宁可误检也不漏检)
      3 = 最严格 (减少误检但可能漏检)
      推荐: 2 或 3 (安静环境用 2，嘈杂用 3)
    """

    def __init__(self, config: VADConfig):
        try:
            import webrtcvad
        except ImportError as e:
            raise ImportError(
                "WebRTC VAD 需要安装:\n  pip install webrtcvad"
            ) from e

        self._vad = webrtcvad.Vad()
        # 将 energy_threshold 映射为 aggressiveness: <0.02 → 3, <0.05 → 2, 其他 → 1
        if config.energy_threshold < 0.02:
            agg = 3
        elif config.energy_threshold < 0.05:
            agg = 2
        else:
            agg = 1
        self._vad.set_mode(agg)

    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool:
        # WebRTC VAD 要求: 16-bit PCM, 帧长 10/20/30ms, 采样率 8/16/32/48kHz
        chunk = audio_chunk.flatten()
        pcm_int16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        pcm_bytes = pcm_int16.tobytes()

        # 如果帧太长，取前 30ms
        max_samples = int(sample_rate * 0.03)  # 30ms
        if len(pcm_int16) > max_samples:
            pcm_bytes = pcm_int16[:max_samples].tobytes()

        try:
            return self._vad.is_speech(pcm_bytes, sample_rate)
        except Exception:
            # 帧长不符合要求时兜底到能量检测
            rms = float(np.sqrt(np.mean(chunk**2)))
            return rms > 0.02


# ── 方案 3: 能量阈值 (兜底) ────────────────────────────────


class EnergyVAD(VADEngine):
    """
    RMS 能量阈值 VAD —— 最简单的方案。

    原理: 计算音频帧的 RMS (均方根能量)，超过阈值即认为是语音。

    缺点:
      - 风扇/空调/键盘等背景噪声容易误触发
      - 轻声说话可能漏检
      - 不推荐用于生产环境

    适合: 安静环境快速验证、无法安装 torch/webrtcvad 时兜底。
    """

    def __init__(self, config: VADConfig):
        self.threshold = config.energy_threshold

    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool:
        rms = float(np.sqrt(np.mean(audio_chunk.flatten() ** 2)))
        return rms > self.threshold


# ── 自适应能量 VAD (改进版) ─────────────────────────────────


class AdaptiveEnergyVAD(VADEngine):
    """
    自适应能量 VAD —— 自动校准背景噪声。

    原理:
      1. 维护一个噪声底值 (noise_floor)，持续用静音帧更新
      2. 动态阈值 = noise_floor * multiplier
      3. 语音 = RMS > 动态阈值 且 RMS > 绝对最低阈值

    比固定阈值好很多，不需要额外依赖。
    """

    def __init__(self, config: VADConfig):
        self.abs_threshold = config.energy_threshold
        self.multiplier = 3.0       # 动态阈值 = 噪声底值 × 此倍数
        self._noise_floor = 0.0
        self._alpha = 0.05          # 噪声底值的指数移动平均系数
        self._frame_count = 0
        self._calibrating = True    # 前 N 帧用于初始校准
        self._calibration_frames = 30  # ~1 秒 @ 30ms/帧

    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int) -> bool:
        rms = float(np.sqrt(np.mean(audio_chunk.flatten() ** 2)))
        self._frame_count += 1

        # 校准期: 用前 N 帧估算噪声底值
        if self._calibrating:
            if self._frame_count == 1:
                self._noise_floor = rms
            else:
                self._noise_floor += (rms - self._noise_floor) * 0.3
            if self._frame_count >= self._calibration_frames:
                self._calibrating = False
            return False  # 校准期间不触发

        dynamic_threshold = max(
            self._noise_floor * self.multiplier,
            self.abs_threshold,
        )
        is_speech = rms > dynamic_threshold

        # 静音帧时缓慢更新噪声底值
        if not is_speech:
            self._noise_floor += (rms - self._noise_floor) * self._alpha

        return is_speech

    def reset(self) -> None:
        self._frame_count = 0
        self._calibrating = True
        self._noise_floor = 0.0


# ── 工厂函数 ────────────────────────────────────────────────


def create_vad(config: VADConfig) -> VADEngine:
    """
    根据配置创建 VAD 引擎。

    自动降级逻辑:
      silero → webrtcvad → adaptive-energy → energy
    """
    engine = config.engine

    if engine == "auto":
        # 尝试最佳方案，自动降级
        for try_engine in ("silero", "webrtcvad", "adaptive-energy"):
            try:
                return _create(try_engine, config)
            except ImportError:
                continue
        return EnergyVAD(config)

    return _create(engine, config)


def _create(engine: str, config: VADConfig) -> VADEngine:
    engines = {
        "silero": SileroVAD,
        "webrtcvad": WebRTCVAD,
        "adaptive-energy": AdaptiveEnergyVAD,
        "energy": EnergyVAD,
    }
    cls = engines.get(engine)
    if cls is None:
        raise ValueError(
            f"未知 VAD 引擎: {engine!r}，可选: {', '.join(engines)}"
        )
    return cls(config)
