"""
Reachy Mini 专用音频后端

将 ReachyMini SDK 的音频接口适配为 OpenClaw Voice 的
AudioRecorder / AudioPlayer 协议，确保使用 Reachy Mini 的
ReSpeaker 麦克风阵列和机器人扬声器。

用法 (通过 main.py --reachy-mini):
    from reachy_mini import ReachyMini
    from .reachy_audio import ReachyMiniAudioRecorder, ReachyMiniAudioPlayer

    with ReachyMini(log_level="INFO", media_backend="default_no_video") as mini:
        recorder = ReachyMiniAudioRecorder(mini, config.audio, config.vad)
        player   = ReachyMiniAudioPlayer(mini, config.audio)
        ...

支持的 media_backend:
    default_no_video   — sounddevice (推荐，跨平台)
    gstreamer_no_video — GStreamer (Linux 主推)
    webrtc             — WebRTC (远程/无线)
"""

from __future__ import annotations

import io
import time
import wave

import numpy as np

from .config import AudioConfig, VADConfig
from .vad import VADEngine, create_vad


class ReachyMiniAudioRecorder:
    """
    基于 ReachyMini SDK 的麦克风录音器。

    通过 mini.media.start_recording() / get_audio_sample() / stop_recording()
    采集音频，配合可插拔 VAD 引擎自动检测语音起止，返回 WAV bytes。
    与 AudioRecorder 接口兼容 (record_utterance → bytes | None)。
    """

    def __init__(self, mini, audio_cfg: AudioConfig, vad_cfg: VADConfig):
        """
        Args:
            mini: ReachyMini 实例 (需在 with 块内)
            audio_cfg: 音频配置 (sample_rate / channels)
            vad_cfg:   VAD 配置
        """
        self.mini = mini
        self.sr = audio_cfg.sample_rate        # 目标采样率 (VAD / ASR 用)
        self.silence_dur = vad_cfg.silence_duration
        self.min_dur = vad_cfg.min_duration
        self.max_dur = vad_cfg.max_duration
        self.prefix_dur = vad_cfg.prefix_duration

        self.hw_sr: int = mini.media.get_input_audio_samplerate()
        self.vad: VADEngine = create_vad(vad_cfg)

        print(f"  [ReachyMini 麦克风] 硬件采样率: {self.hw_sr} Hz")
        print(f"  VAD 引擎: {type(self.vad).__name__}")
        if self.hw_sr != self.sr:
            print(f"  采样率: {self.hw_sr} Hz → 重采样到 {self.sr} Hz")

    # ── 采样率转换 ──────────────────────────────────────────────────────────

    @staticmethod
    def _resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """整数比直接抽取/复制，否则线性插值。"""
        if from_sr == to_sr:
            return audio
        ratio = from_sr / to_sr
        if ratio == int(ratio):
            return audio[:: int(ratio)]
        n_out = int(len(audio) * to_sr / from_sr)
        indices = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(indices, np.arange(len(audio)), audio.flatten()).astype(
            np.float32
        )

    # ── 录音主流程 ──────────────────────────────────────────────────────────

    def record_utterance(self) -> bytes | None:
        """
        录制一段完整语音（自动检测起止）。

        Returns:
            WAV bytes —— 录到有效语音时返回
            None      —— 超时未检测到语音
        """
        chunk_ms = 30
        vad_chunk_size = int(self.sr * chunk_ms / 1000)   # VAD 固定帧 (目标SR)
        max_ring_samples = int(self.hw_sr * self.prefix_dur)  # 预缓冲长度 (hw_sr)

        self.vad.reset()

        # ring: 环形缓冲，保存语音前最多 prefix_dur 秒的原始音频 (hw_sr 单声道)
        ring = np.array([], dtype=np.float32)
        # frames: 已确认的语音原始音频 (hw_sr 单声道)
        frames: list[np.ndarray] = []
        # vad_buf: 待 VAD 处理的重采样音频 (目标 SR)
        vad_buf = np.array([], dtype=np.float32)

        recording = False
        silence_start: float | None = None
        speech_streak = 0
        speech_trigger = 2      # 连续 N 帧语音才触发 (≈60ms)
        t0 = time.monotonic()

        self.mini.media.start_recording()
        try:
            while True:
                elapsed = time.monotonic() - t0

                # ── 拉取 Reachy Mini 音频数据 ──
                raw = self.mini.media.get_audio_sample()
                if raw is None:
                    time.sleep(0.005)
                    if not recording and elapsed > self.max_dur:
                        return None
                    continue

                # ReSpeaker 可能是多通道 (e.g. 2ch / 4ch)，取第一通道
                mono_hw: np.ndarray = (
                    raw[:, 0] if raw.ndim > 1 else raw.flatten()
                ).astype(np.float32)

                # ── 更新 VAD 缓冲 ──
                mono_target = self._resample(mono_hw, self.hw_sr, self.sr)
                vad_buf = np.concatenate([vad_buf, mono_target])

                # ── 以固定帧大小运行 VAD ──
                while len(vad_buf) >= vad_chunk_size:
                    vad_chunk = vad_buf[:vad_chunk_size]
                    vad_buf = vad_buf[vad_chunk_size:]
                    is_speech = self.vad.is_speech(vad_chunk, self.sr)

                    if not recording:
                        # 维护预缓冲
                        ring = np.concatenate([ring, mono_hw])
                        if len(ring) > max_ring_samples:
                            ring = ring[-max_ring_samples:]

                        if is_speech:
                            speech_streak += 1
                        else:
                            speech_streak = 0

                        if speech_streak >= speech_trigger:
                            recording = True
                            frames.append(ring.copy())
                            ring = np.array([], dtype=np.float32)
                            silence_start = None
                        elif elapsed > self.max_dur:
                            return None

                    else:
                        frames.append(mono_hw)

                        if is_speech:
                            silence_start = None
                        else:
                            if silence_start is None:
                                silence_start = time.monotonic()
                            elif time.monotonic() - silence_start > self.silence_dur:
                                return self._build_wav(frames)

                        if elapsed > self.max_dur:
                            return self._build_wav(frames) if frames else None

        finally:
            self.mini.media.stop_recording()

        return None

    def _build_wav(self, frames: list[np.ndarray]) -> bytes | None:
        """将原始帧列表转换为 WAV bytes。"""
        if not frames:
            return None
        audio_hw = np.concatenate(frames).flatten()
        if len(audio_hw) / self.hw_sr < self.min_dur:
            return None
        audio = self._resample(audio_hw, self.hw_sr, self.sr)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()


class ReachyMiniAudioPlayer:
    """
    基于 ReachyMini SDK 的扬声器播放器。

    通过 mini.media.start_playing() / push_audio_sample() / stop_playing()
    将 WAV / PCM 音频推送到 Reachy Mini 扬声器。
    与 AudioPlayer 接口兼容 (play_wav / play_pcm)。
    """

    def __init__(self, mini, audio_cfg: AudioConfig):
        """
        Args:
            mini:      ReachyMini 实例 (需在 with 块内)
            audio_cfg: 音频配置 (sample_rate 用于无 WAV 头的 PCM)
        """
        self.mini = mini
        self.default_sr = audio_cfg.sample_rate
        self.hw_sr: int = mini.media.get_output_audio_samplerate()
        print(f"  [ReachyMini 扬声器] 硬件采样率: {self.hw_sr} Hz")

    # ── 采样率转换 ──────────────────────────────────────────────────────────

    @staticmethod
    def _resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """整数比直接重复/抽取，否则线性插值。"""
        if from_sr == to_sr:
            return audio
        ratio = to_sr / from_sr
        if ratio == int(ratio):
            return np.repeat(audio, int(ratio))
        n_out = int(len(audio) * to_sr / from_sr)
        indices = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(indices, np.arange(len(audio)), audio.flatten()).astype(
            np.float32
        )

    # ── 播放核心 ────────────────────────────────────────────────────────────

    def _push_and_wait(self, audio: np.ndarray, src_sr: int) -> None:
        """
        将单声道 float32 音频推送到 Reachy Mini 扬声器并等待播放完毕。

        Args:
            audio:  float32 单声道音频数组
            src_sr: 音频原始采样率
        """
        if src_sr != self.hw_sr:
            audio = self._resample(audio.flatten(), src_sr, self.hw_sr)
        audio = audio.flatten().astype(np.float32)

        total_samples = len(audio)
        duration = total_samples / self.hw_sr
        chunk_size = int(self.hw_sr * 0.02)  # 20ms 块

        self.mini.media.start_playing()
        try:
            for i in range(0, total_samples, chunk_size):
                chunk = audio[i: i + chunk_size]
                self.mini.media.push_audio_sample(chunk)
                time.sleep(0.01)
            # 等待缓冲区完成播放
            time.sleep(duration + 0.3)
        finally:
            self.mini.media.stop_playing()

    # ── 公开接口 (与 AudioPlayer 兼容) ─────────────────────────────────────

    def play_wav(self, wav_bytes: bytes) -> None:
        """播放 WAV bytes，通过 Reachy Mini 扬声器输出。"""
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())

        if sw == 2:
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        else:
            raise ValueError(f"不支持 {sw * 8}-bit 采样")

        if ch > 1:
            audio = audio.reshape(-1, ch)[:, 0]  # 混合为单声道

        self._push_and_wait(audio.flatten(), sr)

    def play_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int | None = None,
        sample_width: int = 2,
    ) -> None:
        """播放原始 PCM bytes，通过 Reachy Mini 扬声器输出。"""
        sr = sample_rate or self.default_sr
        if sample_width == 2:
            audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            audio = np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        self._push_and_wait(audio.flatten(), sr)
