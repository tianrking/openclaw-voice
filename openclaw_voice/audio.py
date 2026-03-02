"""
音频录制 / 播放 —— 基于 sounddevice + numpy

录音流程 (状态机):

  ┌──────────┐   语音检测    ┌──────────┐  静音超时   ┌──────────┐
  │  IDLE    │─────────────▶│ RECORDING│────────────▶│  DONE    │
  │ 等待语音  │   (VAD=true)  │ 正在录制  │ (静音>阈值)  │ 返回WAV  │
  └──────────┘              └──────────┘             └──────────┘
       │                         │
       │ 超时                     │ 超时
       ▼                         ▼
   return None              截断返回WAV

VAD 引擎由 vad.py 提供，支持 Silero / WebRTC / 自适应能量 / 固定能量。
"""

from __future__ import annotations

import io
import queue
import time
import wave

import numpy as np
import sounddevice as sd

from .config import AudioConfig, VADConfig
from .vad import VADEngine, create_vad


class AudioRecorder:
    """
    麦克风录音器 —— 配合可插拔 VAD 引擎自动检测语音起止。

    VAD 引擎优先级 (engine=auto 时):
      silero → webrtcvad → adaptive-energy → energy
    """

    def __init__(self, audio_cfg: AudioConfig, vad_cfg: VADConfig):
        self.sr = audio_cfg.sample_rate
        self.channels = audio_cfg.channels
        self.device = audio_cfg.input_device
        self.silence_dur = vad_cfg.silence_duration
        self.min_dur = vad_cfg.min_duration
        self.max_dur = vad_cfg.max_duration
        self.prefix_dur = vad_cfg.prefix_duration

        # 未指定设备时自动探测最佳麦克风
        if self.device is None:
            self.device = self._find_best_input()

        # 检测设备原生采样率，可能与目标 sr 不同
        dev_info = sd.query_devices(self.device, kind="input")
        self.hw_sr = int(dev_info["default_samplerate"])

        # 创建 VAD 引擎
        self.vad: VADEngine = create_vad(vad_cfg)
        print(f"  VAD 引擎: {type(self.vad).__name__}")
        if self.hw_sr != self.sr:
            print(f"  采样率: 设备 {self.hw_sr} Hz → 重采样到 {self.sr} Hz")

    @staticmethod
    def _find_best_input() -> int | None:
        """探测所有输入设备，选择信号最强的作为麦克风。"""
        devs = sd.query_devices()
        candidates: list[tuple[int, float, str]] = []
        for i, d in enumerate(devs):
            if d["max_input_channels"] < 1:
                continue
            try:
                sr = int(d["default_samplerate"])
                audio = sd.rec(
                    int(sr * 0.3), samplerate=sr, channels=1,
                    dtype="float32", device=i, blocking=True,
                )
                peak = float(np.max(np.abs(audio)))
                candidates.append((i, peak, d["name"]))
            except Exception:
                continue

        if not candidates:
            return None

        best_idx, best_peak, best_name = max(candidates, key=lambda x: x[1])
        default_info = sd.query_devices(kind="input")
        default_peak = next(
            (p for idx, p, _ in candidates if idx == sd.default.device[0]), 0.0
        )

        # 只有当默认设备信号明显弱于最佳设备时才切换
        if best_peak > default_peak * 5 and best_peak > 0.01:
            print(f"  自动选择麦克风: 设备 {best_idx} ({best_name})"
                  f"  [peak={best_peak:.4f}]")
            return best_idx

        return None  # 使用系统默认

    @staticmethod
    def _resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """简单整数比重采样 (支持任意比例回退到线性插值)"""
        if from_sr == to_sr:
            return audio
        ratio = from_sr / to_sr
        if ratio == int(ratio):
            # 整数倍降采样 (e.g. 48000→16000 = 3:1)
            return audio[:: int(ratio)]
        # 通用: 线性插值
        n_out = int(len(audio) * to_sr / from_sr)
        indices = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(indices, np.arange(len(audio)), audio.flatten()).astype(
            np.float32
        )

    def record_utterance(self) -> bytes | None:
        """
        录制一段完整语音（自动检测起止）。

        Returns:
            WAV bytes —— 录到语音时返回
            None      —— 超过 max_duration 仍无语音
        """
        chunk_ms = 30
        # 用设备原生采样率录制
        rec_sr = self.hw_sr
        chunk_size = int(rec_sr * chunk_ms / 1000)
        prefix_chunks = max(1, int(self.prefix_dur * 1000 / chunk_ms))

        audio_q: queue.Queue[np.ndarray] = queue.Queue()

        def _cb(indata: np.ndarray, _frames: int, _time, _status):
            audio_q.put(indata.copy())

        # 每次录音前重置 VAD 内部状态
        self.vad.reset()

        ring: list[np.ndarray] = []
        frames: list[np.ndarray] = []
        recording = False
        silence_start: float | None = None
        # 连续语音帧计数 —— 防止单帧噪声误触发
        speech_streak = 0
        speech_trigger = 2  # 连续 N 帧语音才开始录制 (≈60ms)
        t0 = time.monotonic()

        with sd.InputStream(
            samplerate=rec_sr,
            channels=self.channels,
            dtype="float32",
            blocksize=chunk_size,
            device=self.device,
            callback=_cb,
        ):
            while True:
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                elapsed = time.monotonic() - t0

                # VAD 需要目标采样率的音频 (e.g. 16kHz for Silero)
                vad_chunk = self._resample(chunk.flatten(), rec_sr, self.sr)
                is_speech = self.vad.is_speech(vad_chunk, self.sr)

                if not recording:
                    # ── 等待语音开始 ──
                    ring.append(chunk)
                    if len(ring) > prefix_chunks:
                        ring.pop(0)

                    if is_speech:
                        speech_streak += 1
                    else:
                        speech_streak = 0

                    # 连续多帧语音才触发，避免单帧噪声误触
                    if speech_streak >= speech_trigger:
                        recording = True
                        frames.extend(ring)  # 预缓冲含语音起始
                        ring.clear()
                        silence_start = None
                    elif elapsed > self.max_dur:
                        return None
                else:
                    # ── 正在录制 ──
                    frames.append(chunk)
                    if is_speech:
                        silence_start = None
                    else:
                        if silence_start is None:
                            silence_start = time.monotonic()
                        elif time.monotonic() - silence_start > self.silence_dur:
                            break  # 静音超限 → 结束
                    if elapsed > self.max_dur:
                        break

        # 检查最短有效时长 (用录制采样率计算)
        total = sum(f.shape[0] for f in frames)
        if total / rec_sr < self.min_dur:
            return None

        audio = np.concatenate(frames, axis=0).flatten()
        # 重采样到目标采样率
        audio = self._resample(audio, rec_sr, self.sr)
        return self._to_wav(audio)

    def _to_wav(self, audio: np.ndarray) -> bytes:
        """float32 ndarray → 16-bit WAV bytes"""
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()


class AudioPlayer:
    """扬声器播放器 —— 支持 WAV / raw PCM"""

    def __init__(self, audio_cfg: AudioConfig):
        self.device = audio_cfg.output_device
        self.default_sr = audio_cfg.sample_rate

        # 检测输出设备原生采样率
        dev_info = sd.query_devices(self.device, kind="output")
        self.hw_sr = int(dev_info["default_samplerate"])

    @staticmethod
    def _resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """重采样 (整数比直接插值，否则线性插值)"""
        if from_sr == to_sr:
            return audio
        ratio = to_sr / from_sr
        if ratio == int(ratio):
            # 整数倍升采样 (e.g. 16000→48000 = 3x)
            return np.repeat(audio, int(ratio))
        n_out = int(len(audio) * to_sr / from_sr)
        indices = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(indices, np.arange(len(audio)), audio.flatten()).astype(
            np.float32
        )

    def play_wav(self, wav_bytes: bytes) -> None:
        """播放 WAV bytes"""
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
            audio = audio.reshape(-1, ch)

        # 设备不支持该采样率时，重采样到设备原生采样率
        play_sr = sr
        if sr != self.hw_sr:
            audio = self._resample(audio.flatten(), sr, self.hw_sr)
            play_sr = self.hw_sr

        sd.play(audio, samplerate=play_sr, device=self.device)
        sd.wait()

    def play_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int | None = None,
        sample_width: int = 2,
    ) -> None:
        """播放原始 PCM bytes"""
        sr = sample_rate or self.default_sr
        if sample_width == 2:
            audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            audio = np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        play_sr = sr
        if sr != self.hw_sr:
            audio = self._resample(audio.flatten(), sr, self.hw_sr)
            play_sr = self.hw_sr

        sd.play(audio, samplerate=play_sr, device=self.device)
        sd.wait()
