"""
OpenClaw 语音助手 —— 主循环

链路:  麦克风 → VAD → ASR → Bridge(OpenClaw/LLM) → TTS → 扬声器

使用 Reachy Mini 硬件麦克风/扬声器:
    python -m openclaw_voice --reachy-mini
    python -m openclaw_voice --reachy-mini gstreamer_no_video
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import time

from .audio import AudioPlayer, AudioRecorder
from .asr import create_asr
from .bridge import create_bridge
from .config import AppConfig
from .tts import create_tts


async def voice_loop(
    config: AppConfig,
    reachy_mini_backend: str | None = None,
) -> None:
    """主语音交互循环

    Args:
        config:              应用配置
        reachy_mini_backend: 不为 None 时使用 Reachy Mini SDK 音频。
                             可选值: default_no_video | gstreamer_no_video | webrtc
    """
    with contextlib.ExitStack() as stack:
        if reachy_mini_backend:
            from reachy_mini import ReachyMini
            from .reachy_audio import ReachyMiniAudioRecorder, ReachyMiniAudioPlayer

            print(f"[ReachyMini] 启动音频后端: {reachy_mini_backend}")
            mini = stack.enter_context(
                ReachyMini(log_level="INFO", media_backend=reachy_mini_backend)
            )
            recorder = ReachyMiniAudioRecorder(mini, config.audio, config.vad)
            player = ReachyMiniAudioPlayer(mini, config.audio)
        else:
            recorder = AudioRecorder(config.audio, config.vad)
            player = AudioPlayer(config.audio)

        asr = create_asr(config.asr)
        tts = create_tts(config.tts)
        bridge = create_bridge(config.bridge)

        print("=" * 52)
        print("  OpenClaw 语音助手")
        print(f"  ASR:    {config.asr.provider} → {config.asr.api_base}")
        print(f"  TTS:    {config.tts.provider} → {config.tts.api_base}")
        print(f"  Bridge: {config.bridge.provider}")
        print("  Ctrl+C 退出")
        print("=" * 52)
        print()

        while True:
            try:
                # ── 1. 录音 (阻塞，在线程中运行以不阻塞事件循环) ──
                print("[*] 正在监听... 请说话")
                wav_data = await asyncio.to_thread(recorder.record_utterance)

                if wav_data is None:
                    # 没检测到语音，继续监听
                    continue

                # ── 2. ASR: 语音 → 文本 ──
                t0 = time.monotonic()
                print("[*] 识别中...")
                text = await asr.transcribe(wav_data)
                asr_ms = int((time.monotonic() - t0) * 1000)

                if not text.strip():
                    print(f"[!] 未识别到文本 ({asr_ms}ms)")
                    continue
                print(f"[>] 你: {text}  ({asr_ms}ms)")

                # ── 3. Bridge: 文本 → AI 回复 ──
                t0 = time.monotonic()
                print("[*] 思考中...")
                reply = await bridge.chat(text)
                llm_ms = int((time.monotonic() - t0) * 1000)

                if not reply.strip():
                    print(f"[!] 无回复 ({llm_ms}ms)")
                    continue
                print(f"[<] AI: {reply}  ({llm_ms}ms)")

                # ── 4. TTS + 播放 ──
                t0 = time.monotonic()
                audio_bytes = await tts.synthesize(reply)
                tts_ms = int((time.monotonic() - t0) * 1000)
                print(f"[*] 播放中... (TTS {tts_ms}ms)")

                # 播放是阻塞的，放到线程
                await asyncio.to_thread(player.play_wav, audio_bytes)
                print()

            except KeyboardInterrupt:
                print("\n再见!")
                break
            except Exception as e:
                print(f"[!] 错误: {e}")
                continue


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenClaw 语音助手 —— Linux 麦克风/扬声器交互"
    )
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出可用音频设备后退出",
    )
    parser.add_argument(
        "--reachy-mini",
        nargs="?",
        const="default_no_video",
        default=None,
        metavar="BACKEND",
        dest="reachy_mini",
        help=(
            "使用 Reachy Mini 的麦克风和扬声器 (需安装 reachy_mini SDK)。"
            " BACKEND 可选: default_no_video (默认), gstreamer_no_video, webrtc"
        ),
    )
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    config = AppConfig.from_yaml(args.config)
    asyncio.run(voice_loop(config, reachy_mini_backend=args.reachy_mini))


if __name__ == "__main__":
    main()
