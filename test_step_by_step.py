#!/usr/bin/env python3
"""
OpenClaw Voice —— 分步测试脚本

逐个验证每个环节是否正常工作:
  Step 0: 依赖检查
  Step 1: 音频设备 (列出麦克风/扬声器)
  Step 2: 录音测试 (VAD 检测 → 保存 WAV)
  Step 3: 播放测试 (播放刚录制的 WAV)
  Step 4: ASR 测试 (录音 → 发送到 ASR 服务 → 打印文本)
  Step 5: TTS 测试 (输入文本 → 合成语音 → 播放)
  Step 6: Bridge 测试 (输入文本 → LLM 回复)
  Step 7: 全链路测试 (录音 → ASR → LLM → TTS → 播放)

用法:
  python3 test_step_by_step.py           # 从 step 0 开始
  python3 test_step_by_step.py --step 2  # 跳到 step 2
  python3 test_step_by_step.py --step 4 --config config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

# ────────────────────────────────────────────────────────────
#  Step 0: 依赖检查
# ────────────────────────────────────────────────────────────

def step0_check_deps():
    print("=" * 50)
    print("  Step 0: 依赖检查")
    print("=" * 50)

    deps = {
        "sounddevice": "pip install sounddevice",
        "numpy": "pip install numpy",
        "httpx": "pip install httpx",
        "yaml": "pip install pyyaml",
    }
    optional = {
        "silero_vad": "pip install silero-vad  (推荐, 最佳 VAD)",
        "webrtcvad": "pip install webrtcvad    (备选 VAD)",
    }

    missing = []
    for mod, install in deps.items():
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "ok")
            print(f"  [OK] {mod:15s} {ver}")
        except ImportError:
            print(f"  [!!] {mod:15s} 缺失 → {install}")
            missing.append(install)

    print()
    for mod, install in optional.items():
        try:
            __import__(mod)
            print(f"  [OK] {mod:15s} (可选)")
        except ImportError:
            print(f"  [--] {mod:15s} 未安装 → {install}")

    if missing:
        print(f"\n  缺少必要依赖，请执行:")
        print(f"    pip install sounddevice numpy httpx pyyaml")
        return False

    print("\n  必要依赖齐全!")
    return True


# ────────────────────────────────────────────────────────────
#  Step 1: 音频设备
# ────────────────────────────────────────────────────────────

def step1_list_devices():
    print("\n" + "=" * 50)
    print("  Step 1: 音频设备列表")
    print("=" * 50)

    import sounddevice as sd
    print(sd.query_devices())
    print()

    default_in = sd.query_devices(kind="input")
    default_out = sd.query_devices(kind="output")
    print(f"  默认输入 (麦克风): {default_in['name']}")
    print(f"  默认输出 (扬声器): {default_out['name']}")
    print(f"  输入采样率: {int(default_in['default_samplerate'])} Hz")
    print(f"  输出采样率: {int(default_out['default_samplerate'])} Hz")
    return True


# ────────────────────────────────────────────────────────────
#  Step 2: 录音测试
# ────────────────────────────────────────────────────────────

def step2_record():
    print("\n" + "=" * 50)
    print("  Step 2: 录音测试 (VAD 自动检测)")
    print("=" * 50)

    from openclaw_voice.config import AudioConfig, VADConfig
    from openclaw_voice.audio import AudioRecorder

    audio_cfg = AudioConfig(sample_rate=16000, channels=1)
    vad_cfg = VADConfig(
        engine="auto",
        silence_duration=1.5,
        max_duration=10.0,
    )

    recorder = AudioRecorder(audio_cfg, vad_cfg)

    print("\n  请对着麦克风说一句话...")
    print("  (说完后自动停止，最长 10 秒)\n")

    wav_data = recorder.record_utterance()

    if wav_data is None:
        print("  [!!] 未检测到语音，请检查:")
        print("       1. 麦克风是否插好 / 权限是否开启")
        print("       2. 说话音量是否足够")
        print("       3. 尝试调低 vad.energy_threshold")
        return False

    out_path = Path("/tmp/openclaw-voice-test.wav")
    out_path.write_bytes(wav_data)
    duration = len(wav_data) / (16000 * 2)  # 粗略估算
    print(f"  [OK] 录制成功! 大小: {len(wav_data)} bytes (~{duration:.1f}s)")
    print(f"  [OK] 已保存到: {out_path}")
    print(f"       可用 aplay {out_path} 手动播放验证")
    return True


# ────────────────────────────────────────────────────────────
#  Step 3: 播放测试
# ────────────────────────────────────────────────────────────

def step3_play():
    print("\n" + "=" * 50)
    print("  Step 3: 播放测试")
    print("=" * 50)

    from openclaw_voice.config import AudioConfig
    from openclaw_voice.audio import AudioPlayer

    wav_path = Path("/tmp/openclaw-voice-test.wav")
    if not wav_path.exists():
        print("  [!!] 找不到 /tmp/openclaw-voice-test.wav")
        print("       请先运行 Step 2 录音")
        return False

    player = AudioPlayer(AudioConfig())
    wav_data = wav_path.read_bytes()

    print(f"  正在播放 {wav_path} ...")
    player.play_wav(wav_data)
    print("  [OK] 播放完毕，你应该听到了刚才录制的声音")
    return True


# ────────────────────────────────────────────────────────────
#  Step 4: ASR 测试
# ────────────────────────────────────────────────────────────

def step4_asr(config_path: str | None):
    print("\n" + "=" * 50)
    print("  Step 4: ASR 测试 (语音→文本)")
    print("=" * 50)

    wav_path = Path("/tmp/openclaw-voice-test.wav")
    if not wav_path.exists():
        print("  [!!] 找不到测试音频，请先运行 Step 2")
        return False

    from openclaw_voice.config import AppConfig
    from openclaw_voice.asr import create_asr

    cfg = AppConfig.from_yaml(config_path) if config_path else AppConfig()
    asr = create_asr(cfg.asr)

    print(f"  ASR 服务: {cfg.asr.provider} → {cfg.asr.api_base}")
    print(f"  正在识别...")

    wav_data = wav_path.read_bytes()
    try:
        text = asyncio.run(asr.transcribe(wav_data))
        if text.strip():
            print(f"  [OK] 识别结果: {text}")
            return True
        else:
            print("  [!!] 识别结果为空")
            return False
    except Exception as e:
        print(f"  [!!] ASR 失败: {e}")
        print(f"       请确认 ASR 服务是否在 {cfg.asr.api_base} 运行")
        return False


# ────────────────────────────────────────────────────────────
#  Step 5: TTS 测试
# ────────────────────────────────────────────────────────────

def step5_tts(config_path: str | None):
    print("\n" + "=" * 50)
    print("  Step 5: TTS 测试 (文本→语音)")
    print("=" * 50)

    from openclaw_voice.config import AppConfig
    from openclaw_voice.tts import create_tts
    from openclaw_voice.audio import AudioPlayer

    cfg = AppConfig.from_yaml(config_path) if config_path else AppConfig()
    tts = create_tts(cfg.tts)
    player = AudioPlayer(cfg.audio)

    test_text = "你好，这是一条语音合成测试。"
    print(f"  TTS 服务: {cfg.tts.provider} → {cfg.tts.api_base}")
    print(f"  合成文本: {test_text}")
    print(f"  合成中...")

    try:
        audio = asyncio.run(tts.synthesize(test_text))
        print(f"  [OK] 合成成功! 音频大小: {len(audio)} bytes")
        print(f"  正在播放...")
        player.play_wav(audio)
        print(f"  [OK] 播放完毕")
        return True
    except Exception as e:
        print(f"  [!!] TTS 失败: {e}")
        print(f"       请确认 TTS 服务是否在 {cfg.tts.api_base} 运行")
        return False


# ────────────────────────────────────────────────────────────
#  Step 6: Bridge 测试
# ────────────────────────────────────────────────────────────

def step6_bridge(config_path: str | None):
    print("\n" + "=" * 50)
    print("  Step 6: Bridge 测试 (文本→AI回复)")
    print("=" * 50)

    from openclaw_voice.config import AppConfig
    from openclaw_voice.bridge import create_bridge

    cfg = AppConfig.from_yaml(config_path) if config_path else AppConfig()
    bridge = create_bridge(cfg.bridge)

    test_msg = "你好，请用一句话介绍你自己。"
    print(f"  Bridge: {cfg.bridge.provider}")
    print(f"  发送: {test_msg}")
    print(f"  等待回复...")

    try:
        reply = asyncio.run(bridge.chat(test_msg))
        if reply.strip():
            print(f"  [OK] 回复: {reply}")
            return True
        else:
            print("  [!!] 回复为空")
            return False
    except Exception as e:
        print(f"  [!!] Bridge 失败: {e}")
        if cfg.bridge.provider == "openclaw-cli":
            print(f"       请确认 openclaw 已安装且 gateway 正在运行")
            print(f"       测试: openclaw agent -m 'hello' --json")
        else:
            print(f"       请确认 LLM 服务是否在 {cfg.bridge.api_base} 运行")
        return False


# ────────────────────────────────────────────────────────────
#  Step 7: 全链路测试
# ────────────────────────────────────────────────────────────

def step7_full(config_path: str | None):
    print("\n" + "=" * 50)
    print("  Step 7: 全链路测试 (录音→ASR→LLM→TTS→播放)")
    print("=" * 50)

    from openclaw_voice.config import AppConfig
    from openclaw_voice.audio import AudioRecorder, AudioPlayer
    from openclaw_voice.asr import create_asr
    from openclaw_voice.tts import create_tts
    from openclaw_voice.bridge import create_bridge

    cfg = AppConfig.from_yaml(config_path) if config_path else AppConfig()

    recorder = AudioRecorder(cfg.audio, cfg.vad)
    player = AudioPlayer(cfg.audio)
    asr = create_asr(cfg.asr)
    tts = create_tts(cfg.tts)
    bridge = create_bridge(cfg.bridge)

    print("\n  请对着麦克风说一句话 (比如: 今天天气怎么样)...\n")

    # 录音
    wav_data = recorder.record_utterance()
    if wav_data is None:
        print("  [!!] 未检测到语音")
        return False

    async def _run():
        # ASR
        t0 = time.monotonic()
        text = await asr.transcribe(wav_data)
        print(f"  [ASR]    你说: {text}  ({int((time.monotonic()-t0)*1000)}ms)")
        if not text.strip():
            return False

        # Bridge
        t0 = time.monotonic()
        reply = await bridge.chat(text)
        print(f"  [LLM]    回复: {reply}  ({int((time.monotonic()-t0)*1000)}ms)")
        if not reply.strip():
            return False

        # TTS
        t0 = time.monotonic()
        audio = await tts.synthesize(reply)
        print(f"  [TTS]    合成: {len(audio)} bytes  ({int((time.monotonic()-t0)*1000)}ms)")

        # 播放
        player.play_wav(audio)
        print(f"  [OK] 全链路完成!")
        return True

    return asyncio.run(_run())


# ────────────────────────────────────────────────────────────
#  主入口
# ────────────────────────────────────────────────────────────

STEPS = {
    0: ("依赖检查",    step0_check_deps),
    1: ("音频设备",    step1_list_devices),
    2: ("录音测试",    step2_record),
    3: ("播放测试",    step3_play),
    4: ("ASR 测试",   step4_asr),
    5: ("TTS 测试",   step5_tts),
    6: ("Bridge 测试", step6_bridge),
    7: ("全链路测试",   step7_full),
}


def main():
    parser = argparse.ArgumentParser(description="OpenClaw Voice 分步测试")
    parser.add_argument("--step", "-s", type=int, default=None,
                        help="跳到指定步骤 (0-7)")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="配置文件路径 (Step 4-7 需要)")
    args = parser.parse_args()

    print()
    print("  OpenClaw Voice —— 分步测试")
    print("  步骤: " + " → ".join(f"{k}:{v[0]}" for k, v in STEPS.items()))
    print()

    start = args.step if args.step is not None else 0

    for step_num in range(start, 8):
        name, fn = STEPS[step_num]

        # Step 0-3 不需要 config 参数
        if step_num <= 3:
            ok = fn()
        else:
            ok = fn(args.config)

        if not ok:
            print(f"\n  Step {step_num} ({name}) 未通过，请修复后重试:")
            print(f"    python3 test_step_by_step.py --step {step_num}")
            sys.exit(1)

        if step_num < 7:
            print()
            try:
                input(f"  按 Enter 继续 Step {step_num + 1}... (Ctrl+C 退出)")
            except KeyboardInterrupt:
                print("\n  已退出")
                return

    print("\n  全部测试通过! 可以运行完整助手了:")
    print("    openclaw-voice -c config.yaml")
    print("    # 或 python -m openclaw_voice -c config.yaml")


if __name__ == "__main__":
    main()
