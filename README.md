# OpenClaw Voice —— Linux 语音交互助手

通过本地麦克风和扬声器与 OpenClaw（或任意 LLM）进行中文语音对话。
独立 Python 项目，不修改 OpenClaw 任何代码，所有 AI 服务通过标准 API 对接。

---

## 整体架构

```
┌──────────┐    ┌────────────┐    ┌───────────────────┐    ┌────────────┐    ┌──────────┐
│  麦克风    │───▶│  ASR 服务   │───▶│ OpenClaw / LLM    │───▶│  TTS 服务   │───▶│  扬声器    │
│  Linux    │    │ Jetson/云   │    │ Agent 完整管线     │    │ Jetson/云   │    │  Linux   │
└──────────┘    └────────────┘    └───────────────────┘    └────────────┘    └──────────┘
     录音           语音→文本            文本→回复              文本→语音           播放
    (VAD)       Whisper 兼容 API     openclaw agent       OpenAI 兼容 API
```

**数据流**: 麦克风 → VAD 检测 → 录制 WAV → ASR 转文字 → Bridge 生成回复 → TTS 合成语音 → 扬声器播放

---

## 设计原则

| 原则 | 说明 |
|------|------|
| **标准接口** | ASR / TTS / LLM 均使用 OpenAI 兼容 API，可对接任意实现该协议的服务 |
| **可插拔** | 每个组件都是抽象基类 + 工厂模式，新增 Provider 只需继承一个类 |
| **Jetson Thor 友好** | 修改 `config.yaml` 中的 `api_base` 地址即可对接局域网边缘设备 |
| **零侵入** | 不修改 OpenClaw 任何代码，通过 `openclaw agent` CLI 命令集成 |
| **VAD 可选** | 四种语音活动检测引擎，自动降级，适配不同硬件环境 |

---

## 项目结构

```
openclaw-voice/
├── pyproject.toml              # Python 项目配置 + 依赖声明
├── config.example.yaml         # 示例配置文件（详细中文注释）
├── test_step_by_step.py        # 分步测试脚本（逐环节验证）
├── README.md
├── scripts/
│   ├── asr_sherpa.py           # 本地 ASR 脚本 (sherpa-onnx SenseVoice)
│   ├── tts_sherpa.py           # 本地 TTS 脚本 (sherpa-onnx VITS-theresa)
│   └── download_models.sh      # 下载 sherpa-onnx 模型（SenseVoice + VITS）
└── openclaw_voice/
    ├── __init__.py
    ├── __main__.py             # python -m openclaw_voice 入口
    ├── main.py                 # 主循环: 录音 → ASR → Bridge → TTS → 播放
    ├── config.py               # dataclass 配置，从 YAML 加载
    ├── audio.py                # 麦克风录音（集成 VAD）+ 扬声器播放
    ├── vad.py                  # VAD 引擎: Silero / WebRTC / 自适应能量 / 固定能量
    ├── asr.py                  # ASR 抽象接口 + 三种 Provider 实现
    ├── tts.py                  # TTS 抽象接口 + 三种 Provider 实现
    ├── bridge.py               # LLM 桥接: OpenClaw CLI / OpenAI 兼容 API
    └── reachy_audio.py         # Reachy Mini 硬件音频（可选，需 reachy_mini SDK）
```

---

## 环境要求

- **Python** >= 3.10
- **系统**: Linux（已测试 Ubuntu 24.04 / Jetson）
- **音频**: ALSA 或 PipeWire（需要有麦克风和扬声器）

---

## 安装

### 1. 安装项目与核心依赖

```bash
cd openclaw-voice
pip install -e .
```

这会自动安装四个核心依赖：`sounddevice`、`numpy`、`httpx`、`pyyaml`。

### 2. 安装 VAD 引擎（推荐）

根据硬件条件选一个即可，不装也能运行（会使用内置的自适应能量检测）：

```bash
# 方案 A: Silero VAD（推荐，最准确，Jetson Thor 可利用 GPU）
pip install silero-vad

# 方案 B: WebRTC VAD（经典，CPU 极低）
pip install webrtcvad

# 方案 C: 不装（自动使用内置自适应能量 VAD，无额外依赖）
```

### 3. 准备配置文件

```bash
cp config.example.yaml config.yaml
```

---

## 配置说明

配置文件 `config.yaml` 分为 5 个部分，每个部分都有默认值，按需修改。

### ASR（语音识别）—— 麦克风音频 → 文本

标准接口: `POST {api_base}/v1/audio/transcriptions`

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `provider` | string | `openai-api` | `openai-api` / `local-command` / `voiceapi` |
| `api_base` | string | `http://localhost:8000` | Whisper 兼容 API 地址 |
| `api_key` | string | `""` | API 密钥（本地服务通常留空） |
| `model` | string | `whisper-large-v3` | 模型名称 |
| `language` | string | `zh` | 语言代码 |
| `command` | string | `""` | `local-command` 模式的命令模板，`{input}` 替换为 WAV 路径 |

兼容的 ASR 服务（均可部署在 Jetson Thor 上）:
- [faster-whisper-server](https://github.com/fedirz/faster-whisper-server) — 推荐，GPU 加速
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) — `--server` 模式
- [FunASR](https://github.com/modelscope/FunASR) — 阿里开源，中文优化
- OpenAI Whisper API

**本地离线模式**（`local-command` + sherpa-onnx，无需网络）:

```bash
# 1. 安装 sherpa-onnx
pip install sherpa-onnx

# 2. 下载模型（SenseVoice 中英日韩粤，约 300MB）
bash scripts/download_models.sh

# 3. 配置
# asr:
#   provider: local-command
#   command: "python /path/to/scripts/asr_sherpa.py {input}"
```

### TTS（语音合成）—— 文本 → 扬声器音频

标准接口: `POST {api_base}/v1/audio/speech`

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `provider` | string | `openai-api` | `openai-api` / `local-command` / `voiceapi` |
| `api_base` | string | `http://localhost:8001` | TTS 兼容 API 地址 |
| `api_key` | string | `""` | API 密钥 |
| `model` | string | `tts-1` | 模型名称 |
| `voice` | string | `alloy` | 音色（`voiceapi` 模式下为 Speaker ID 字符串，如 `"0"`） |
| `speed` | float | `1.0` | 语速倍率 |
| `response_format` | string | `wav` | 输出格式: `wav` / `mp3` / `pcm` |
| `command` | string | `""` | `local-command` 模式的命令模板，`{output}` 替换为 WAV 输出路径 |

兼容的 TTS 服务:
- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) — 推荐中文，阿里开源
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) — 声音克隆
- [Piper](https://github.com/rhasspy/piper) — 轻量，适合边缘设备
- [ChatTTS](https://github.com/2noise/ChatTTS) — 自然对话风格
- OpenAI TTS API

**本地离线模式**（`local-command` + sherpa-onnx VITS-theresa，无需网络）:

```bash
# 模型由 scripts/download_models.sh 一并下载
# tts:
#   provider: local-command
#   command: "python /path/to/scripts/tts_sherpa.py {output}"
```

### Bridge（LLM 桥接）—— 文本 → AI 回复

两种模式可选:

| 模式 | 说明 | 适合场景 |
|------|------|---------|
| `openclaw-cli` | 通过 `openclaw agent` 命令，复用完整 Agent 管线（工具调用、会话持久化、多 Agent 路由） | 需要 OpenClaw 全部能力 |
| `openai-api` | 直连 OpenAI 兼容 LLM API（`/v1/chat/completions`），延迟最低 | 纯对话，Jetson Thor 本地 LLM |

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `provider` | string | `openclaw-cli` | `openclaw-cli` 或 `openai-api` |
| `session_id` | string | `voice-linux` | 会话 ID（相同 ID 上下文连续） |
| `openclaw_bin` | string | `openclaw` | openclaw 可执行文件路径 |
| `thinking` | string | `low` | 思考级别: `off` / `minimal` / `low` / `medium` / `high` |
| `timeout` | int | `120` | 超时秒数 |
| `api_base` | string | `http://localhost:8002` | `openai-api` 模式的 LLM 地址 |
| `api_key` | string | `""` | API 密钥 |
| `model` | string | `""` | 模型名称 |
| `system_prompt` | string | （内置） | 系统提示词 |

兼容的 LLM 服务:
- [vLLM](https://github.com/vllm-project/vllm) — 推荐，高吞吐
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — `--server` 模式
- [Ollama](https://ollama.ai) — 最简部署
- [TGI](https://github.com/huggingface/text-generation-inference)
- OpenAI API

### 音频设备

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `sample_rate` | int | `16000` | 采样率 (Hz) |
| `channels` | int | `1` | 声道数 |
| `input_device` | int/string/null | `null` | 输入设备（null = 系统默认麦克风） |
| `output_device` | int/string/null | `null` | 输出设备（null = 系统默认扬声器） |

用 `openclaw-voice --list-devices` 查看所有设备编号。

### VAD（语音活动检测）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `engine` | string | `auto` | VAD 引擎（见下表） |
| `energy_threshold` | float | `0.015` | 能量/概率阈值 |
| `silence_duration` | float | `1.5` | 静音多久算说完（秒） |
| `min_duration` | float | `0.3` | 最短有效语音（秒） |
| `max_duration` | float | `30.0` | 最大录音时长（秒） |
| `prefix_duration` | float | `0.3` | 语音开始前预缓冲（秒） |

**VAD 引擎对比:**

| 引擎 | 准确度 | CPU 开销 | 安装 | 说明 |
|------|--------|---------|------|------|
| `silero` | 最高 | <1ms/帧 | `pip install silero-vad` | 神经网络 VAD，最推荐 |
| `webrtcvad` | 高 | 极低 | `pip install webrtcvad` | Google WebRTC，经典可靠 |
| `adaptive-energy` | 中 | 极低 | 无需额外依赖 | 自适应噪声底值，自动校准 |
| `energy` | 低 | 极低 | 无需额外依赖 | 固定 RMS 阈值，仅供调试 |

`engine: auto` 时按 silero → webrtcvad → adaptive-energy 顺序自动降级。

**VAD 工作原理（录音状态机）:**

```
 ┌──────────┐   连续2帧语音    ┌──────────┐   静音超时    ┌──────────┐
 │   IDLE   │───────────────▶│ RECORDING│────────────▶│   DONE   │
 │  等待语音  │  (防单帧误触)   │   录制中   │ (默认1.5秒)  │  返回WAV  │
 └──────────┘               └──────────┘             └──────────┘
       │                         │
       │ ring buffer             │ 每帧追加到 frames[]
       │ (预缓冲 300ms)           │ speech → 重置静音计时器
       ▼                         │ silence → 开始/继续计时
  保留最近 N 帧               超过 max_duration 也截断
  触发时一并录入
```

---

## 分步测试

项目自带分步测试脚本 `test_step_by_step.py`，逐个环节验证，定位问题。

### 测试步骤总览

| Step | 测什么 | 需要什么 | 需要远程服务 |
|------|--------|---------|:----------:|
| 0 | 依赖检查 | Python 3.10+ | - |
| 1 | 音频设备列表 | sounddevice | - |
| 2 | 麦克风录音 + VAD | 麦克风 | - |
| 3 | 扬声器播放 | 扬声器 | - |
| 4 | ASR 语音识别 | config.yaml | ASR 服务 |
| 5 | TTS 语音合成 | config.yaml | TTS 服务 |
| 6 | Bridge LLM 回复 | config.yaml | LLM 服务 |
| 7 | 全链路端到端 | config.yaml | 全部 |

### 运行测试

```bash
# 从 Step 0 开始逐步测试（每步通过后按 Enter 继续）
python3 test_step_by_step.py

# 跳到指定步骤（修复某个环节后直接重测）
python3 test_step_by_step.py --step 2

# Step 4 开始需要指定配置文件
python3 test_step_by_step.py --step 4 --config config.yaml
```

### 测试详细说明

**Step 0 — 依赖检查**

检查必要和可选的 Python 包是否安装。如果缺失会给出安装命令。

```
  [OK] sounddevice     0.5.1
  [OK] numpy           1.26.4
  [OK] httpx           0.27.0
  [OK] yaml            (pyyaml)
  [OK] silero_vad      (可选)
  [--] webrtcvad       未安装 → pip install webrtcvad
```

**Step 1 — 音频设备**

列出系统所有音频输入/输出设备，确认麦克风和扬声器被识别。

```
  默认输入 (麦克风): USB PnP Sound Device
  默认输出 (扬声器): Built-in Audio Analog Stereo
```

如果看不到麦克风，检查:
- 麦克风是否插好
- `pactl list sources short` 或 `arecord -l` 是否能看到设备
- PipeWire / PulseAudio 是否运行

**Step 2 — 录音测试**

对着麦克风说一句话，VAD 自动检测起止，录制保存为 `/tmp/openclaw-voice-test.wav`。

```
  VAD 引擎: SileroVAD
  请对着麦克风说一句话...
  [OK] 录制成功! 大小: 64044 bytes (~2.0s)
  [OK] 已保存到: /tmp/openclaw-voice-test.wav
```

如果未检测到语音:
- 说话声音大一点
- 降低 `vad.energy_threshold`（energy 模式）
- 降低 `vad.silence_duration` 到 `1.0`
- 手动验证: `arecord -d 3 -f S16_LE -r 16000 /tmp/test.wav && aplay /tmp/test.wav`

**Step 3 — 播放测试**

播放 Step 2 录制的音频，确认扬声器工作正常。

**Step 4 — ASR 测试**

将 Step 2 录制的音频发送到 ASR 服务进行识别。需要先在 `config.yaml` 中配置 `asr.api_base`。

```
  ASR 服务: openai-api → http://192.168.1.100:8000
  [OK] 识别结果: 你好，今天天气怎么样
```

如果失败:
- 确认 ASR 服务是否在运行
- `curl http://<asr-ip>:8000/v1/audio/transcriptions -F file=@/tmp/openclaw-voice-test.wav -F model=whisper-large-v3`

**Step 5 — TTS 测试**

发送一段测试文本到 TTS 服务合成语音并播放。需要配置 `tts.api_base`。

```
  TTS 服务: openai-api → http://192.168.1.100:8001
  合成文本: 你好，这是一条语音合成测试。
  [OK] 合成成功! 音频大小: 128000 bytes
```

如果失败:
- 确认 TTS 服务是否在运行
- `curl http://<tts-ip>:8001/v1/audio/speech -H "Content-Type: application/json" -d '{"model":"tts-1","input":"测试","voice":"alloy"}' --output /tmp/test.wav && aplay /tmp/test.wav`

**Step 6 — Bridge 测试**

发送一条文本消息到 OpenClaw 或 LLM，验证能获得回复。

`openclaw-cli` 模式需要确保:
- `openclaw` 命令可用
- OpenClaw gateway 正在运行（`openclaw gateway run`）
- 测试: `openclaw agent -m "你好" --session-id test --json`

`openai-api` 模式需要确保:
- LLM 服务在 `bridge.api_base` 上运行
- `curl http://<llm-ip>:8002/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"your-model","messages":[{"role":"user","content":"你好"}]}'`

**Step 7 — 全链路测试**

一次完整的语音交互: 录音 → ASR → LLM → TTS → 播放。带耗时统计。

```
  [ASR]    你说: 今天天气怎么样  (320ms)
  [LLM]    回复: 我无法查询实时天气，建议你看看窗外或查天气应用。  (1850ms)
  [TTS]    合成: 48000 bytes  (280ms)
  [OK] 全链路完成!
```

---

## 运行

测试全部通过后，启动完整的语音助手:

```bash
# 方式 1: 通过入口脚本
openclaw-voice -c config.yaml

# 方式 2: 通过 Python 模块
python -m openclaw_voice -c config.yaml

# 列出音频设备
openclaw-voice --list-devices
```

运行后持续监听麦克风，检测到语音即触发交互循环。`Ctrl+C` 退出。

---

## Reachy Mini 硬件集成

`--reachy-mini` 参数启用 Reachy Mini SDK 音频后端，使用机器人自带的 **ReSpeaker 麦克风阵列**和**机器人扬声器**，替代系统默认音频设备。

### 前置条件

```bash
# 需要安装 reachy_mini SDK（通常已在 reachy conda 环境中）
conda activate reachy
pip install reachy-mini   # 如未安装
```

### 启动命令

```bash
# 使用 Reachy Mini 麦克风 + 扬声器（默认后端）
python -m openclaw_voice -c config.yaml --reachy-mini

# 指定后端（可选: default_no_video | gstreamer_no_video | webrtc）
python -m openclaw_voice -c config.yaml --reachy-mini gstreamer_no_video
```

### 工作原理

- SDK 自动检测 USB 设备名 `"Reachy Mini Audio"`，设备未插入时回退到系统默认麦克风
- `ReachyMiniAudioRecorder` 封装 `mini.media.start_recording()` / `get_audio_sample()` / `stop_recording()`，集成 VAD 检测
- `ReachyMiniAudioPlayer` 封装 `start_playing()` / `push_audio_sample()` / `stop_playing()`，自动重采样

---

## Jetson Thor 部署示例

ASR / TTS / LLM 全部运行在局域网 Jetson Thor 上，Linux 主机只负责音频采集和播放:

```
 Linux 主机 (麦克风+扬声器)             Jetson Thor (局域网)
 ┌──────────────────────┐             ┌──────────────────────┐
 │  openclaw-voice      │  ──HTTP──▶  │  ASR  :8000          │
 │                      │  ──HTTP──▶  │  TTS  :8001          │
 │  录音 → 发请求       │  ──HTTP──▶  │  LLM  :8002          │
 │  收响应 → 播放       │             │                      │
 └──────────────────────┘             └──────────────────────┘
```

**config.yaml 示例:**

```yaml
asr:
  provider: openai-api
  api_base: "http://192.168.1.100:8000"    # Jetson Thor: faster-whisper-server
  model: "whisper-large-v3"
  language: "zh"

tts:
  provider: openai-api
  api_base: "http://192.168.1.100:8001"    # Jetson Thor: CosyVoice / GPT-SoVITS
  model: "tts-1"
  voice: "alloy"

bridge:
  provider: openai-api                      # 直连 Jetson LLM，最低延迟
  api_base: "http://192.168.1.100:8002"    # Jetson Thor: vLLM / llama.cpp
  model: "qwen2.5-72b"
  system_prompt: "你是一个有用的语音助手，请简洁回答，保持口语化。"

vad:
  engine: auto                              # Jetson 有 GPU，优先用 silero
  silence_duration: 1.2
```

**Jetson Thor 端推荐的服务组合:**

| 组件 | 推荐服务 | 端口 | 部署命令参考 |
|------|---------|------|------------|
| ASR | faster-whisper-server | 8000 | `uvicorn faster_whisper_server.main:app --port 8000` |
| TTS | CosyVoice | 8001 | 参考 CosyVoice 官方 README |
| LLM | vLLM | 8002 | `vllm serve qwen2.5-72b --port 8002` |

---

## 标准 API 接口规范

本项目使用的三个标准接口，方便对接任意兼容服务:

### ASR 接口

```
POST {api_base}/v1/audio/transcriptions
Content-Type: multipart/form-data

字段:
  file      : WAV 音频文件 (16kHz, 16-bit, mono)
  model     : 模型名称
  language  : 语言代码 (可选)

响应:
  {"text": "识别出的文本"}
```

### TTS 接口

```
POST {api_base}/v1/audio/speech
Content-Type: application/json

请求体:
  {"model": "tts-1", "input": "要合成的文本", "voice": "alloy", "speed": 1.0}

响应:
  音频二进制数据 (WAV/MP3/PCM，取决于 response_format)
```

### LLM 接口（Bridge openai-api 模式）

```
POST {api_base}/v1/chat/completions
Content-Type: application/json

请求体:
  {"model": "模型名", "messages": [{"role": "user", "content": "你好"}]}

响应:
  {"choices": [{"message": {"content": "回复文本"}}]}
```

---

## 扩展自定义 Provider

每个组件都是 ABC 抽象类 + 工厂函数，继承后实现一个方法即可:

```python
# 自定义 ASR —— 只需实现 transcribe()
from openclaw_voice.asr import ASRProvider

class MyASR(ASRProvider):
    async def transcribe(self, audio_wav: bytes) -> str:
        # audio_wav: 16kHz 16-bit mono WAV bytes
        # 返回识别文本
        ...

# 自定义 TTS —— 只需实现 synthesize()
from openclaw_voice.tts import TTSProvider

class MyTTS(TTSProvider):
    async def synthesize(self, text: str) -> bytes:
        # 返回 WAV bytes
        ...

# 自定义 Bridge —— 只需实现 chat()
from openclaw_voice.bridge import LLMBridge

class MyBridge(LLMBridge):
    async def chat(self, message: str) -> str:
        # 返回 AI 回复文本
        ...

# 自定义 VAD 引擎 —— 只需实现 is_speech()
from openclaw_voice.vad import VADEngine

class MyVAD(VADEngine):
    def is_speech(self, audio_chunk, sample_rate) -> bool:
        # audio_chunk: float32 numpy array
        # 返回 True 表示该帧包含语音
        ...
```

---

## 常见问题

### 录音检测不到语音

1. 确认麦克风工作: `arecord -d 3 -f S16_LE -r 16000 /tmp/test.wav && aplay /tmp/test.wav`
2. 查看设备列表: `openclaw-voice --list-devices`
3. 在 config.yaml 中指定正确的 `audio.input_device`
4. 降低 `vad.energy_threshold` 或切换 `vad.engine`

### ASR/TTS 连接失败

1. 确认服务在运行: `curl http://<ip>:<port>/v1/models`
2. 检查防火墙: `ping <jetson-ip>` 是否通
3. 确认端口开放: `nc -zv <ip> <port>`

### OpenClaw Bridge 失败

1. 确认 openclaw 安装: `openclaw --version`
2. 确认 gateway 运行: `openclaw channels status`
3. 手动测试: `openclaw agent -m "你好" --session-id test --json`

### 延迟太高

1. Bridge 换 `openai-api` 直连 Jetson LLM（省去 OpenClaw Agent 开销）
2. TTS 用 Piper（合成快但音质一般）或 CosyVoice（音质好但稍慢）
3. ASR 用 faster-whisper（GPU 加速，通常 <500ms）
4. 缩短 `vad.silence_duration` 到 `1.0`（更快结束录音）
