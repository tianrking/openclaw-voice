"""
LLM 桥接层 —— 文本输入 → AI 回复

两种模式:

1. openclaw-cli:
   走 OpenClaw Agent 完整管线。优点是复用 OpenClaw 的工具调用、
   会话持久化、多 Agent 路由等能力。

2. openai-api:
   直连 OpenAI 兼容 LLM API（如 Jetson Thor 上的 vLLM / TGI /
   llama.cpp server）。延迟最低，适合纯对话场景。
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod

import httpx

from .config import BridgeConfig


class LLMBridge(ABC):
    """LLM 桥接抽象基类"""

    @abstractmethod
    async def chat(self, message: str) -> str:
        """
        发送一条消息，返回 AI 回复文本。

        Args:
            message: 用户输入文本

        Returns:
            AI 回复文本
        """


class OpenClawCLIBridge(LLMBridge):
    """
    通过 `openclaw agent` CLI 命令与 OpenClaw 交互。

    完整复用 OpenClaw 的 Agent 基础设施:
      - 工具调用 (发消息、查日历、控制设备等)
      - 会话持久化 (session-id 相同则上下文连续)
      - 多 Agent 路由
      - 自定义 thinking 级别

    配置示例:
        bridge:
          provider: openclaw-cli
          session_id: "voice-linux"
          thinking: "low"
    """

    def __init__(self, config: BridgeConfig):
        self.bin = config.openclaw_bin
        self.session_id = config.session_id
        self.thinking = config.thinking
        self.timeout = config.timeout

    async def chat(self, message: str) -> str:
        cmd = [
            self.bin,
            "agent",
            "--message", message,
            "--session-id", self.session_id,
            "--thinking", self.thinking,
            "--json",
        ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=self.timeout
        )

        if proc.returncode != 0:
            err = stderr.decode().strip() if stderr else "unknown"
            raise RuntimeError(f"openclaw agent 失败 (rc={proc.returncode}): {err}")

        raw = stdout.decode().strip()
        if not raw:
            raise RuntimeError("openclaw agent 返回空结果")

        result = json.loads(raw)

        # 从 JSON 提取回复文本
        # 实际格式: {"result": {"payloads": [{"text": "..."}]}}
        inner = result.get("result", result)  # 兼容有无 result 外层
        payloads = inner.get("payloads", [])
        texts = [
            p["text"]
            for p in payloads
            if p.get("text") and not p.get("isError")
        ]
        if texts:
            return " ".join(texts)

        # 兜底: 直接取 .text
        return inner.get("text", "")


class OpenAICompatibleBridge(LLMBridge):
    """
    直连 OpenAI 兼容 LLM API。

    适合 Jetson Thor 上的本地大模型:
      - vLLM
      - TGI (Text Generation Inference)
      - llama.cpp server (--server)
      - Ollama (/v1/chat/completions)

    配置示例:
        bridge:
          provider: openai-api
          api_base: "http://192.168.1.100:8002"
          model: "llama-3-70b"
          system_prompt: "你是一个有用的语音助手。"
    """

    def __init__(self, config: BridgeConfig):
        self.url = f"{config.api_base.rstrip('/')}/v1/chat/completions"
        self.api_key = config.api_key
        self.model = config.model
        self.system_prompt = config.system_prompt
        self.timeout = config.timeout
        self._history: list[dict[str, str]] = []

    async def chat(self, message: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._history.append({"role": "user", "content": message})

        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        # 保留最近 20 轮，防止上下文过长
        messages.extend(self._history[-20:])

        payload = {"model": self.model, "messages": messages}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()

        reply = result["choices"][0]["message"]["content"]
        self._history.append({"role": "assistant", "content": reply})
        return reply


# ── 工厂函数 ────────────────────────────────────────────────


def create_bridge(config: BridgeConfig) -> LLMBridge:
    """根据配置创建 LLM Bridge 实例"""
    providers = {
        "openclaw-cli": OpenClawCLIBridge,
        "openai-api": OpenAICompatibleBridge,
    }
    cls = providers.get(config.provider)
    if cls is None:
        raise ValueError(
            f"未知 bridge provider: {config.provider!r}，"
            f"可选: {', '.join(providers)}"
        )
    return cls(config)
