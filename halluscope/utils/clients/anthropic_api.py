"""Anthropic API client for JDCloud-hosted Claude models.

Uses the Anthropic Messages API format via /anthropic/v1/messages endpoint,
supporting text generation, streaming, system prompts, tool use, cache,
image understanding, and thinking mode.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

from .config import DEFAULT_API_KEY, DEFAULT_BASE_URL

AVAILABLE_MODELS = [
    "Claude-Opus-4.6",
    "Claude-Sonnet-4.6",
]


class AnthropicAPIClient:
    """Client for JDCloud-hosted Claude models using the Anthropic Messages API."""

    def __init__(
        self,
        model: str = "Claude-Sonnet-4.6",
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 50,
        default_max_tokens: int = 1024,
    ):
        self.model = model
        self.max_retries = max_retries
        self.default_max_tokens = default_max_tokens
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")

    def _url(self) -> str:
        return f"{self.base_url}/anthropic/v1/messages"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    # ------------------------------------------------------------------
    # Core chat method
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str | list[dict] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stream: bool = False,
        tools: list[dict] | None = None,
        tool_choice: dict | None = None,
        thinking: dict | None = None,
    ) -> dict[str, Any]:
        """Send messages and return the full response dict.

        Args:
            messages: Anthropic-format messages list.
            system: System prompt — either a plain string or a list of
                    content blocks (supports cache_control).
            max_tokens: Max output tokens.
            temperature: Sampling temperature.
            stream: Whether to use streaming.
            tools: Tool definitions for function calling.
            tool_choice: Tool selection strategy, e.g. {"type": "auto"}.
            thinking: Thinking config. Opus: {"type": "adaptive"}.
                      Sonnet: {"type": "enabled", "budget_tokens": N}.

        Returns:
            Full API response dict (candidates, content, stop_reason, usage, etc.)
            For convenience, use chat_text() to get just the text.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.default_max_tokens,
            "messages": messages,
        }

        if system is not None:
            if isinstance(system, str):
                body["system"] = system
            else:
                body["system"] = system

        if temperature is not None:
            body["temperature"] = temperature
        if stream:
            body["stream"] = True
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        if thinking:
            body["thinking"] = thinking

        url = self._url()
        headers = self._headers()

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                if stream:
                    resp = requests.post(url, headers=headers, json=body, timeout=300, stream=True)
                else:
                    resp = requests.post(url, headers=headers, json=body, timeout=300)
                resp.raise_for_status()

                if stream:
                    return self._parse_stream(resp)
                else:
                    return resp.json()

            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"Anthropic API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in Anthropic API call")

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def chat_text(self, messages: list[dict[str, Any]], **kwargs) -> str:
        """Send messages and return just the assistant text."""
        resp = self.chat(messages, **kwargs)
        return self.extract_text(resp)

    @staticmethod
    def extract_text(response: dict) -> str:
        """Extract concatenated text from an Anthropic response dict."""
        content = response.get("content", [])
        texts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif isinstance(block, str):
                texts.append(block)
        return "\n".join(texts) if texts else ""

    @staticmethod
    def extract_tool_calls(response: dict) -> list[dict]:
        """Extract tool_use blocks from an Anthropic response."""
        content = response.get("content", [])
        return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]

    @staticmethod
    def extract_thinking(response: dict) -> str:
        """Extract thinking text from an Anthropic response."""
        content = response.get("content", [])
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "thinking":
                parts.append(block.get("thinking", ""))
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Streaming parser
    # ------------------------------------------------------------------

    def _parse_stream(self, resp: requests.Response) -> dict:
        """Accumulate SSE chunks into a single response dict."""
        content_blocks: list[dict] = []
        current_block: dict | None = None
        stop_reason = None
        usage = {}

        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            evt_type = event.get("type", "")

            if evt_type == "content_block_start":
                current_block = event.get("content_block", {})
                if current_block.get("type") == "text":
                    current_block.setdefault("text", "")
                content_blocks.append(current_block)

            elif evt_type == "content_block_delta":
                delta = event.get("delta", {})
                if current_block is not None:
                    if delta.get("type") == "text_delta":
                        current_block["text"] = current_block.get("text", "") + delta.get("text", "")
                    elif delta.get("type") == "input_json_delta":
                        current_block.setdefault("input_json", "")
                        current_block["input_json"] += delta.get("partial_json", "")
                    elif delta.get("type") == "thinking_delta":
                        current_block["thinking"] = current_block.get("thinking", "") + delta.get("thinking", "")

            elif evt_type == "content_block_stop":
                if current_block and "input_json" in current_block:
                    try:
                        current_block["input"] = json.loads(current_block.pop("input_json"))
                    except json.JSONDecodeError:
                        pass
                current_block = None

            elif evt_type == "message_delta":
                delta = event.get("delta", {})
                stop_reason = delta.get("stop_reason", stop_reason)
                usage.update(event.get("usage", {}))

            elif evt_type == "message_start":
                msg = event.get("message", {})
                usage.update(msg.get("usage", {}))

        return {
            "content": content_blocks,
            "stop_reason": stop_reason,
            "usage": usage,
        }
