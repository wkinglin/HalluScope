"""Unified chat API client for multi-turn completions via OpenAI-compatible endpoints."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import random
import logging
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

from .config import DEFAULT_API_KEY, DEFAULT_BASE_URL as _BASE

_CHAT_DEFAULT_URL = (_BASE.rstrip("/") + "/v1") if _BASE and not _BASE.rstrip("/").endswith("/v1") else _BASE

AVAILABLE_MODELS = [
    # gpt series
    "GPT-5.5",
    "GPT 5.2",
    # "gpt-5",
    "GPT-4.1",
    "GPT-4o-0806",

    # DS series
    "DeepSeek-V4-Pro",
    "DeepSeek-V4-Flash",
    # "deepseek-v3-1-250821",
    # "DeepSeek-V3.2",
    # "DeepSeek-V3.2-Exp",

    # GLM series
    "GLM-5.1",
    # "GLM-5",
    # "GLM-4.7",
    # "GLM-4.6V",
    # "GLM-4.5",

    # JoyAI series
    # "JoyAI-750B",
    "JoyAI-LLM-Flash",
    # "JoyAI-81B-pro",

    # MiniMax series
    "MiniMax-M2.7",
    # "MiniMax-M2.5",

    # Qwen series
    # "Qwen3.5-122B-A10B",
    # "Qwen3.5-397B-A17B",
    "Qwen3-235B-A22B",

    # Kimi series
    "Kimi-K2.5",
    # "Kimi-K2",
    # "Kimi-K2-turbo",
    # "kimi-k2-250905",
    # "Kimi-K2-0905-jcloud",

    # Doubao series
    "Doubao-Seed-2.0-pro",
    # "Doubao-Seed-2.0-lite",
    # "Doubao-Seed-1.8",
    # "doubao-seed-1.6-250615",
]


class ChatAPIClient:
    """Multi-turn chat client wrapping OpenAI-compatible API.

    Supports multiple base_urls for round-robin load balancing.
    Pass a comma-separated string or list for base_url to enable.
    """

    def __init__(
        self,
        model: str = "GPT-5.5",
        api_key: str | None = None,
        base_url: str | list[str] | None = None,
        max_retries: int = 50,
        default_max_tokens: int = 1024,
    ):
        self.model = model
        self.max_retries = max_retries
        self.default_max_tokens = default_max_tokens

        resolved_key = api_key or DEFAULT_API_KEY
        resolved_urls = base_url or _CHAT_DEFAULT_URL

        if isinstance(resolved_urls, str) and "," in resolved_urls:
            resolved_urls = [u.strip() for u in resolved_urls.split(",")]

        if isinstance(resolved_urls, list):
            self._clients = [
                OpenAI(api_key=resolved_key, base_url=u) for u in resolved_urls
            ]
        else:
            self._clients = [OpenAI(api_key=resolved_key, base_url=resolved_urls)]

        self._rr_counter = 0

    def _get_client(self) -> OpenAI:
        client = self._clients[self._rr_counter % len(self._clients)]
        self._rr_counter += 1
        return client

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
    ) -> str:
        """Send multi-turn messages, return assistant response text."""
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
        }
        if temperature is not None:
            create_kwargs["temperature"] = temperature
        if extra_body is not None:
            create_kwargs["extra_body"] = extra_body

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                client = self._get_client()
                response = client.chat.completions.create(**create_kwargs)
                return response.choices[0].message.content or ""
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in API call")

    def chat_with_image(
        self,
        messages: list[dict],
        image_path: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send messages with an image, return assistant response text.

        Converts messages containing {"type": "image"} placeholders into
        OpenAI vision format with base64-encoded image_url.
        """
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        ext = os.path.splitext(image_path)[1].lower()
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png', '.webp': 'image/webp'}.get(ext, 'image/jpeg')
        data_url = f"data:{mime};base64,{img_b64}"

        oai_messages = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                oai_messages.append({"role": role, "content": content})
            elif isinstance(content, list):
                parts = []
                for item in content:
                    if item.get("type") == "text":
                        parts.append({"type": "text", "text": item["text"]})
                    elif item.get("type") == "image":
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": data_url}
                        })
                oai_messages.append({"role": role, "content": parts})

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": oai_messages,
            "max_tokens": max_tokens or self.default_max_tokens,
        }
        if temperature is not None:
            create_kwargs["temperature"] = temperature

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                client = self._get_client()
                response = client.chat.completions.create(**create_kwargs)
                return response.choices[0].message.content or ""
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in API call")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send messages and return parsed JSON dict."""
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
            "response_format": {"type": "json_object"},
        }
        if temperature is not None:
            create_kwargs["temperature"] = temperature

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                client = self._get_client()
                response = client.chat.completions.create(**create_kwargs)
                text = response.choices[0].message.content or ""
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, ValueError):
                    result = parse_json_response(text)
                    if result is not None:
                        return result
                    raise ValueError(f"Cannot parse JSON from response: {text[:200]}")
            except ValueError:
                raise
            except Exception as e:
                err_str = str(e)
                if "must contain the word" in err_str and "json" in err_str:
                    return self._chat_json_fallback(messages, temperature, max_tokens)
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in API call")

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict = "auto",
    ) -> Any:
        """Send messages with tool definitions, return ChatCompletion response."""
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if temperature is not None:
            create_kwargs["temperature"] = temperature

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                client = self._get_client()
                return client.chat.completions.create(**create_kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in API call")

    def _chat_json_fallback(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Fallback: plain chat call + parse_json_response when json_object mode is rejected."""
        text = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            result = parse_json_response(text)
            if result is not None:
                return result
            raise ValueError(f"Cannot parse JSON from response: {text[:200]}")


def parse_json_response(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from free-form text.

    Tries in order:
    1. Direct json.loads on the full text
    2. JSON inside ```json ... ``` or ``` ... ``` code blocks
    3. First top-level { ... } brace-matched substring

    Returns the parsed dict, or None if no valid JSON object is found.
    """
    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Code blocks
    for block_match in re.finditer(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL):
        try:
            parsed = json.loads(block_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # 3. Brace matching
    i = 0
    while i < len(text):
        if text[i] != '{':
            i += 1
            continue
        depth = 0
        for j in range(i, len(text)):
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[i:j+1])
                        if isinstance(parsed, dict):
                            return parsed
                    except (json.JSONDecodeError, ValueError):
                        pass
                    i = j + 1
                    break
        else:
            i += 1

    return None
