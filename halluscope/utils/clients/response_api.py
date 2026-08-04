"""Gemini API client for JDCloud-hosted Gemini models.

Uses the Gemini-native REST API via /v1/responses endpoint, supporting text
generation, thinking config, safety settings, streaming, and system instructions.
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
    "Gemini 3-Pro-Preview",
    "Gemini-3-Flash-Preview",
]


class GeminiAPIClient:
    """Client for JDCloud-hosted Gemini models using the native Gemini REST API."""

    def __init__(
        self,
        model: str = "Gemini-3-Flash-Preview",
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 50,
    ):
        self.model = model
        self.max_retries = max_retries
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")

    def _build_url(self, stream: bool = False) -> str:
        return f"{self.base_url}/v1/responses"

    def _build_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        safety_threshold: str | None = None,
        stream: bool = False,
    ) -> str:
        """Send messages and return the text response.

        Args:
            messages: List of {"role": "user"/"model", "content": "..."}.
            system_instruction: Optional system prompt text.
            thinking_level: "LOW" or "HIGH" to control reasoning depth.
            safety_threshold: e.g. "BLOCK_NONE", "BLOCK_LOW_AND_ABOVE",
                              "BLOCK_MEDIUM_AND_ABOVE".
            stream: Whether to use streaming endpoint.
        """
        contents = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant":
                role = "model"
            contents.append({
                "role": role,
                "parts": [{"text": msg["content"]}],
            })

        body: dict[str, Any] = {
            "model": self.model,
            "contents": contents,
            "stream": stream,
        }

        if system_instruction:
            body["system_instruction"] = {
                "parts": [{"text": system_instruction}],
            }

        generation_config: dict[str, Any] = {
            "response_modalities": ["TEXT"],
        }
        if thinking_level:
            generation_config["thinkingConfig"] = {
                "thinkingLevel": thinking_level.upper(),
            }
        body["generation_config"] = generation_config

        if safety_threshold:
            body["safety_settings"] = {
                "method": "PROBABILITY",
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": safety_threshold,
            }

        url = self._build_url(stream=stream)
        headers = self._build_headers()

        last_exception = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=120)
                resp.raise_for_status()

                if stream:
                    return self._parse_stream_response(resp)
                else:
                    return self._parse_response(resp.json())

            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    logger.warning(f"Gemini API call failed (attempt {attempt + 1}): {e}, retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception or Exception("Unknown error in Gemini API call")

    def _parse_response(self, data: dict) -> str:
        """Extract text from a non-streaming Gemini response."""
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError(f"No candidates in response: {json.dumps(data)[:500]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [p["text"] for p in parts if "text" in p]
        return "\n".join(texts)

    def _parse_stream_response(self, resp: requests.Response) -> str:
        """Accumulate text chunks from a streaming Gemini response."""
        texts = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                chunk = json.loads(line.lstrip("data: "))
                candidates = chunk.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    for p in parts:
                        if "text" in p:
                            texts.append(p["text"])
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
        return "".join(texts)

    # ── Legacy-compatible convenience methods ──────────────────

    def generate_response(self, prompt: str, max_retries: int = None, **kwargs) -> str:
        """Text-only generation (legacy interface)."""
        return self.chat([{"role": "user", "content": prompt}])

    def generate_response_image(self, image_path: str, prompt: str, **kwargs) -> str:
        """Image + text generation via raw REST call (legacy interface)."""
        import base64
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        ext = os.path.splitext(image_path)[1].lower()
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png', '.webp': 'image/webp'}.get(ext, 'image/jpeg')

        contents = [{"role": "user", "parts": [
            {"inlineData": {"mimeType": mime, "data": img_b64}},
            {"text": prompt},
        ]}]
        body = {
            "model": self.model,
            "contents": contents,
            "stream": False,
            "generation_config": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
        }

        last_exc = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    self._build_url(), headers=self._build_headers(),
                    json=body, timeout=300)
                resp.raise_for_status()
                return self._parse_response(resp.json())
            except Exception as e:
                last_exc = e
                if attempt < self.max_retries - 1:
                    delay = min(2.0 * (1.5 ** attempt) + random.uniform(0, 2), 60)
                    time.sleep(delay)
                else:
                    raise
        raise last_exc
