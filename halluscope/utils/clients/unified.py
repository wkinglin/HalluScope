#!/usr/bin/env python3
"""
Unified model client wrapper supporting multiple backends.

Supports:
1. API mode: Gemini 3 Pro/Flash, Gemini 2.5
2. vLLM mode: Local models via vLLM server (with auto-start)
3. Local mode: Direct HuggingFace model inference (no server needed)
"""

import base64
from pathlib import Path
from typing import Optional
from PIL import Image

from .response_api import GeminiAPIClient
from .vllm import VLLMClient
from .local import LocalClient


class ModelClient:
    """
    Unified model client wrapper supporting API / vLLM / Local modes.

    Usage:
        # API mode (Gemini)
        client = ModelClient(model_name="gemini-3-pro")
        response = client.generate("Describe this image", image_path="test.jpg")

        # vLLM mode (connect to existing server)
        client = ModelClient(model_type="vllm", model_name="model-name", vllm_url="http://localhost:8000/v1")

        # vLLM mode (auto-start server)
        client = ModelClient(model_type="vllm", model_name="/path/to/model", auto_start_vllm=True)

        # Local mode (direct HuggingFace inference, no server)
        client = ModelClient(model_type="local", local_model_path="/path/to/model")
    """

    def __init__(
        self,
        model_type: str = "api",
        model_name: str = "gemini-3-pro",
        local_model_path: Optional[str] = None,
        vllm_url: Optional[str] = None,
        auto_start_vllm: bool = False,
        vllm_port: int = None,
        tensor_parallel_size: int = 1,
    ):
        self.model_type = model_type
        self.model_name = model_name
        self.client = None

        if model_type == "local":
            # Direct HuggingFace inference
            model_path = local_model_path or model_name
            self.client = LocalClient(model_path)
            self.display_name = Path(model_path).name
            self.model_name = model_path
            print(f"✓ Initialized local model: {self.display_name}")

        elif model_type == "vllm":
            self.client = VLLMClient(
                model=model_name,
                base_url=vllm_url,
                auto_start=auto_start_vllm,
                port=vllm_port,
                tensor_parallel_size=tensor_parallel_size,
            )
            self.display_name = self.client.display_name
            if auto_start_vllm:
                print(f"✓ vLLM client initialized with auto-start: {self.display_name}")
            else:
                print(f"✓ Connected to vLLM: {vllm_url} (model: {model_name})")

        else:
            # API mode (Gemini)
            model_lower = model_name.lower()
            MODEL_MAP = {
                "3-pro": "Gemini 3-Pro-Preview",
                "3pro": "Gemini 3-Pro-Preview",
                "3-flash": "Gemini-3-Flash-Preview",
                "3flash": "Gemini-3-Flash-Preview",
                "2.5": "Gemini-2.5-Flash",
                "25": "Gemini-2.5-Flash",
            }
            resolved = "Gemini 3-Pro-Preview"
            for key, val in MODEL_MAP.items():
                if key in model_lower:
                    resolved = val
                    break
            self.client = GeminiAPIClient(model=resolved)
            self.display_name = resolved
            print(f"✓ Initialized API client: {self.display_name}")

    def generate_image_openai(self, prompt: str, image_path: str) -> str:
        """Generate response for image using OpenAI format (for vLLM)."""
        with open(image_path, "rb") as img_file:
            image_base64 = base64.b64encode(img_file.read()).decode('utf-8')

        response_obj = self.client.chat.completions.create(
            model=self.client.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
                    ]
                }
            ],
            max_tokens=2048,
            temperature=0.0
        )
        return response_obj.choices[0].message.content

    def generate_text_openai(self, prompt: str) -> str:
        """Generate text response using OpenAI format (for vLLM)."""
        response_obj = self.client.chat.completions.create(
            model=self.client.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.0
        )
        return response_obj.choices[0].message.content

    def generate(self, prompt: str, image_path: Optional[str] = None) -> str:
        """Generate response (unified interface)."""
        try:
            if self.model_type == "local":
                # Direct HuggingFace inference
                image = None
                if image_path:
                    image = Image.open(image_path).convert("RGB")
                response = self.client.generate(
                    system_message="",
                    user_content=prompt,
                    image=image
                )

            elif self.model_type == "vllm":
                # vLLM server (OpenAI-compatible)
                if image_path:
                    response = self.generate_image_openai(prompt, image_path)
                else:
                    response = self.generate_text_openai(prompt)

            else:
                # API mode (Gemini)
                if image_path:
                    response = self.client.generate_response_image(image_path, prompt)
                else:
                    response = self.client.generate_response(prompt)

            return response.strip() if response else ""

        except Exception as e:
            print(f"⚠ Generation failed: {e}")
            return ""

    def generate_batch(self, prompts: list, image_paths: Optional[list] = None) -> list:
        """Batch generate responses."""
        if image_paths is None:
            image_paths = [None] * len(prompts)

        if len(prompts) != len(image_paths):
            raise ValueError(f"prompts and image_paths length mismatch: {len(prompts)} vs {len(image_paths)}")

        results = []
        for prompt, img_path in zip(prompts, image_paths):
            response = self.generate(prompt, img_path)
            results.append(response)

        return results

    @property
    def supports_parallel(self) -> bool:
        """Whether parallel processing is supported."""
        # Local mode doesn't support parallel well due to GPU memory
        return self.model_type != "local"

    def stop_server(self):
        """Stop vLLM server if auto-started."""
        if self.model_type == "vllm" and hasattr(self.client, 'stop_server'):
            self.client.stop_server()

    def __repr__(self):
        return f"<ModelClient: {self.display_name}>"
