#!/usr/bin/env python3
"""
Unified Inference Engine - Supports both local HuggingFace and vLLM inference.
"""

import base64
import os
import time
from typing import List, Dict
from PIL import Image


def create_engine(model_path: str = None, vllm_url: str = None, model_name: str = None):
    """Create inference engine based on available parameters."""
    if vllm_url:
        return VLLMInferenceEngine(vllm_url=vllm_url, model_name=model_name or model_path or "")
    return LocalInferenceEngine(model_path)


class LocalInferenceEngine:
    """HuggingFace local model inference engine"""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig

        self.model_path = model_path
        print(f"Loading model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model_type = getattr(config, "model_type", "")
        self.supports_system_message = model_type not in ("llava", "llava_next")

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        self.max_new_tokens = int(os.getenv("MITIGATION_MAX_NEW_TOKENS", "2048"))
        self.model.eval()
        print(f"Model loaded successfully (model_type={model_type}, supports_system_msg={self.supports_system_message})")

    def _merge_system_into_user(self, messages: List[Dict]) -> List[Dict]:
        """Merge system messages into the first user message for models that don't support system role."""
        system_texts = []
        other_msgs = []
        for msg in messages:
            if msg["role"] == "system":
                content = msg["content"]
                if isinstance(content, str):
                    system_texts.append(content)
                elif isinstance(content, list):
                    for item in content:
                        if item.get("type") == "text":
                            system_texts.append(item["text"])
            else:
                other_msgs.append(msg)

        if not system_texts or not other_msgs:
            return other_msgs or messages

        merged = []
        system_prefix = "\n".join(system_texts)
        first_user_done = False
        for msg in other_msgs:
            if msg["role"] == "user" and not first_user_done:
                first_user_done = True
                content = msg["content"]
                if isinstance(content, str):
                    merged.append({"role": "user", "content": system_prefix + "\n\n" + content})
                elif isinstance(content, list):
                    new_content = list(content)
                    for i, item in enumerate(new_content):
                        if item.get("type") == "text":
                            new_content[i] = {"type": "text", "text": system_prefix + "\n\n" + item["text"]}
                            break
                    else:
                        new_content.insert(0, {"type": "text", "text": system_prefix})
                    merged.append({"role": "user", "content": new_content})
            else:
                merged.append(msg)
        return merged

    def infer_batch(self, messages: List[List[Dict]], images: List[Image.Image]) -> List[str]:
        import torch
        if not messages or not images:
            return [""] * len(messages)

        if not self.supports_system_message:
            messages = [self._merge_system_into_user(msg) for msg in messages]

        texts = []
        for msg in messages:
            text = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            texts.append(text)

        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )

        outputs = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return [t.strip() for t in self.processor.batch_decode(outputs, skip_special_tokens=True)]


class VLLMInferenceEngine:
    """vLLM OpenAI-compatible API inference engine"""

    def __init__(self, vllm_url: str = "http://127.0.0.1:8000/v1", model_name: str = "", max_workers: int = 8):
        import os
        for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
            os.environ.pop(key, None)
        os.environ['NO_PROXY'] = '*'
        os.environ['no_proxy'] = '*'

        from openai import OpenAI
        self.client = OpenAI(base_url=vllm_url, api_key="dummy", timeout=120.0)
        self.model_name = model_name
        self.max_workers = max_workers
        self.max_new_tokens = int(os.getenv("MITIGATION_MAX_NEW_TOKENS", "2048"))
        models = self.client.models.list()
        if models.data:
            self.model_name = models.data[0].id
        print(f"VLLMInferenceEngine connected: {vllm_url}, model={self.model_name}")

    def _image_to_data_url(self, image: Image.Image) -> str:
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"

    def _convert_messages(self, messages: List[Dict], image: Image.Image) -> List[Dict]:
        """Convert HF-style messages to OpenAI-style with base64 image."""
        result = []
        data_url = self._image_to_data_url(image)

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if isinstance(content, str):
                result.append({"role": role, "content": content})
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
                result.append({"role": role, "content": parts})
        return result

    def _infer_single(self, msg: List[Dict], img: Image.Image, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                oai_msgs = self._convert_messages(msg, img)
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=oai_msgs,
                    max_tokens=self.max_new_tokens,
                    temperature=0.0,
                )
                content = resp.choices[0].message.content if resp.choices else None
                return (content or "").strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"vLLM inference failed after {max_retries} retries: {e}")
                    return ""

    def infer_batch(self, messages: List[List[Dict]], images: List[Image.Image]) -> List[str]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n = min(len(messages), len(images))
        if n == 0:
            return [""] * len(messages)

        results = [""] * n

        def _worker(idx):
            return idx, self._infer_single(messages[idx], images[idx])

        try:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, n)) as executor:
                futures = {executor.submit(_worker, i): i for i in range(n)}
                for f in as_completed(futures):
                    try:
                        idx, text = f.result()
                        results[idx] = text
                    except Exception as e:
                        idx = futures[f]
                        print(f"Future error (idx={idx}): {e}")
                        results[idx] = ""
        except Exception as e:
            print(f"ThreadPool error: {e}")

        if len(results) < len(messages):
            results.extend([""] * (len(messages) - len(results)))

        return results
