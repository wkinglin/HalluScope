#!/usr/bin/env python3
"""
Local model client for direct HuggingFace model inference.

This is a simplified version for backup/reference purposes.
For production use, prefer vLLM for better performance.
"""

import base64
import io
import re
from typing import List, Dict, Optional
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


class LocalClient:
    """Local model inference engine using HuggingFace transformers."""

    def __init__(self, model_path: str):
        print(f"Loading local model from {model_path}...")
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()
        print(f"✓ Local model loaded: {model_path}")

    def generate(
        self,
        system_message: str,
        user_content: str,
        image: Optional[Image.Image] = None,
        max_new_tokens: int = 1000,
        temperature: float = 0.0,
        top_p: float = 0.9
    ) -> str:
        """Generate response from local model."""
        if image is not None:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_content}]}
            ]
        else:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_content}
            ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if image is not None:
            inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        else:
            inputs = self.processor(text=[text], padding=True, return_tensors="pt")

        inputs = inputs.to(self.model.device)

        with torch.no_grad():
            gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        return output_text[0].strip() if output_text else ""
