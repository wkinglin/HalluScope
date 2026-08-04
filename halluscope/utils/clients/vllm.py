#!/usr/bin/env python3
"""
vLLM client with automatic server management via tmux.

Supports:
1. Connecting to existing vLLM servers
2. Auto-starting vLLM servers in a tmux session (visible output)
"""

import time
import subprocess
import requests
from typing import Dict, Optional
from openai import OpenAI

TMUX_SESSION = "vllm"
CONDA_ENV = "rl"


class VLLMServerManager:
    """Manages vLLM server lifecycle via tmux session."""

    _instances: Dict[str, 'VLLMServerManager'] = {}
    _port_counter: int = 8000

    @classmethod
    def get_or_start(cls, model_path: str, port: int = None, tensor_parallel_size: int = 1) -> 'VLLMServerManager':
        if model_path in cls._instances:
            return cls._instances[model_path]

        if port is None:
            port = cls._port_counter
            cls._port_counter += 1

        manager = cls(model_path, port, tensor_parallel_size)
        manager.start()
        cls._instances[model_path] = manager
        return manager

    @classmethod
    def cleanup_all(cls):
        for manager in cls._instances.values():
            manager.stop()
        cls._instances.clear()

    def __init__(self, model_path: str, port: int = 8000, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 8192):
        self.model_path = model_path
        self.port = port
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.base_url = f"http://localhost:{port}/v1"

    def _tmux_session_exists(self) -> bool:
        result = subprocess.run(
            ["tmux", "has-session", "-t", TMUX_SESSION],
            capture_output=True
        )
        return result.returncode == 0

    def start(self, timeout: int = 600):
        if self.is_running():
            print(f"✓ vLLM server already running on port {self.port}")
            return

        vllm_cmd = (
            f"vllm serve {self.model_path}"
            f" --port {self.port}"
            f" --api-key token-vllm"
            f" --tensor-parallel-size {self.tensor_parallel_size}"
            f" --gpu-memory-utilization {self.gpu_memory_utilization}"
            f" --max-model-len {self.max_model_len}"
        )
        shell_cmd = f"conda activate {CONDA_ENV} && {vllm_cmd}"

        if self._tmux_session_exists():
            subprocess.run(
                ["tmux", "send-keys", "-t", TMUX_SESSION, f"C-c", ""],
                capture_output=True
            )
            time.sleep(1)
            subprocess.run(
                ["tmux", "send-keys", "-t", TMUX_SESSION, shell_cmd, "Enter"],
                capture_output=True
            )
        else:
            subprocess.run(
                ["tmux", "new-session", "-d", "-s", TMUX_SESSION, "-e",
                 f"CONDA_DEFAULT_ENV={CONDA_ENV}"],
                capture_output=True
            )
            time.sleep(1)
            subprocess.run(
                ["tmux", "send-keys", "-t", TMUX_SESSION, shell_cmd, "Enter"],
                capture_output=True
            )

        print(f"Starting vLLM in tmux session '{TMUX_SESSION}' (conda env: {CONDA_ENV})")
        print(f"  Model: {self.model_path}")
        print(f"  Port: {self.port}")
        print(f"  View logs: tmux attach -t {TMUX_SESSION}")
        self._wait_for_ready(timeout)

    def _wait_for_ready(self, timeout: int = 600):
        start_time = time.time()
        health_url = f"http://localhost:{self.port}/health"

        while time.time() - start_time < timeout:
            try:
                response = requests.get(health_url, timeout=5, proxies={"http": None, "https": None})
                if response.status_code == 200:
                    elapsed = int(time.time() - start_time)
                    print(f"✓ vLLM server ready on port {self.port} ({elapsed}s)")
                    return
            except requests.exceptions.RequestException:
                pass

            elapsed = int(time.time() - start_time)
            if elapsed > 0 and elapsed % 30 == 0:
                print(f"  Waiting for vLLM server... ({elapsed}s)")

            time.sleep(3)

        raise TimeoutError(f"vLLM server failed to start within {timeout}s. Check: tmux attach -t {TMUX_SESSION}")

    def is_running(self) -> bool:
        try:
            response = requests.get(f"http://localhost:{self.port}/health", timeout=2, proxies={"http": None, "https": None})
            return response.status_code == 200
        except:
            return False

    def stop(self):
        if self._tmux_session_exists():
            print(f"Stopping vLLM in tmux session '{TMUX_SESSION}'...")
            subprocess.run(
                ["tmux", "send-keys", "-t", TMUX_SESSION, "C-c", ""],
                capture_output=True
            )


class VLLMClient(OpenAI):
    """
    vLLM client with optional auto-start capability.

    Usage:
        client = VLLMClient(model="/path/to/model", base_url="http://localhost:8000/v1")
        client = VLLMClient(model="/path/to/model", auto_start=True)
    """

    def __init__(
        self,
        model: str,
        api_key: str = "token-vllm",
        base_url: str = None,
        auto_start: bool = False,
        port: int = None,
        tensor_parallel_size: int = 1,
        **kwargs
    ):
        self.model_name = model
        self.manager: Optional[VLLMServerManager] = None

        if auto_start:
            self.manager = VLLMServerManager.get_or_start(model, port, tensor_parallel_size)
            base_url = self.manager.base_url
        elif base_url is None:
            base_url = "http://localhost:8000/v1"

        self.display_name = f"vLLM-{model.split('/')[-1]}"

        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

    def stop_server(self):
        if self.manager:
            self.manager.stop()


if __name__ == "__main__":
    client = VLLMClient(model="Qwen/Qwen3-VL-8B-Instruct", auto_start=True)
    response = client.chat.completions.create(
        model=client.model_name,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"}
        ],
        max_tokens=50,
        temperature=0.7,
    )
    print(response.choices[0].message.content)
