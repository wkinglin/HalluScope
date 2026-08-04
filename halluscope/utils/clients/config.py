"""
Shared configuration for API clients.

Resolve order:
  1. Explicit constructor arguments
  2. Environment variables (API_KEY, BASE_URL)
  3. configs/api.yaml
"""

import os
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "api.yaml"


def _load_yaml_config() -> dict:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            data = yaml.safe_load(f) or {}
        return data.get("api", {})
    return {}


_yaml = _load_yaml_config()

DEFAULT_API_KEY = os.getenv("API_KEY", _yaml.get("api_key", ""))
DEFAULT_BASE_URL = os.getenv("BASE_URL", _yaml.get("base_url", ""))
