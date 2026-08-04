"""
Backward-compatible aliases for Gemini clients.

All Gemini functionality now lives in response_api.py (GeminiAPIClient).
These thin wrappers keep existing imports working during migration.
"""

from .response_api import GeminiAPIClient


class Gemini3ProClient(GeminiAPIClient):
    def __init__(self, **kwargs):
        super().__init__(model="Gemini 3-Pro-Preview", **kwargs)


class Gemini3FlashClient(GeminiAPIClient):
    def __init__(self, **kwargs):
        super().__init__(model="Gemini-3-Flash-Preview", **kwargs)


class Gemini25FlashClient(GeminiAPIClient):
    def __init__(self, **kwargs):
        super().__init__(model="Gemini-2.5-Flash", **kwargs)


GeminiBaseClient = GeminiAPIClient
