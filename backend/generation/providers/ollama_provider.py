"""
OllamaProvider — wraps the existing llm_client so the rest of the codebase
can treat local Qwen exactly like any cloud provider.
"""

from __future__ import annotations

from typing import List, Optional

from generation import llm_client
from generation.providers.base import BaseProvider


class OllamaProvider(BaseProvider):
    name = "ollama"

    def generate_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        # Ollama/Qwen text-only; image_paths silently ignored
        return llm_client.chat(system, user, history=history)

    def validate_api_key(self, key: str) -> bool:
        return True  # local; no key needed

    def is_available(self) -> bool:
        return llm_client.is_available()

    def supports_streaming(self) -> bool:
        return False
