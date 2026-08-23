"""Abstract base class every LLM provider must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, List, Optional


class BaseProvider(ABC):
    name: str  # registry key, e.g. "gemini"

    @abstractmethod
    def generate_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        """Return a complete answer string."""

    def stream_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> Iterator[str]:
        """Yield answer tokens. Default: single chunk from generate_answer."""
        yield self.generate_answer(system, user, history, user_id=user_id,
                                   image_paths=image_paths)

    @abstractmethod
    def validate_api_key(self, key: str) -> bool:
        """Return True if the key is accepted by the provider."""

    def get_model_list(self) -> List[str]:
        return []

    def supports_images(self) -> bool:
        return False

    def supports_streaming(self) -> bool:
        return False

    def supports_function_calling(self) -> bool:
        return False

    def is_available(self) -> bool:
        """Return True if the provider can serve requests right now."""
        return True
