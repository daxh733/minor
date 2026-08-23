"""
Stub providers for OpenAI, Anthropic (Claude), and Groq.

Each validates its key with a minimal API call and delegates generation to
the respective SDK.  All three follow the same pattern as GeminiProvider.
"""

from __future__ import annotations

from typing import List, Optional

import config
from generation.providers.base import BaseProvider


# ------------------------------------------------------------------ helpers

def _get_key(user_id: Optional[str], provider: str) -> str:
    if not user_id:
        raise ValueError(f"{provider} requires an API key.")
    import keystore
    key = keystore.get_key(user_id, provider)
    if not key:
        raise ValueError(f"No {provider} API key found for this account.")
    return key


# ------------------------------------------------------------------ OpenAI

class OpenAIProvider(BaseProvider):
    name = "openai"

    def generate_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        from openai import OpenAI  # type: ignore
        key = _get_key(user_id, "openai")
        client = OpenAI(api_key=key, timeout=config.CLOUD_TIMEOUT)
        messages = [{"role": "system", "content": system}]
        for t in history or []:
            messages.append({"role": t["role"], "content": t["content"]})
        messages.append({"role": "user", "content": user})
        resp = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=messages,
            temperature=config.CLOUD_TEMPERATURE,
            max_tokens=config.CLOUD_MAX_TOKENS,
        )
        return resp.choices[0].message.content or ""

    def validate_api_key(self, key: str) -> bool:
        try:
            from openai import OpenAI  # type: ignore
            OpenAI(api_key=key, timeout=10).models.list()
            return True
        except Exception:
            return False

    def supports_streaming(self) -> bool:
        return True

    def supports_function_calling(self) -> bool:
        return True


# ------------------------------------------------------------------ Anthropic

class ClaudeProvider(BaseProvider):
    name = "claude"

    def generate_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        import anthropic  # type: ignore
        key = _get_key(user_id, "claude")
        client = anthropic.Anthropic(api_key=key, timeout=config.CLOUD_TIMEOUT)
        messages = []
        for t in history or []:
            messages.append({"role": t["role"], "content": t["content"]})
        messages.append({"role": "user", "content": user})
        resp = client.messages.create(
            model=config.CLAUDE_MODEL,
            system=system,
            messages=messages,
            temperature=config.CLOUD_TEMPERATURE,
            max_tokens=config.CLOUD_MAX_TOKENS,
        )
        return resp.content[0].text if resp.content else ""

    def validate_api_key(self, key: str) -> bool:
        try:
            import anthropic  # type: ignore
            anthropic.Anthropic(api_key=key, timeout=10).models.list()
            return True
        except Exception:
            return False

    def supports_streaming(self) -> bool:
        return True

    def supports_function_calling(self) -> bool:
        return True


# ------------------------------------------------------------------ Groq

class GroqProvider(BaseProvider):
    name = "groq"

    def generate_answer(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        from groq import Groq  # type: ignore
        key = _get_key(user_id, "groq")
        client = Groq(api_key=key, timeout=config.CLOUD_TIMEOUT)
        messages = [{"role": "system", "content": system}]
        for t in history or []:
            messages.append({"role": t["role"], "content": t["content"]})
        messages.append({"role": "user", "content": user})
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            temperature=config.CLOUD_TEMPERATURE,
            max_tokens=config.CLOUD_MAX_TOKENS,
        )
        return resp.choices[0].message.content or ""

    def validate_api_key(self, key: str) -> bool:
        try:
            from groq import Groq  # type: ignore
            Groq(api_key=key, timeout=10).models.list()
            return True
        except Exception:
            return False

    def supports_streaming(self) -> bool:
        return True
