"""
Local LLM client — talks to Ollama running on your machine.

Fully offline. `keep_alive` keeps the model resident between requests so
follow-up questions are fast. Accepts an optional short conversation history
so the model "remembers" earlier turns in the same chat.

Start Ollama and pull the model once (see SETUP_GUIDE.md):
    ollama pull qwen2.5:7b-instruct
"""

from __future__ import annotations

from typing import Dict, List, Optional

import config


class LLMError(RuntimeError):
    pass


def _client():
    import ollama
    return ollama.Client(host=config.OLLAMA_HOST)


def chat(system: str, user: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """system prompt + optional [{'role','content'}...] history + user turn."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user})
    try:
        resp = _client().chat(
            model=config.LLM_MODEL,
            messages=messages,
            keep_alive=config.OLLAMA_KEEP_ALIVE,
            options={"temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX},
        )
        return resp["message"]["content"].strip()
    except Exception as exc:
        raise LLMError(
            f"Could not reach the local LLM ('{config.LLM_MODEL}' via "
            f"{config.OLLAMA_HOST}). Is Ollama running and the model pulled? "
            f"Original error: {exc}"
        ) from exc


def is_available() -> bool:
    try:
        models = _client().list().get("models", [])
        names = [m.get("model", m.get("name", "")) for m in models]
        return any(config.LLM_MODEL.split(":")[0] in n for n in names)
    except Exception:
        return False
