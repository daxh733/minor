"""
Router — chooses a provider, runs generation, and fails over to local Ollama
when a cloud provider errors out (network, bad key, quota, etc.).

The router is the single seam that generation/answer.py calls into.  The
retrieval pipeline is completely untouched by anything here.
"""

from __future__ import annotations

from typing import List, Optional

import config
from generation import llm_client
from generation.providers.registry import registry


class Router:
    def get_provider(self, name: Optional[str] = None):
        return registry.get(name or config.DEFAULT_PROVIDER)

    def generate(
        self,
        system: str,
        user: str,
        history: Optional[List[dict]] = None,
        provider: Optional[str] = None,
        user_id: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        name = provider or config.DEFAULT_PROVIDER
        prov = registry.get(name)

        try:
            if name == "ollama":
                return prov.generate_answer(system, user, history=history)
            return prov.generate_answer(
                system, user, history=history,
                user_id=user_id, image_paths=image_paths,
            )
        except Exception as exc:
            if name != "ollama" and config.PROVIDER_FAILOVER_TO_LOCAL:
                try:
                    return registry.get("ollama").generate_answer(system, user, history=history)
                except Exception as local_exc:
                    raise llm_client.LLMError(
                        f"{name} failed ({exc}); local fallback also failed ({local_exc})."
                    ) from local_exc
            raise llm_client.LLMError(f"{name} generation failed: {exc}") from exc


router = Router()
