"""
The RAG chain: retrieved hits -> grounded answer + numbered citations.

Now session-aware: an optional conversation `history` is passed to the LLM so
follow-up questions keep context (e.g. "and what about the second point?").
"""

from __future__ import annotations

import re

from typing import Any, Dict, List, Optional

import config
from generation import llm_client, prompt_templates


def _citation(index: int, hit: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "index": index,
        "id": hit.get("id"),
        "file": hit.get("file"),
        "modality": hit.get("modality"),
        "source_type": hit.get("source_type"),
        "page": hit.get("page"),
        "start": hit.get("start"),
        "end": hit.get("end"),
        "timestamp": hit.get("timestamp"),
        "snippet": hit.get("snippet"),
        "media_url": hit.get("media_url"),
        "score": hit.get("score"),
    }

_STYLE_ONLY_RE = re.compile(
    r"^\s*(table|json|markdown|bullet|bullets|list|format|tabular)\b",
    re.IGNORECASE,
)

def _sanitize_history(history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    cleaned: List[Dict[str, str]] = []
    for turn in history or []:
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        low = content.lower()
        if _STYLE_ONLY_RE.match(content) or (
            "format" in low and len(low.split()) <= 8
        ):
            continue
        cleaned.append({"role": turn.get("role", "user"), "content": content})
    return cleaned[-2 * config.HISTORY_TURNS:]

def _trim_history(history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    return _sanitize_history(history)


def answer_query(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Generate a grounded answer from retrieved hits (+ optional history)."""
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's "
                      "library. Try adding files to this chat, widening the "
                      "source filter, or rephrasing.",
            "citations": [],
            "used_llm": False,
        }

    system = prompt_templates.SYSTEM_PROMPT
    user = prompt_templates.build_user_prompt(query, hits)
    trimmed = _trim_history(history)

    try:
        text = llm_client.chat(system, user, history=trimmed)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    return {"answer": text, "citations": citations, "used_llm": used_llm}


def extract_entities(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Extract structured entities from retrieved hits."""
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's library.",
            "citations": [],
            "used_llm": False,
        }

    system = prompt_templates.ENTITY_EXTRACTION_PROMPT
    user = (
        f"{prompt_templates.build_context(hits)}\n\n"
        f"Question: {query}\n\n"
        "Extract the requested entities from the sources. "
        "Return normal readable text unless JSON is explicitly requested."
    )
    trimmed = _trim_history(history)

    try:
        text = llm_client.chat(system, user, history=trimmed)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    return {"answer": text, "citations": citations, "used_llm": used_llm}


def summarize_document(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Generate a concise summary from retrieved hits."""
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's library.",
            "citations": [],
            "used_llm": False,
        }

    system = prompt_templates.SUMMARY_PROMPT
    user = (
        f"{prompt_templates.build_context(hits)}\n\n"
        f"Question: {query}\n\n"
        "Write a concise summary using only the provided sources."
    )
    trimmed = _trim_history(history)

    try:
        text = llm_client.chat(system, user, history=trimmed)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    return {"answer": text, "citations": citations, "used_llm": used_llm}