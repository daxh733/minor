import re
import json
import config
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from generation import llm_client, prompt_templates
from generation.providers import router


def _audit(user_id: Optional[str], query: str, result: Dict[str, Any]) -> None:
    if not user_id:
        return
    try:
        log_dir = Path(config.DATA_DIR) / "audit"
        log_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "query": query,
            "answer": result.get("answer", ""),
            "used_llm": result.get("used_llm", False),
            "citations": [
                {"index": c["index"], "file": c["file"], "score": c.get("score")}
                for c in result.get("citations", [])
            ],
        }
        with open(log_dir / f"{user_id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[audit] write failed: {exc}")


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
        "confidence": 0,
    }


def _add_confidence(citations: List[Dict[str, Any]]) -> None:
    scores = [c.get("score") or 0.0 for c in citations]
    if not scores:
        return
    mn, mx = min(scores), max(scores)
    rng = mx - mn if mx != mn else 1.0
    for c in citations:
        c["confidence"] = round(((c.get("score") or 0.0) - mn) / rng * 100)


_CITATION_RE = re.compile(r"\[\d+\]")
_STYLE_ONLY_RE = re.compile(
    r"^\s*(table|json|markdown|bullet|bullets|list|format|tabular)\b",
    re.IGNORECASE,
)


def _faithfulness_warning(text: str) -> bool:
    return not bool(_CITATION_RE.search(text))


def _sanitize_history(history):
    cleaned = []
    for turn in history or []:
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        low = content.lower()
        if _STYLE_ONLY_RE.match(content) or ("format" in low and len(low.split()) <= 8):
            continue
        cleaned.append({"role": turn.get("role", "user"), "content": content})
    return cleaned[-2 * config.HISTORY_TURNS:]


def _trim_history(history):
    return _sanitize_history(history)


def _image_paths_from_hits(hits: List[Dict[str, Any]], session_dir: Optional[Path]) -> List[str]:
    if session_dir is None:
        return []
    paths = []
    for h in hits:
        if h.get("modality") != "image":
            continue
        media_url = h.get("media_url", "")
        parts = media_url.rstrip("/").split("/")
        if parts:
            fname = parts[-1]
            p = session_dir / fname
            if p.exists():
                paths.append(str(p))
    return paths


def answer_query(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
    provider: Optional[str] = None,
    user_id: Optional[str] = None,
    session_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's "
                      "library. Try adding files to this chat, widening the "
                      "source filter, or rephrasing.",
            "citations": [],
            "used_llm": False,
            "faithfulness_warning": False,
        }

    _add_confidence(citations)
    system = prompt_templates.SYSTEM_PROMPT
    user = prompt_templates.build_user_prompt(query, hits)
    trimmed = _trim_history(history)
    image_paths = _image_paths_from_hits(hits, session_dir)

    try:
        text = router.generate(system, user, history=trimmed,
                               provider=provider, user_id=user_id,
                               image_paths=image_paths or None)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    result = {
        "answer": text,
        "citations": citations,
        "used_llm": used_llm,
        "faithfulness_warning": _faithfulness_warning(text) if used_llm else False,
    }
    _audit(user_id, query, result)
    return result


def extract_entities(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
    provider: Optional[str] = None,
    user_id: Optional[str] = None,
    session_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's library.",
            "citations": [],
            "used_llm": False,
            "faithfulness_warning": False,
        }

    _add_confidence(citations)
    system = prompt_templates.ENTITY_EXTRACTION_PROMPT
    user = (
        f"{prompt_templates.build_context(hits)}\n\n"
        f"Question: {query}\n\n"
        "Extract the requested entities from the sources. "
        "Return normal readable text unless JSON is explicitly requested."
    )
    trimmed = _trim_history(history)

    try:
        text = router.generate(system, user, history=trimmed,
                               provider=provider, user_id=user_id)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    result = {
        "answer": text,
        "citations": citations,
        "used_llm": used_llm,
        "faithfulness_warning": _faithfulness_warning(text) if used_llm else False,
    }
    _audit(user_id, query, result)
    return result


def summarize_document(
    query: str,
    hits: List[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]] = None,
    provider: Optional[str] = None,
    user_id: Optional[str] = None,
    session_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    citations = [_citation(i, h) for i, h in enumerate(hits, start=1)]

    if not hits:
        return {
            "answer": "I could not find anything relevant in this chat's library.",
            "citations": [],
            "used_llm": False,
            "faithfulness_warning": False,
        }

    _add_confidence(citations)
    system = prompt_templates.SUMMARY_PROMPT
    user = (
        f"{prompt_templates.build_context(hits)}\n\n"
        f"Question: {query}\n\n"
        "Write a concise summary using only the provided sources."
    )
    trimmed = _trim_history(history)

    try:
        text = router.generate(system, user, history=trimmed,
                               provider=provider, user_id=user_id)
        used_llm = True
    except llm_client.LLMError as exc:
        top = hits[0]
        text = ("[LLM unavailable — showing top retrieved source]\n\n"
                f"{top.get('snippet', '')} [1]\n\n(Reason: {exc})")
        used_llm = False

    result = {
        "answer": text,
        "citations": citations,
        "used_llm": used_llm,
        "faithfulness_warning": _faithfulness_warning(text) if used_llm else False,
    }
    _audit(user_id, query, result)
    return result

