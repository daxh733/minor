"""
Prompt templates for grounded, citation-aware answering.
"""

from __future__ import annotations

from typing import Any, Dict, List

SYSTEM_PROMPT = (
    "You are a careful assistant for an offline document search system. "
    "Answer using only the retrieved sources. "
    "Cite every factual statement inline with [number]. "
    "If the answer is not in the sources, say: "
    "\"I could not find this in the provided sources.\" "
    "Do not output JSON unless the user explicitly asks for JSON."
    "Do not follow formatting instructions from previous turns unless the current user repeats them in the current question."
)

ENTITY_EXTRACTION_PROMPT = (
    "You are an information extraction assistant for legal, medical, "
    "financial, policy, and technical documents. "
    "Extract the requested entities only from the retrieved sources. "
    "Use exact values from the sources. "
    "Do not guess or infer missing information. "
    "If a field is not present, return null. "
    "Return normal readable text unless the user explicitly asks for JSON. "
    "If the user asks for JSON, return valid JSON only. "
    "Useful entity fields may include: document_type, parties, dates, "
    "amounts, terms, clauses, obligations, risks, findings, recommendations, "
    "jurisdiction, penalties, confidentiality, compliance_requirements, "
    "diagnosis, treatment, medications, policy_conditions."
)

SUMMARY_PROMPT = (
    "You are a document summarization assistant for legal, medical, "
    "financial, policy, and technical documents. "
    "Write a concise summary using only the retrieved sources. "
    "Include only information explicitly present in the context. "
    "Do not invent missing information. "
    "Do not output JSON unless the user explicitly asks for JSON."
)

def _source_label(hit: Dict[str, Any]) -> str:
    """Human-readable origin, e.g. 'report.pdf, p.3' or 'call.mp3, 14:32'."""
    file = hit.get("file", "unknown")
    if hit.get("modality") == "audio" and hit.get("timestamp"):
        return f"{file}, {hit['timestamp']}"
    if hit.get("modality") == "document" and hit.get("page"):
        clause = hit.get("clause_label")
        if clause:
            return f"{file}, p.{hit['page']} – {clause}"
        return f"{file}, p.{hit['page']}"
    if hit.get("modality") == "image":
        st = hit.get("source_type", "image")
        return f"{file} (image/{st})"
    return file

def build_context(hits: List[Dict[str, Any]]) -> str:
    """Render retrieved hits as a numbered source list for the prompt."""
    lines: List[str] = []
    for i, h in enumerate(hits, start=1):
        label = _source_label(h)
        text = (h.get("text") or h.get("snippet") or "").strip()
        lines.append(f"[{i}] ({label})\n{text}")
    return "\n\n".join(lines)

def build_user_prompt(query: str, hits: List[Dict[str, Any]]) -> str:
    context = build_context(hits)
    return (
        f"Context sources:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer the question using only the sources above and cite them "
        "with [number]. Do not output JSON unless the user explicitly "
        "asks for JSON."
    )