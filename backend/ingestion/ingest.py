"""
Ingestion orchestrator (session-aware).

Given a file it picks the right parser, embeds the records into the correct
vector space, and stores them in Chroma tagged with a `session_id` so each
chat has its OWN isolated library. Re-ingesting a file first removes its old
chunks (upsert) so you never get duplicates.

CLI (test without the API / frontend):
    python -m ingestion.ingest  path\\to\\file.pdf  [session_id]
    python -m ingestion.ingest  path\\to\\a_folder  [session_id]
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from retrieval import embeddings, vector_store

DOC_EXT = {".pdf", ".docx", ".doc"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
AUD_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}


def _modality_for(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in DOC_EXT:
        return "document"
    if ext in IMG_EXT:
        return "image"
    if ext in AUD_EXT:
        return "audio"
    raise ValueError(f"Unsupported file type: {ext}")


def _records_for(path: str, modality: str,
                 image_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    if modality == "document":
        from ingestion.pdf_docx_parser import parse_document
        return parse_document(path, image_dir=image_dir)
    if modality == "image":
        from ingestion.image_pipeline import parse_image
        return parse_image(path)
    if modality == "audio":
        from ingestion.audio_pipeline import parse_audio
        return parse_audio(path)
    return []


def ingest_file(path: str, session_id: Optional[str] = None,
                user_id: Optional[str] = None) -> Dict[str, Any]:
    """Parse + embed + store one file into a user's session library."""
    file = Path(path).name
    modality = _modality_for(path)

    # Upsert within this session.
    vector_store.delete_file(file, session_id=session_id)

    # Embedded images are saved next to the source file — that is exactly the
    # directory /api/media/{session}/{name} serves from, so they render inline.
    image_dir = Path(path).parent
    records = _records_for(path, modality, image_dir=image_dir)
    for r in records:                       # tag every chunk with owner + session
        if session_id:
            r["metadata"]["session_id"] = session_id
        if user_id:
            r["metadata"]["user_id"] = user_id

    text_recs = [r for r in records if r["target"] == "text"]
    image_recs = [r for r in records if r["target"] == "image"]

    if text_recs:
        vecs = embeddings.embed_text([r["text"] for r in text_recs])
        vector_store.add_text_chunks(
            ids=[uuid.uuid4().hex for _ in text_recs], embeddings=vecs.tolist(),
            documents=[r["text"] for r in text_recs],
            metadatas=[r["metadata"] for r in text_recs])

    if image_recs:
        vecs = embeddings.embed_clip_image([r["image"] for r in image_recs])
        vector_store.add_images(
            ids=[uuid.uuid4().hex for _ in image_recs], embeddings=vecs.tolist(),
            documents=[r["text"] for r in image_recs],
            metadatas=[r["metadata"] for r in image_recs])

    total = len(text_recs) + len(image_recs)
    print(f"[ingest] {file} -> {total} chunks ({modality}) session={session_id}")
    return {"file": file, "modality": modality, "chunks": total}


def ingest_path(path: str, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path)
    results: List[Dict[str, Any]] = []
    if p.is_dir():
        for f in sorted(p.iterdir()):
            if f.is_file() and f.suffix.lower() in (DOC_EXT | IMG_EXT | AUD_EXT):
                try:
                    results.append(ingest_file(str(f), session_id))
                except Exception as exc:
                    print(f"[ingest] SKIP {f.name}: {exc}")
    else:
        results.append(ingest_file(str(p), session_id))
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sid = sys.argv[2] if len(sys.argv) > 2 else "cli-test"
    summary = ingest_path(sys.argv[1], sid)
    print("\n=== Ingestion summary ===")
    for s in summary:
        print(f"  {s['file']:<40} {s['modality']:<10} {s['chunks']} chunks")
    print("Index stats:", vector_store.stats())
