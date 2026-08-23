"""
FastAPI application — HTTP surface of the multimodal RAG system.

Now MULTI-USER: everyone registers (email + password) and logs in to get a
token. Every request carries the token; all data (chats, files, vector chunks,
media) is scoped to the logged-in user, so nobody can see anyone else's data.

Run (from backend/):   uvicorn main:app --host 0.0.0.0 --port 8000
API docs:              http://localhost:8000/docs
"""

from __future__ import annotations

import hashlib
import json
import io
import shutil
import threading
from pathlib import Path
from typing import List, Optional

import cache as cache_store

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import auth
import config
import keystore
import sessions as session_store
from generation import answer as answer_mod
from generation import llm_client
from generation import multihop as multihop_mod
from generation import query_enhance
from generation.providers import registry
from ingestion import ingest as ingest_mod
from ingestion import jobs as ingest_jobs
from ingestion.audio_pipeline import transcribe as transcribe_audio
from retrieval import late_interaction, search, vector_store

app = FastAPI(title="Multimodal Offline RAG", version="3.0.0")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)


# ------------------------------------------------------------------ startup warmup
@app.on_event("startup")
def _warmup():
    if not config.WARMUP_ON_STARTUP:
        return
    def _run():
        try:
            from retrieval import embeddings
            embeddings.warmup()
            print("[startup] embedding models warm.")
        except Exception as exc:
            print(f"[startup] warmup skipped: {exc}")
    threading.Thread(target=_run, daemon=True).start()


# ------------------------------------------------------------------ auth dependency
def get_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Not authenticated.")
    uid = auth.verify_token(authorization.split(" ", 1)[1])
    if not uid:
        raise HTTPException(401, "Invalid or expired session. Please log in again.")
    user = auth.get_user_by_id(uid)
    if not user:
        raise HTTPException(401, "Account not found.")
    return user


def _require_owner(session_id: str, user: dict):
    if not session_store.owns(session_id, user["id"]):
        raise HTTPException(404, "Session not found.")


# ------------------------------------------------------------------ request models
class RegisterRequest(BaseModel):
    email: str
    password: str


class QueryRequest(BaseModel):
    session_id: str
    query: str
    top_k: int = config.DEFAULT_TOP_K
    modality: str = "all"
    files: Optional[List[str]] = None
    provider: Optional[str] = None
    # Phase 3 (all optional; None = fall back to server-side config flags).
    rewrite: Optional[bool] = None
    hyde: Optional[bool] = None
    colbert: Optional[bool] = None
    multihop: Optional[bool] = None


class ProviderKeyRequest(BaseModel):
    provider: str
    api_key: str


class ProviderValidateRequest(BaseModel):
    provider: str
    api_key: str


class CreateSessionRequest(BaseModel):
    title: str = "New chat"


class RenameRequest(BaseModel):
    title: str


# ------------------------------------------------------------------ helpers
def _session_dir(session_id: str) -> Path:
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
    d = config.DATA_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_upload(upload: UploadFile, session_id: str) -> Path:
    dest = _session_dir(session_id) / Path(upload.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _history_for(session_id: str) -> List[dict]:
    s = session_store.get_session(session_id)
    if not s:
        return []
    out = []
    for m in s.get("messages", []):
        if m.get("role") in ("user", "assistant") and m.get("text"):
            out.append({"role": m["role"], "content": m["text"]})
    return out

def _cache_key(route: str, user_id: str, payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return f"{route}:{user_id}:{digest}"


def _flag(req_value: Optional[bool], config_value: bool) -> bool:
    """Resolve a per-request Phase 3 flag: explicit request value wins,
    otherwise fall back to the server-side config default."""
    return config_value if req_value is None else bool(req_value)


def _invalidate_user_cache(user_id: str) -> None:
    cache_store.delete_prefix(f"query:{user_id}:")
    cache_store.delete_prefix(f"extract:{user_id}:")
    cache_store.delete_prefix(f"summarize:{user_id}:")
    cache_store.delete_prefix(f"query_image:{user_id}:")
    cache_store.delete_prefix(f"query_audio:{user_id}:")
# ------------------------------------------------------------------ public routes
@app.get("/api/health")
def health():
    return {
        "status": "ok", "device": config.DEVICE, "llm_model": config.LLM_MODEL,
        "llm_available": llm_client.is_available(), "ocr_engine": config.OCR_ENGINE,
        "index": vector_store.stats(),
        "default_provider": config.DEFAULT_PROVIDER,
    }


# ------------------------------------------------------------------ providers
_PROVIDER_META = {
    "ollama": {"label": "Local Qwen (Ollama)", "local": True, "model": config.LLM_MODEL},
    "gemini": {"label": "Google Gemini", "local": False, "model": config.GEMINI_MODEL},
    "openai": {"label": "OpenAI", "local": False, "model": config.OPENAI_MODEL},
    "claude": {"label": "Anthropic Claude", "local": False, "model": config.CLAUDE_MODEL},
    "groq": {"label": "Groq", "local": False, "model": config.GROQ_MODEL},
}


@app.get("/api/providers")
def list_providers(user: dict = Depends(get_user)):
    out = []
    for name in registry.names():
        meta = _PROVIDER_META.get(name, {"label": name, "local": False, "model": ""})
        prov = registry.get(name)
        out.append({
            "name": name,
            "label": meta["label"],
            "local": meta["local"],
            "model": meta["model"],
            "has_key": True if meta["local"] else keystore.has_key(user["id"], name),
            "available": prov.is_available() if meta["local"] else keystore.has_key(user["id"], name),
            "supports_images": prov.supports_images(),
            "supports_streaming": prov.supports_streaming(),
        })
    return {"providers": out, "default": config.DEFAULT_PROVIDER}


@app.post("/api/providers/key")
def set_provider_key(req: ProviderKeyRequest, user: dict = Depends(get_user)):
    if req.provider not in registry.names():
        raise HTTPException(400, f"Unknown provider: {req.provider}")
    if _PROVIDER_META.get(req.provider, {}).get("local"):
        raise HTTPException(400, "The local provider does not need an API key.")
    if not req.api_key.strip():
        raise HTTPException(400, "API key is empty.")
    keystore.set_key(user["id"], req.provider, req.api_key.strip())
    _invalidate_user_cache(user["id"])
    return {"status": "ok", "provider": req.provider, "has_key": True}


@app.delete("/api/providers/key/{provider}")
def delete_provider_key(provider: str, user: dict = Depends(get_user)):
    if provider not in registry.names():
        raise HTTPException(400, f"Unknown provider: {provider}")
    keystore.delete_key(user["id"], provider)
    _invalidate_user_cache(user["id"])
    return {"status": "ok", "provider": provider, "has_key": False}


@app.post("/api/providers/validate")
def validate_provider_key(req: ProviderValidateRequest, user: dict = Depends(get_user)):
    if req.provider not in registry.names():
        raise HTTPException(400, f"Unknown provider: {req.provider}")
    valid = registry.get(req.provider).validate_api_key(req.api_key.strip())
    return {"provider": req.provider, "valid": valid}


@app.post("/api/auth/register")
def register(req: RegisterRequest):
    try:
        user = auth.create_user(req.email, req.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"token": auth.issue_token(user["id"]), "user": user}


@app.post("/api/auth/login")
def login(req: RegisterRequest):
    user = auth.authenticate(req.email, req.password)
    if not user:
        raise HTTPException(401, "Wrong email or password.")
    return {"token": auth.issue_token(user["id"]), "user": user}


@app.get("/api/auth/me")
def me(user: dict = Depends(get_user)):
    return {"user": user}


# ------------------------------------------------------------------ sessions
@app.post("/api/sessions")
def create_session(req: CreateSessionRequest, user: dict = Depends(get_user)):
    return session_store.create_session(user["id"], req.title)


@app.get("/api/sessions")
def list_sessions(user: dict = Depends(get_user)):
    return {"sessions": session_store.list_sessions(user["id"])}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, user: dict = Depends(get_user)):
    _require_owner(session_id, user)
    s = session_store.get_session(session_id)
    s["files"] = vector_store.list_files(session_id=session_id, user_id=user["id"])
    return s


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, req: RenameRequest, user: dict = Depends(get_user)):
    _require_owner(session_id, user)
    return session_store.rename_session(session_id, req.title)


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user: dict = Depends(get_user)):
    _require_owner(session_id, user)
    removed = vector_store.delete_session(session_id)
    session_store.delete_session(session_id)
    d = config.DATA_DIR / "".join(c for c in session_id if c.isalnum() or c in "-_")
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    _invalidate_user_cache(user["id"])
    return {"status": "ok", "removed_chunks": removed}


# ------------------------------------------------------------------ ingestion
@app.post("/api/ingest")
async def ingest(session_id: str = Form(...), files: List[UploadFile] = File(...),
                 user: dict = Depends(get_user)):
    session_store.ensure_exists(session_id, user["id"])
    _require_owner(session_id, user)
    results = []
    for up in files:
        try:
            path = _save_upload(up, session_id)
            results.append(ingest_mod.ingest_file(str(path), session_id=session_id, user_id=user["id"]))
        except Exception as exc:
            results.append({"file": up.filename, "error": str(exc)})
        file_list = vector_store.list_files(session_id=session_id, user_id=user["id"])
    session_store.set_files(session_id, file_list)
    _invalidate_user_cache(user["id"])
    return {"status": "ok", "ingested": results, "files": file_list}


# --- Phase 3D: async ingestion (opt-in; the sync /api/ingest above is unchanged)
def _refresh_after_ingest(session_id: str, user_id: str) -> None:
    """Runs on the worker thread when an async job finishes: refresh the
    session's file list and drop stale query caches — same side effects the
    synchronous endpoint performs inline."""
    file_list = vector_store.list_files(session_id=session_id, user_id=user_id)
    session_store.set_files(session_id, file_list)
    _invalidate_user_cache(user_id)


@app.post("/api/ingest/async")
async def ingest_async(session_id: str = Form(...),
                       files: List[UploadFile] = File(...),
                       user: dict = Depends(get_user)):
    session_store.ensure_exists(session_id, user["id"])
    _require_owner(session_id, user)
    # Save uploads synchronously (fast), then hand parsing+embedding to workers.
    paths: List[str] = []
    for up in files:
        path = _save_upload(up, session_id)
        paths.append(str(path))
    job_id = ingest_jobs.submit(
        paths, session_id=session_id, user_id=user["id"],
        on_complete=_refresh_after_ingest,
    )
    return {"status": "accepted", "job_id": job_id,
            "queued": [Path(p).name for p in paths]}


@app.get("/api/ingest/status/{job_id}")
def ingest_status(job_id: str, user: dict = Depends(get_user)):
    job = ingest_jobs.status(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    if job.get("user_id") != user["id"]:
        raise HTTPException(404, "Job not found.")
    return job


@app.get("/api/files")
def files(session_id: str, user: dict = Depends(get_user)):
    _require_owner(session_id, user)
    return {"files": vector_store.list_files(session_id=session_id, user_id=user["id"])}


@app.delete("/api/files/{filename}")
def delete_file(filename: str, session_id: str, user: dict = Depends(get_user)):
    _require_owner(session_id, user)
    removed = vector_store.delete_file(filename, session_id=session_id)
    p = _session_dir(session_id) / Path(filename).name
    if p.exists():
        p.unlink()
    file_list = vector_store.list_files(session_id=session_id, user_id=user["id"])
    session_store.set_files(session_id, file_list)
    _invalidate_user_cache(user["id"])
    return {"status": "ok", "removed_chunks": removed, "files": file_list}


# ------------------------------------------------------------------ querying
@app.post("/api/query")
def query(req: QueryRequest, user: dict = Depends(get_user)):
    if not req.query.strip():
        raise HTTPException(400, "Query is empty.")
    session_store.ensure_exists(req.session_id, user["id"])
    _require_owner(req.session_id, user)

    # Resolve Phase 3 feature flags (request overrides server config default).
    use_rewrite = _flag(req.rewrite, config.QUERY_REWRITE_ENABLED)
    use_hyde = _flag(req.hyde, config.HYDE_ENABLED)
    use_colbert = _flag(req.colbert, config.COLBERT_ENABLED)
    use_multihop = _flag(req.multihop, config.MULTIHOP_ENABLED)

    payload = {
        "session_id": req.session_id,
        "query": req.query,
        "top_k": req.top_k,
        "modality": req.modality,
        "files": req.files or [],
        "route": "query",
        "provider": req.provider or config.DEFAULT_PROVIDER,
        "history_len": len(_history_for(req.session_id)),
        "phase3": [use_rewrite, use_hyde, use_colbert, use_multihop],
    }
    key = _cache_key("query", user["id"], payload)
    cached = cache_store.get_json(key)
    if cached is not None:
        return cached

    history = _history_for(req.session_id)

    # --- Multi-hop path: fully self-contained (its own retrieval + synthesis).
    if use_multihop:
        result = multihop_mod.multihop_answer(
            req.query, top_k=req.top_k, modality=req.modality,
            session_id=req.session_id, files=req.files, user_id=user["id"],
            history=history, provider=req.provider,
            session_dir=_session_dir(req.session_id),
        )
    else:
        # Optional query enhancement — only changes the SEARCH string; the
        # retrieval pipeline itself is unchanged and the ANSWER still uses the
        # user's original query.
        search_text = req.query
        if use_rewrite and config.QUERY_REWRITE_ENABLED:
            search_text = query_enhance.query_rewrite(
                search_text, history=history, provider=req.provider,
                user_id=user["id"])
        if use_hyde and config.HYDE_ENABLED:
            search_text = query_enhance.hyde_passage(
                search_text, provider=req.provider, user_id=user["id"])

        hits = search.text_query(
            search_text,
            top_k=req.top_k,
            modality=req.modality,
            session_id=req.session_id,
            files=req.files,
            user_id=user["id"],
        )

        # Optional late-interaction rerank AFTER the existing pipeline.
        if use_colbert:
            hits = late_interaction.rerank(req.query, hits)

        result = answer_mod.answer_query(
            req.query, hits, history=history,
            provider=req.provider, user_id=user["id"],
            session_dir=_session_dir(req.session_id),
        )
        result["retrieved"] = hits

    cache_store.set_json(key, result)

    session_store.append_message(req.session_id, {"role": "user", "text": req.query})
    session_store.append_message(req.session_id, {
        "role": "assistant", "text": result["answer"],
        "citations": result["citations"], "usedLlm": result["used_llm"]})
    return result

@app.post("/api/extract")
def extract(req: QueryRequest, user: dict = Depends(get_user)):
    if not req.query.strip():
        raise HTTPException(400, "Query is empty.")
    session_store.ensure_exists(req.session_id, user["id"])
    _require_owner(req.session_id, user)

    payload = {
        "session_id": req.session_id,
        "query": req.query,
        "top_k": req.top_k,
        "modality": req.modality,
        "files": req.files or [],
        "route": "extract",
        "provider": req.provider or config.DEFAULT_PROVIDER,
    }
    key = _cache_key("extract", user["id"], payload)
    cached = cache_store.get_json(key)
    if cached is not None:
        return cached

    hits = search.text_query(
        req.query,
        top_k=req.top_k,
        modality=req.modality,
        session_id=req.session_id,
        files=req.files,
        user_id=user["id"],
    )
    result = answer_mod.extract_entities(
        req.query, hits, history=_history_for(req.session_id),
        provider=req.provider, user_id=user["id"],
    )
    result["retrieved"] = hits

    cache_store.set_json(key, result)
    return result


@app.post("/api/summarize")
def summarize(req: QueryRequest, user: dict = Depends(get_user)):
    if not req.query.strip():
        raise HTTPException(400, "Query is empty.")
    session_store.ensure_exists(req.session_id, user["id"])
    _require_owner(req.session_id, user)

    payload = {
        "session_id": req.session_id,
        "query": req.query,
        "top_k": req.top_k,
        "modality": req.modality,
        "files": req.files or [],
        "route": "summarize",
        "provider": req.provider or config.DEFAULT_PROVIDER,
    }
    key = _cache_key("summarize", user["id"], payload)
    cached = cache_store.get_json(key)
    if cached is not None:
        return cached

    hits = search.text_query(
        req.query,
        top_k=req.top_k,
        modality=req.modality,
        session_id=req.session_id,
        files=req.files,
        user_id=user["id"],
    )
    result = answer_mod.summarize_document(
        req.query, hits, history=_history_for(req.session_id),
        provider=req.provider, user_id=user["id"],
    )
    result["retrieved"] = hits

    cache_store.set_json(key, result)
    return result

@app.post("/api/query/image")
async def query_image(session_id: str = Form(...), file: UploadFile = File(...),
                      top_k: int = Form(config.DEFAULT_TOP_K), files: Optional[str] = Form(None),
                      provider: Optional[str] = Form(None),
                      user: dict = Depends(get_user)):
    session_store.ensure_exists(session_id, user["id"])
    _require_owner(session_id, user)

    payload = {
        "session_id": session_id,
        "top_k": top_k,
        "files": (files or "").split(",") if files else [],
        "route": "query_image",
        "filename": file.filename,
        "provider": provider or config.DEFAULT_PROVIDER,
    }
    key = _cache_key("query_image", user["id"], payload)
    cached = cache_store.get_json(key)
    if cached is not None:
        return cached

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image.")

    file_filter = [f for f in (files or "").split(",") if f] or None
    res = search.image_query(image, top_k=top_k, session_id=session_id,
                             files=file_filter, user_id=user["id"])
    hits = res["hits"]
    pseudo_q = (f"Describe and summarize the content related to this image "
                f"(caption: '{res['query_caption']}').")
    generated = answer_mod.answer_query(pseudo_q, hits, history=_history_for(session_id),
                                        provider=provider, user_id=user["id"],
                                        session_dir=_session_dir(session_id))

    session_store.append_message(session_id, {"role": "user", "text": f"[Image query: {file.filename}]"})
    session_store.append_message(session_id, {
        "role": "assistant", "text": generated["answer"], "citations": generated["citations"],
        "usedLlm": generated["used_llm"], "contextLabel": "Detected in image",
        "contextValue": res["query_caption"] or res["query_ocr"]})

    response = {
        "query_caption": res["query_caption"],
        "query_ocr": res["query_ocr"],
        "answer": generated["answer"],
        "citations": generated["citations"],
        "retrieved": hits,
        "used_llm": generated["used_llm"],
    }
    cache_store.set_json(key, response)
    return response


@app.post("/api/query/audio")
async def query_audio(session_id: str = Form(...), file: UploadFile = File(...),
                      top_k: int = Form(config.DEFAULT_TOP_K), files: Optional[str] = Form(None),
                      provider: Optional[str] = Form(None),
                      user: dict = Depends(get_user)):
    session_store.ensure_exists(session_id, user["id"])
    _require_owner(session_id, user)

    payload = {
        "session_id": session_id,
        "top_k": top_k,
        "files": (files or "").split(",") if files else [],
        "route": "query_audio",
        "filename": file.filename,
        "provider": provider or config.DEFAULT_PROVIDER,
    }
    key = _cache_key("query_audio", user["id"], payload)
    cached = cache_store.get_json(key)
    if cached is not None:
        return cached

    path = _save_upload(file, session_id)
    segments, lang = transcribe_audio(str(path))
    transcript = " ".join(s["text"] for s in segments).strip()
    if not transcript:
        raise HTTPException(400, "Could not transcribe any speech from the audio.")

    file_filter = [f for f in (files or "").split(",") if f] or None
    hits = search.text_query(transcript, top_k=top_k, modality="all",
                             session_id=session_id, files=file_filter, user_id=user["id"])
    generated = answer_mod.answer_query(transcript, hits, history=_history_for(session_id),
                                        provider=provider, user_id=user["id"],
                                        session_dir=_session_dir(session_id))

    session_store.append_message(session_id, {"role": "user", "text": f"[Audio query: {file.filename}]"})
    session_store.append_message(session_id, {
        "role": "assistant", "text": generated["answer"], "citations": generated["citations"],
        "usedLlm": generated["used_llm"], "contextLabel": "Transcript", "contextValue": transcript})

    response = {
        "transcript": transcript,
        "language": lang,
        "answer": generated["answer"],
        "citations": generated["citations"],
        "retrieved": hits,
        "used_llm": generated["used_llm"],
    }
    cache_store.set_json(key, response)
    return response


@app.post("/api/transcribe")
async def transcribe(session_id: str = Form(...), file: UploadFile = File(...),
                     user: dict = Depends(get_user)):
    session_store.ensure_exists(session_id, user["id"])
    _require_owner(session_id, user)
    path = _save_upload(file, session_id)
    segments, lang = transcribe_audio(str(path))
    return {"text": " ".join(s["text"] for s in segments).strip(), "language": lang}


# ------------------------------------------------------------------ source / media
@app.get("/api/source/{doc_id}")
def source(doc_id: str, user: dict = Depends(get_user)):
    item = vector_store.get_by_id(doc_id)
    if not item or item.get("metadata", {}).get("user_id") != user["id"]:
        raise HTTPException(404, "Source not found.")
    m = item["metadata"]
    sid, fname = m.get("session_id"), m.get("file")
    media_url = f"/api/media/{sid}/{fname}" if sid else f"/api/media/{fname}"
    return {
        "id": item["id"], "file": fname, "modality": m.get("modality"),
        "source_type": m.get("source_type"), "page": m.get("page"),
        "chunk": m.get("chunk"), "chunk_total": m.get("chunk_total"),
        "start": m.get("start"), "end": m.get("end"), "timestamp": m.get("timestamp"),
        "full_text": item.get("document", ""), "media_url": media_url, "metadata": m,
    }


@app.get("/api/media/{session_id}/{filename}")
def media_scoped(session_id: str, filename: str, user: dict = Depends(get_user)):
    # Enforce authentication and ownership of the session.
    _require_owner(session_id, user)

    path = _session_dir(session_id) / Path(filename).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(str(path))


# ------------------------------------------------------------------ danger zone
@app.post("/api/reset")
def reset(user: dict = Depends(get_user)):
    """Delete ALL of the current user's data (sessions + files + chunks)."""
    removed = 0
    for s in session_store.list_sessions(user["id"]):
        removed += vector_store.delete_session(s["id"])
        session_store.delete_session(s["id"])
        d = config.DATA_DIR / "".join(c for c in s["id"] if c.isalnum() or c in "-_")
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    _invalidate_user_cache(user["id"])
    return {"status": "ok", "removed_chunks": removed}


# ------------------------------------------------------------------ serve frontend
if config.STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(config.STATIC_DIR), html=True), name="static")
else:
    @app.get("/")
    def root():
        return {"service": "Multimodal Offline RAG", "docs": "/docs"}
