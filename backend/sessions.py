"""
Chat session store (per-user, ChatGPT/Claude-style).

Each session belongs to ONE user (owner_id) and holds its own library +
message history. One JSON file per session under storage/sessions/.
Listing is filtered by owner so users never see each other's chats.
"""

from __future__ import annotations

import datetime as _dt
import json
import uuid
from typing import Any, Dict, List, Optional

import config


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _path(session_id: str):
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
    return config.SESSIONS_DIR / f"{safe}.json"


def _read(session_id: str) -> Optional[Dict[str, Any]]:
    p = _path(session_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write(session: Dict[str, Any]) -> None:
    session["updated_at"] = _now()
    _path(session["id"]).write_text(
        json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ CRUD
def create_session(owner_id: str, title: str = "New chat") -> Dict[str, Any]:
    sid = uuid.uuid4().hex[:12]
    session = {
        "id": sid, "owner_id": owner_id, "title": title or "New chat",
        "created_at": _now(), "updated_at": _now(),
        "messages": [], "files": [],
    }
    _write(session)
    return session


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    return _read(session_id)


def owns(session_id: str, owner_id: str) -> bool:
    s = _read(session_id)
    return bool(s and s.get("owner_id") == owner_id)


def list_sessions(owner_id: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in config.SESSIONS_DIR.glob("*.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if s.get("owner_id") != owner_id:
            continue
        out.append({
            "id": s.get("id"), "title": s.get("title", "New chat"),
            "created_at": s.get("created_at", ""), "updated_at": s.get("updated_at", ""),
            "message_count": len(s.get("messages", [])), "file_count": len(s.get("files", [])),
        })
    out.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return out


def delete_session(session_id: str) -> bool:
    p = _path(session_id)
    if p.exists():
        p.unlink()
        return True
    return False


def rename_session(session_id: str, title: str) -> Optional[Dict[str, Any]]:
    s = _read(session_id)
    if not s:
        return None
    s["title"] = title.strip() or s["title"]
    _write(s)
    return s


# ------------------------------------------------------------------ mutations
def append_message(session_id: str, message: Dict[str, Any]) -> None:
    s = _read(session_id)
    if not s:
        return
    message = {**message, "ts": _now()}
    s["messages"].append(message)
    if s["title"] in ("New chat", "") and message.get("role") == "user":
        text = (message.get("text") or "").strip().replace("\n", " ")
        if text:
            s["title"] = text[:48] + ("…" if len(text) > 48 else "")
    _write(s)


def set_files(session_id: str, files: List[Dict[str, Any]]) -> None:
    s = _read(session_id)
    if not s:
        return
    s["files"] = files
    _write(s)


def ensure_exists(session_id: str, owner_id: str) -> Dict[str, Any]:
    s = _read(session_id)
    if s:
        return s
    sid = "".join(c for c in session_id if c.isalnum() or c in "-_") or uuid.uuid4().hex[:12]
    session = {
        "id": sid, "owner_id": owner_id, "title": "New chat",
        "created_at": _now(), "updated_at": _now(), "messages": [], "files": [],
    }
    _write(session)
    return session
