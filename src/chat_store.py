"""Saved chats: one JSON file per chat in data/chats/.

File layout:
  {"id": "20261203-142501-a1b2c3", "title": "How do I control the mind?",
   "created": "2026-12-03T14:25:01", "updated": "...",
   "messages": [{"role": "user", "content": "...", "query": "..."},
                {"role": "assistant", "content": "...", "sources": [...], "model": "..."}]}
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHATS_DIR = ROOT / "data" / "chats"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TITLE_CHARS = 60


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")   # orders chats saved in one second


def new_chat() -> dict:
    now = datetime.now()
    return {"id": f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}", "title": "New chat",
            "created": now.isoformat(timespec="seconds"), "updated": now.isoformat(timespec="seconds"),
            "messages": []}


def make_title(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= TITLE_CHARS else text[:TITLE_CHARS - 1].rstrip() + "…"


def _path(chat_id: str, folder: Path) -> Path:
    if not ID_RE.match(chat_id or ""):
        raise ValueError(f"invalid chat id: {chat_id!r}")
    return folder / f"{chat_id}.json"


def save_chat(chat: dict, folder: Path = CHATS_DIR) -> Path:
    """Write the chat (atomically: temp file, then replace). Empty chats are not saved."""
    folder.mkdir(parents=True, exist_ok=True)
    if chat.get("title") in (None, "", "New chat"):
        first = next((m["content"] for m in chat.get("messages", []) if m.get("role") == "user"), None)
        if first:
            chat["title"] = make_title(first)
    chat["updated"] = _now()
    path = _path(chat["id"], folder)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(chat, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def load_chat(chat_id: str, folder: Path = CHATS_DIR) -> dict | None:
    try:
        return json.loads(_path(chat_id, folder).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_chats(folder: Path = CHATS_DIR) -> list[dict]:
    """Saved chats, newest activity first: [{"id", "title", "created", "updated"}]."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue   # skip a broken file rather than break the sidebar
        if not isinstance(data, dict) or "id" not in data:
            continue
        out.append({k: data.get(k) for k in ("id", "title", "created", "updated")})
    out.sort(key=lambda c: c.get("updated") or c.get("created") or "", reverse=True)
    return out


def delete_chat(chat_id: str, folder: Path = CHATS_DIR) -> bool:
    try:
        _path(chat_id, folder).unlink()
        return True
    except (OSError, ValueError):
        return False
