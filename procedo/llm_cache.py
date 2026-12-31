"""SQLite cache for LLM completions, so repeated runs do not repeat API calls.

Environment variables:

- ``PROCEDO_CACHE_PATH``     path to the SQLite file (default ``.procedo_cache.db``)
- ``PROCEDO_CACHE_DISABLE``  set to ``1`` to skip cache reads (results are still written)
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

_CACHE: Optional["LLMCache"] = None
_LOCK = threading.Lock()


class LLMCache:
    def __init__(self, path: str | Path, disabled: bool = False) -> None:
        self.path = str(path)
        self.disabled = disabled
        self._conn: Optional[sqlite3.Connection] = None
        self._write_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS llm_cache (
                    key TEXT PRIMARY KEY,
                    created_at INTEGER NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL
                )"""
            )
        return self._conn

    @staticmethod
    def build_key(model: str, temperature: float, messages: Any) -> str:
        payload = {"model": model, "temperature": temperature, "messages": messages}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.disabled:
            return None
        row = self._connect().execute("SELECT response_json FROM llm_cache WHERE key=?", (key,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return None

    def set(self, key: str, request: Dict[str, Any], response: Dict[str, Any]) -> None:
        conn = self._connect()
        with self._write_lock:
            conn.execute(
                "REPLACE INTO llm_cache(key, created_at, request_json, response_json) VALUES (?,?,?,?)",
                (key, int(time.time()), json.dumps(request, sort_keys=True), json.dumps(response, sort_keys=True)),
            )

    def clear(self) -> int:
        conn = self._connect()
        with self._write_lock:
            cur = conn.execute("DELETE FROM llm_cache")
        return int(cur.rowcount or 0)


def get_cache() -> LLMCache:
    global _CACHE
    if _CACHE is None:
        with _LOCK:
            if _CACHE is None:
                path = os.getenv("PROCEDO_CACHE_PATH", ".procedo_cache.db")
                disabled = os.getenv("PROCEDO_CACHE_DISABLE", "").strip().lower() in {"1", "true", "yes"}
                _CACHE = LLMCache(path, disabled=disabled)
    return _CACHE


def cached_chat_completion(
    call_fn: Callable[[], Dict[str, Any]],
    *,
    model: str,
    temperature: float,
    messages: Any,
) -> Dict[str, Any]:
    """Return a cached response if available, otherwise call ``call_fn`` and cache successes."""
    cache = get_cache()
    key = cache.build_key(model, temperature, messages)
    hit = cache.get(key)
    if hit is not None:
        return {"cached": True, **hit}
    result = call_fn()
    if result.get("success"):
        cache.set(key, {"model": model, "temperature": temperature, "messages": messages}, result)
    return {"cached": False, **result}
