"""Durable cache of voice-message transcripts.

Transcribing a voice note costs a network round trip and real money, so results
are kept in a SQLite file under ``TELEGRAM_MCP_DATA_DIR`` (``/data`` in the
container image, a PVC in the cluster). That means they survive pod restarts
and ride the existing nightly backup of every local-path PVC.

Keyed on ``(chat_id, message_id)``, not ``message_id`` alone. Telegram message
IDs are only unique *within* a chat — unlike Instagram's globally unique DM
item IDs — so a single-column key would silently serve one chat's transcript
for another chat's message.

The ``engine`` column records which engine produced a transcript, but is not
part of the key: a transcript from one engine satisfies a request for another.
The point is never to pay for the same audio twice; callers who genuinely want
a re-run pass ``force=True`` at the tool level, which overwrites.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = "/data"
DB_FILENAME = "transcripts.db"

# Reentrant on purpose: _ensure_schema holds this lock and then calls db_path(),
# which resolves the data directory under the same lock. With a plain Lock that
# is a self-deadlock on the very first cache access, and it hangs the whole
# server rather than failing.
_init_lock = threading.RLock()
_resolved_data_dir: Optional[Path] = None
_schema_ready = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    chat_id    TEXT NOT NULL,
    message_id TEXT NOT NULL,
    transcript TEXT NOT NULL,
    engine     TEXT NOT NULL,
    model      TEXT,
    language   TEXT,
    duration_s REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_transcripts_chat ON transcripts(chat_id);
"""


def _candidate_data_dirs() -> List[Path]:
    configured = os.environ.get("TELEGRAM_MCP_DATA_DIR")
    if configured:
        return [Path(configured), Path.cwd()]
    return [Path(DEFAULT_DATA_DIR), Path.cwd()]


def data_dir() -> Path:
    """The first candidate directory that actually accepts a write.

    Falling back to the working directory rather than raising keeps the server
    usable when the PVC is missing or read-only: transcripts stop being durable,
    but reading and replying to messages still work. A hard failure here would
    take down tools that have nothing to do with transcription.
    """
    global _resolved_data_dir
    if _resolved_data_dir is not None:
        return _resolved_data_dir

    with _init_lock:
        if _resolved_data_dir is not None:
            return _resolved_data_dir

        for candidate in _candidate_data_dirs():
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                probe = candidate / ".write-probe"
                probe.touch()
                probe.unlink()
            except OSError:
                logger.warning("Transcript cache directory %s is not writable", candidate)
                continue
            _resolved_data_dir = candidate
            return _resolved_data_dir

        # Both candidates failed; use the working directory anyway so the
        # sqlite3 error surfaces at the call site with a real path in it.
        _resolved_data_dir = Path.cwd()
        return _resolved_data_dir


def db_path() -> Path:
    return data_dir() / DB_FILENAME


def reset_for_tests() -> None:
    """Drop memoised state so a test can point at a fresh tmp_path."""
    global _resolved_data_dir, _schema_ready
    _resolved_data_dir = None
    _schema_ready = False


def _ensure_schema() -> None:
    """Create the table once per process, not once per connection."""
    global _schema_ready
    if _schema_ready:
        return
    with _init_lock:
        if _schema_ready:
            return
        conn = sqlite3.connect(str(db_path()), timeout=30)
        try:
            # WAL is a persistent property of the database file, so setting it
            # here covers every later connection too.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            conn.commit()
        finally:
            conn.close()
        _schema_ready = True


def _connect() -> sqlite3.Connection:
    """A fresh connection per call.

    SQLite connections are bound to the thread that created them, and this
    cache is touched from both MCP request handling and background batch jobs,
    so a shared connection would be a thread-affinity bug waiting to happen.
    WAL mode keeps readers from blocking the writer.
    """
    _ensure_schema()
    conn = sqlite3.connect(str(db_path()), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "chat_id": row["chat_id"],
        "message_id": row["message_id"],
        "transcript": row["transcript"],
        "engine": row["engine"],
        "model": row["model"],
        "language": row["language"],
        "duration_s": row["duration_s"],
        "created_at": row["created_at"],
    }


def get(chat_id: Any, message_id: Any) -> Optional[Dict[str, Any]]:
    """Return the cached transcript record for one message, or None."""
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM transcripts WHERE chat_id = ? AND message_id = ?",
            (str(chat_id), str(message_id)),
        ).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def get_many(chat_id: Any, message_ids: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """Bulk lookup within one chat, keyed by message_id.

    One query per page rather than one per message, so annotating a whole
    ``list_messages`` result costs a single round trip.
    """
    ids = [str(m) for m in message_ids]
    if not ids:
        return {}
    conn = _connect()
    try:
        out: Dict[str, Dict[str, Any]] = {}
        # Chunked to stay under SQLite's bound-variable limit on large pages.
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT * FROM transcripts WHERE chat_id = ? "
                f"AND message_id IN ({placeholders})",
                [str(chat_id), *chunk],
            ).fetchall()
            for row in rows:
                out[row["message_id"]] = _row_to_dict(row)
        return out
    finally:
        conn.close()


def put(
    chat_id: Any,
    message_id: Any,
    transcript: str,
    engine: str,
    model: Optional[str] = None,
    language: Optional[str] = None,
    duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Insert or overwrite one transcript.

    Written once per message as a batch job progresses, so an interrupted job
    keeps everything it had already finished.
    """
    record = {
        "chat_id": str(chat_id),
        "message_id": str(message_id),
        "transcript": transcript,
        "engine": engine,
        "model": model,
        "language": language,
        "duration_s": duration_s,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    conn = _connect()
    try:
        conn.execute(
            """
            INSERT INTO transcripts
                (chat_id, message_id, transcript, engine, model, language,
                 duration_s, created_at)
            VALUES (:chat_id, :message_id, :transcript, :engine, :model,
                    :language, :duration_s, :created_at)
            ON CONFLICT(chat_id, message_id) DO UPDATE SET
                transcript = excluded.transcript,
                engine     = excluded.engine,
                model      = excluded.model,
                language   = excluded.language,
                duration_s = excluded.duration_s,
                created_at = excluded.created_at
            """,
            record,
        )
        conn.commit()
    finally:
        conn.close()
    return record


def list_for_chat(chat_id: Any) -> List[Dict[str, Any]]:
    """Every cached transcript for a chat, oldest cached first."""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM transcripts WHERE chat_id = ? ORDER BY created_at",
            (str(chat_id),),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()
