import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteRepo:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.RLock()

    @contextmanager
    def _conn(self):
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def init_schema(self):
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    file_id TEXT PRIMARY KEY,
                    original_name TEXT NOT NULL,
                    mime_type TEXT,
                    size_bytes INTEGER,
                    sha256 TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    job_id TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL,
                    sheet_name TEXT,
                    row_index INTEGER,
                    text TEXT NOT NULL,
                    token_count INTEGER DEFAULT 0,
                    column_map_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(file_id) REFERENCES files(file_id) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS indexes (
                    index_version TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    build_time_ms INTEGER NOT NULL,
                    doc_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL DEFAULT 0,
                    message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_summaries (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            # Legacy tabular manifest (DuckDB experiment); drop if present.
            con.execute("DROP TABLE IF EXISTS file_sheets")

    def create_file(self, original_name: str, mime_type: str, size_bytes: int, sha256: str) -> str:
        file_id = str(uuid.uuid4())
        now = _utc_now_iso()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO files(file_id, original_name, mime_type, size_bytes, sha256, uploaded_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (file_id, original_name, mime_type, size_bytes, sha256, now, "queued"),
            )
        return file_id

    def set_file_job(self, file_id: str, job_id: str):
        with self._lock, self._conn() as con:
            con.execute("UPDATE files SET job_id = ? WHERE file_id = ?", (job_id, file_id))

    def set_file_status(self, file_id: str, status: str, error_message: Optional[str] = None):
        with self._lock, self._conn() as con:
            con.execute(
                "UPDATE files SET status = ?, error_message = ? WHERE file_id = ?",
                (status, error_message, file_id),
            )

    def list_files(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                """
                SELECT file_id, original_name, mime_type, size_bytes, sha256, uploaded_at, status, error_message, job_id
                FROM files ORDER BY uploaded_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_file(self, file_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM files WHERE file_id = ?", (file_id,)).fetchone()
            return dict(row) if row else None

    def delete_file_and_chunks(self, file_id: str):
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
            con.execute("DELETE FROM files WHERE file_id = ?", (file_id,))
            con.execute("DELETE FROM jobs WHERE file_id = ?", (file_id,))

    def replace_chunks_for_file(self, file_id: str, chunks: Iterable[Dict[str, Any]]):
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
            for chunk in chunks:
                con.execute(
                    """
                    INSERT INTO chunks(chunk_id, file_id, sheet_name, row_index, text, token_count, column_map_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk["chunk_id"],
                        file_id,
                        chunk.get("sheet_name"),
                        chunk.get("row_index"),
                        chunk["text"],
                        int(chunk.get("token_count", 0)),
                        json.dumps(chunk.get("column_map", {})),
                        _utc_now_iso(),
                    ),
                )

    def fetch_all_chunks(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                """
                SELECT c.chunk_id, c.file_id, f.original_name AS file_name,
                       c.sheet_name, c.row_index, c.text, c.token_count, c.column_map_json
                FROM chunks c
                JOIN files f ON f.file_id = c.file_id
                ORDER BY c.created_at ASC
                """
            ).fetchall()
            data = []
            for r in rows:
                item = dict(r)
                item["column_map"] = json.loads(item["column_map_json"] or "{}")
                data.append(item)
            return data

    def fetch_chunks_by_ids(self, chunk_ids: Iterable[str]) -> List[Dict[str, Any]]:
        ids = [str(i) for i in chunk_ids if i]
        if not ids:
            return []
        placeholders = ",".join(["?"] * len(ids))
        with self._lock, self._conn() as con:
            rows = con.execute(
                f"""
                SELECT c.chunk_id, c.file_id, f.original_name AS file_name,
                       c.sheet_name, c.row_index, c.text, c.token_count, c.column_map_json
                FROM chunks c
                JOIN files f ON f.file_id = c.file_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                tuple(ids),
            ).fetchall()
            data = []
            for r in rows:
                item = dict(r)
                item["column_map"] = json.loads(item["column_map_json"] or "{}")
                data.append(item)
            return data

    def has_chunks(self) -> bool:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT 1 AS ok FROM chunks LIMIT 1").fetchone()
            return bool(row)

    def upsert_job(self, job_id: str, file_id: str, status: str, progress: float = 0.0, message: str = ""):
        now = _utc_now_iso()
        with self._lock, self._conn() as con:
            existing = con.execute("SELECT job_id FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if existing:
                con.execute(
                    """
                    UPDATE jobs
                    SET status=?, progress=?, message=?, updated_at=?
                    WHERE job_id=?
                    """,
                    (status, progress, message, now, job_id),
                )
            else:
                con.execute(
                    """
                    INSERT INTO jobs(job_id, file_id, status, progress, message, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (job_id, file_id, status, progress, message, now, now),
                )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def write_index_metadata(self, embedding_model: str, dim: int, build_time_ms: int, doc_count: int):
        index_version = str(uuid.uuid4())
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO indexes(index_version, embedding_model, dim, build_time_ms, doc_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (index_version, embedding_model, dim, build_time_ms, doc_count, _utc_now_iso()),
            )

    def session_exists(self, session_id: str) -> bool:
        if not session_id or not str(session_id).strip():
            return False
        sid = str(session_id).strip()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT 1 FROM chat_sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            return row is not None

    def ensure_session(self, session_id: Optional[str] = None, title: Optional[str] = None) -> str:
        sid = session_id or str(uuid.uuid4())
        now = _utc_now_iso()
        with self._lock, self._conn() as con:
            row = con.execute("SELECT session_id FROM chat_sessions WHERE session_id = ?", (sid,)).fetchone()
            if row:
                con.execute("UPDATE chat_sessions SET updated_at=? WHERE session_id=?", (now, sid))
            else:
                con.execute(
                    """
                    INSERT INTO chat_sessions(session_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sid, title or "Chat Session", now, now),
                )
        return sid

    def append_message(self, session_id: str, role: str, content: str):
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO chat_messages(message_id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), session_id, role, content, _utc_now_iso()),
            )
            con.execute("UPDATE chat_sessions SET updated_at=? WHERE session_id=?", (_utc_now_iso(), session_id))

    def get_recent_messages(self, session_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                """
                SELECT role, content, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def count_messages(self, session_id: str) -> int:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) AS c FROM chat_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["c"]) if row else 0

    def get_summary(self, session_id: str) -> str:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT summary FROM chat_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return row["summary"] if row else ""

    def upsert_summary(self, session_id: str, summary: str):
        now = _utc_now_iso()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT session_id FROM chat_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row:
                con.execute(
                    "UPDATE chat_summaries SET summary = ?, updated_at = ? WHERE session_id = ?",
                    (summary, now, session_id),
                )
            else:
                con.execute(
                    """
                    INSERT INTO chat_summaries(session_id, summary, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (session_id, summary, now),
                )

    def clear_session_memory(self, session_id: str):
        now = _utc_now_iso()
        with self._lock, self._conn() as con:
            con.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            con.execute("DELETE FROM chat_summaries WHERE session_id = ?", (session_id,))
            con.execute("UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

