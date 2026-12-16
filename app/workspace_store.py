"""SQLite storage for the local general chat workspace.

This store is intentionally single-tenant. Deploy behind authentication before
using it for multiple people or storing confidential material.
"""

import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


DB_PATH = Path(os.getenv("DOCUMIND_DATA_DIR", "data")) / "workspace.sqlite3"


@contextmanager
def connect(path=None):
    target = Path(path or DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(target, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=15000")
    db.execute("PRAGMA secure_delete=ON")
    try:
        yield db
        db.commit()
    finally:
        db.close()


def initialize(path=None):
    with connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                content TEXT NOT NULL, citations TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, created_at);
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY, content TEXT NOT NULL, created_at TEXT NOT NULL
            );
        """)


def now():
    return datetime.now(timezone.utc).isoformat()


def create_conversation(path=None):
    identifier = uuid.uuid4().hex
    stamp = now()
    with connect(path) as db:
        db.execute("INSERT INTO conversations VALUES (?,?,?,?)", (identifier, "New chat", stamp, stamp))
    return identifier


def list_conversations(query="", path=None):
    with connect(path) as db:
        if query:
            rows = db.execute("""SELECT DISTINCT c.* FROM conversations c
                LEFT JOIN messages m ON m.conversation_id=c.id
                WHERE c.title LIKE ? OR m.content LIKE ? ORDER BY c.updated_at DESC""",
                (f"%{query}%", f"%{query}%")).fetchall()
        else:
            rows = db.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
    return [dict(row) for row in rows]


def get_messages(conversation_id, path=None):
    with connect(path) as db:
        rows = db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at, rowid",
                          (conversation_id,)).fetchall()
    return [dict(row) for row in rows]


def add_message(conversation_id, role, content, citations="[]", path=None):
    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role")
    stamp = now()
    with connect(path) as db:
        db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)",
                   (uuid.uuid4().hex, conversation_id, role, content, citations, stamp))
        if role == "user":
            db.execute("UPDATE conversations SET title=CASE WHEN title='New chat' THEN ? ELSE title END, updated_at=? WHERE id=?",
                       (content[:64].replace("\n", " "), stamp, conversation_id))
        else:
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (stamp, conversation_id))


def delete_conversation(identifier, path=None):
    with connect(path) as db:
        db.execute("DELETE FROM conversations WHERE id=?", (identifier,))


def clear_conversations(path=None):
    """Delete saved chats, without touching uploaded sources or notes."""
    with connect(path) as db:
        count = db.execute("SELECT count(*) FROM conversations").fetchone()[0]
        db.execute("DELETE FROM conversations")
    if count:
        _compact(path)
    return count


def purge_expired_conversations(days=30, path=None):
    if days < 1:
        raise ValueError("Retention must be at least one day")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with connect(path) as db:
        count = db.execute("SELECT count(*) FROM conversations WHERE updated_at < ?", (cutoff,)).fetchone()[0]
        db.execute("DELETE FROM conversations WHERE updated_at < ?", (cutoff,))
    if count:
        _compact(path)
    return count


def _compact(path=None):
    with connect(path) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("VACUUM")


def list_items(table, path=None):
    if table not in ("sources", "notes"):
        raise ValueError("Invalid table")
    with connect(path) as db:
        rows = db.execute(f"SELECT * FROM {table} ORDER BY created_at DESC").fetchall()
    return [dict(row) for row in rows]


def add_source(name, content, path=None):
    if not content.strip():
        raise ValueError("No extractable text found in the file")
    identifier = uuid.uuid4().hex
    with connect(path) as db:
        db.execute("INSERT INTO sources VALUES (?,?,?,?)", (identifier, name, content, now()))
    return identifier


def add_note(content, path=None):
    if not content.strip():
        raise ValueError("Note cannot be empty")
    identifier = uuid.uuid4().hex
    with connect(path) as db:
        db.execute("INSERT INTO notes VALUES (?,?,?)", (identifier, content.strip(), now()))
    return identifier


def delete_item(table, identifier, path=None):
    if table not in ("sources", "notes"):
        raise ValueError("Invalid table")
    with connect(path) as db:
        db.execute(f"DELETE FROM {table} WHERE id=?", (identifier,))
