"""Tenant-scoped PostgreSQL storage for signed-in General Chat users."""

import threading
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


_schema_lock = threading.Lock()
_ready_databases = set()


@lru_cache(maxsize=4)
def _pool(dsn):
    return ConnectionPool(conninfo=dsn, min_size=1, max_size=10,
                          kwargs={"row_factory": dict_row}, open=True)


def initialize(dsn):
    if dsn in _ready_databases:
        return
    with _schema_lock:
        if dsn in _ready_databases:
            return
        with _pool(dsn).connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_conversations (
                    user_id TEXT NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (user_id, id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_messages (
                    user_id TEXT NOT NULL, id TEXT NOT NULL, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL, citations TEXT NOT NULL DEFAULT '{}',
                    created_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (user_id, id),
                    FOREIGN KEY (user_id, conversation_id)
                        REFERENCES dm_conversations (user_id, id) ON DELETE CASCADE
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS dm_messages_by_chat ON dm_messages (user_id, conversation_id, created_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_sources (
                    user_id TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL,
                    content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (user_id, id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_notes (
                    user_id TEXT NOT NULL, id TEXT NOT NULL, content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (user_id, id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_skills (
                    user_id TEXT NOT NULL, id TEXT NOT NULL, raw TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (user_id, id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dm_daily_usage (
                    user_id TEXT NOT NULL, day DATE NOT NULL, requests INTEGER NOT NULL,
                    PRIMARY KEY (user_id, day)
                )
            """)
        _ready_databases.add(dsn)


class UserWorkspace:
    """All reads and writes are constrained to one verified OIDC account ID."""

    def __init__(self, user_id, dsn):
        if not isinstance(user_id, str) or len(user_id) != 64 or not all(c in "0123456789abcdef" for c in user_id):
            raise ValueError("Invalid account ID")
        if not isinstance(dsn, str) or not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgreSQL connection is not configured")
        self.user_id = user_id
        self.dsn = dsn
        initialize(dsn)

    def _connect(self):
        return _pool(self.dsn).connection()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc)

    def create_conversation(self):
        identifier = uuid.uuid4().hex
        stamp = self._now()
        with self._connect() as db:
            db.execute("INSERT INTO dm_conversations (user_id,id,title,created_at,updated_at) VALUES (%s,%s,%s,%s,%s)",
                       (self.user_id, identifier, "New chat", stamp, stamp))
        return identifier

    def list_conversations(self, query=""):
        with self._connect() as db:
            if query:
                rows = db.execute("""SELECT c.* FROM dm_conversations c
                    WHERE c.user_id=%s AND (c.title ILIKE %s OR EXISTS (
                        SELECT 1 FROM dm_messages m WHERE m.user_id=c.user_id
                        AND m.conversation_id=c.id AND m.content ILIKE %s))
                    ORDER BY c.updated_at DESC LIMIT 50""",
                    (self.user_id, f"%{query[:200]}%", f"%{query[:200]}%")).fetchall()
            else:
                rows = db.execute("SELECT * FROM dm_conversations WHERE user_id=%s ORDER BY updated_at DESC LIMIT 50",
                                  (self.user_id,)).fetchall()
        return rows

    def get_messages(self, conversation_id):
        with self._connect() as db:
            rows = db.execute("""SELECT * FROM dm_messages WHERE user_id=%s AND conversation_id=%s
                                 ORDER BY created_at, id""", (self.user_id, conversation_id)).fetchall()
        return rows

    def add_message(self, conversation_id, role, content, citations="{}"):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role")
        stamp = self._now()
        with self._connect() as db:
            db.execute("""INSERT INTO dm_messages (user_id,id,conversation_id,role,content,citations,created_at)
                          VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                       (self.user_id, uuid.uuid4().hex, conversation_id, role, content, citations, stamp))
            if role == "user":
                db.execute("""UPDATE dm_conversations SET title=CASE WHEN title='New chat' THEN %s ELSE title END,
                              updated_at=%s WHERE user_id=%s AND id=%s""",
                           (content[:64].replace("\n", " "), stamp, self.user_id, conversation_id))
            else:
                db.execute("UPDATE dm_conversations SET updated_at=%s WHERE user_id=%s AND id=%s",
                           (stamp, self.user_id, conversation_id))

    def delete_conversation(self, identifier):
        with self._connect() as db:
            db.execute("DELETE FROM dm_conversations WHERE user_id=%s AND id=%s", (self.user_id, identifier))

    def clear_conversations(self):
        with self._connect() as db:
            deleted = db.execute("DELETE FROM dm_conversations WHERE user_id=%s", (self.user_id,))
            return deleted.rowcount

    def purge_expired_conversations(self, days=30):
        if days < 1:
            raise ValueError("Retention must be at least one day")
        cutoff = self._now() - timedelta(days=days)
        with self._connect() as db:
            deleted = db.execute("DELETE FROM dm_conversations WHERE user_id=%s AND updated_at < %s",
                                 (self.user_id, cutoff))
            return deleted.rowcount

    def list_items(self, table):
        if table not in ("sources", "notes"):
            raise ValueError("Invalid table")
        with self._connect() as db:
            return db.execute(f"SELECT * FROM dm_{table} WHERE user_id=%s ORDER BY created_at DESC LIMIT 100",
                              (self.user_id,)).fetchall()

    def add_source(self, name, content):
        if not content.strip():
            raise ValueError("No extractable text found in the file")
        identifier = uuid.uuid4().hex
        with self._connect() as db:
            count = db.execute("SELECT count(*) AS total FROM dm_sources WHERE user_id=%s", (self.user_id,)).fetchone()["total"]
            if count >= 100:
                raise ValueError("Knowledge source limit reached")
            db.execute("INSERT INTO dm_sources (user_id,id,name,content,created_at) VALUES (%s,%s,%s,%s,%s)",
                       (self.user_id, identifier, name[:255], content[:500_000], self._now()))
        return identifier

    def add_note(self, content):
        if not content.strip():
            raise ValueError("Note cannot be empty")
        identifier = uuid.uuid4().hex
        with self._connect() as db:
            count = db.execute("SELECT count(*) AS total FROM dm_notes WHERE user_id=%s", (self.user_id,)).fetchone()["total"]
            if count >= 100:
                raise ValueError("Note limit reached")
            db.execute("INSERT INTO dm_notes (user_id,id,content,created_at) VALUES (%s,%s,%s,%s)",
                       (self.user_id, identifier, content.strip()[:1000], self._now()))
        return identifier

    def delete_item(self, table, identifier):
        if table not in ("sources", "notes"):
            raise ValueError("Invalid table")
        with self._connect() as db:
            db.execute(f"DELETE FROM dm_{table} WHERE user_id=%s AND id=%s", (self.user_id, identifier))

    def list_skill_files(self):
        with self._connect() as db:
            return db.execute("SELECT id,raw FROM dm_skills WHERE user_id=%s ORDER BY updated_at DESC LIMIT 50",
                              (self.user_id,)).fetchall()

    def save_skill_file(self, slug, raw, *, overwrite=False):
        with self._connect() as db:
            if overwrite:
                result = db.execute("UPDATE dm_skills SET raw=%s,updated_at=%s WHERE user_id=%s AND id=%s",
                                    (raw, self._now(), self.user_id, slug))
                if result.rowcount != 1:
                    raise ValueError("Skill not found")
            else:
                count = db.execute("SELECT count(*) AS total FROM dm_skills WHERE user_id=%s", (self.user_id,)).fetchone()["total"]
                if count >= 50:
                    raise ValueError("Skill limit reached")
                db.execute("INSERT INTO dm_skills (user_id,id,raw,updated_at) VALUES (%s,%s,%s,%s)",
                           (self.user_id, slug, raw, self._now()))

    def delete_skill_file(self, slug):
        with self._connect() as db:
            db.execute("DELETE FROM dm_skills WHERE user_id=%s AND id=%s", (self.user_id, slug))

    def delete_all_data(self):
        """Remove this account's workspace records in one transaction."""
        with self._connect() as db:
            db.execute("DELETE FROM dm_conversations WHERE user_id=%s", (self.user_id,))
            db.execute("DELETE FROM dm_sources WHERE user_id=%s", (self.user_id,))
            db.execute("DELETE FROM dm_notes WHERE user_id=%s", (self.user_id,))
            db.execute("DELETE FROM dm_skills WHERE user_id=%s", (self.user_id,))
            db.execute("DELETE FROM dm_daily_usage WHERE user_id=%s", (self.user_id,))

    def reserve_chat_request(self, daily_limit=50):
        """Atomically count a public model request against this account's UTC day."""
        if not 1 <= daily_limit <= 10000:
            raise ValueError("Invalid daily chat limit")
        with self._connect() as db:
            row = db.execute("""INSERT INTO dm_daily_usage (user_id,day,requests) VALUES (%s,%s,1)
                ON CONFLICT (user_id,day) DO UPDATE SET requests=dm_daily_usage.requests+1
                WHERE dm_daily_usage.requests < %s RETURNING requests""",
                (self.user_id, self._now().date(), daily_limit)).fetchone()
        if row is None:
            raise ValueError("Daily chat limit reached. Please try again tomorrow.")
        return row["requests"]
