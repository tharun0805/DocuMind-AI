"""Account-scoped storage for custom Skills only."""

import re
import threading
from datetime import datetime, timezone
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


_schema_lock = threading.Lock()
_ready_databases = set()
_account_pattern = re.compile(r"^[0-9a-f]{64}$")
_slug_pattern = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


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
            db.execute("""CREATE TABLE IF NOT EXISTS dm_skills (
                user_id TEXT NOT NULL, id TEXT NOT NULL, raw TEXT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (user_id, id)
            )""")
        _ready_databases.add(dsn)


class UserWorkspace:
    """Store only SKILL.md content under the verified OIDC account ID."""

    def __init__(self, user_id, dsn):
        if not isinstance(user_id, str) or not _account_pattern.fullmatch(user_id):
            raise ValueError("Invalid account ID")
        if not isinstance(dsn, str) or not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgreSQL connection is not configured")
        self.user_id = user_id
        self.dsn = dsn
        initialize(dsn)

    def _connect(self):
        return _pool(self.dsn).connection()

    def list_skill_files(self):
        with self._connect() as db:
            return db.execute("SELECT id,raw FROM dm_skills WHERE user_id=%s ORDER BY updated_at DESC LIMIT 50",
                              (self.user_id,)).fetchall()

    def save_skill_file(self, slug, raw, *, overwrite=False):
        if not isinstance(slug, str) or not _slug_pattern.fullmatch(slug):
            raise ValueError("Invalid skill name")
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 16_384:
            raise ValueError("Skill must be smaller than 16 KB")
        now = datetime.now(timezone.utc)
        with self._connect() as db:
            if overwrite:
                result = db.execute("UPDATE dm_skills SET raw=%s,updated_at=%s WHERE user_id=%s AND id=%s",
                                    (raw, now, self.user_id, slug))
                if result.rowcount != 1:
                    raise ValueError("Skill not found")
            else:
                count = db.execute("SELECT count(*) AS total FROM dm_skills WHERE user_id=%s",
                                   (self.user_id,)).fetchone()["total"]
                if count >= 50:
                    raise ValueError("Skill limit reached")
                db.execute("INSERT INTO dm_skills (user_id,id,raw,updated_at) VALUES (%s,%s,%s,%s)",
                           (self.user_id, slug, raw, now))

    def delete_skill_file(self, slug):
        with self._connect() as db:
            db.execute("DELETE FROM dm_skills WHERE user_id=%s AND id=%s", (self.user_id, slug))

    def delete_all_data(self):
        """Delete Skills and any account data left by an earlier app version."""
        with self._connect() as db:
            db.execute("DELETE FROM dm_skills WHERE user_id=%s", (self.user_id,))
            for table in ("dm_messages", "dm_conversations", "dm_sources", "dm_notes", "dm_daily_usage"):
                if db.execute("SELECT to_regclass(%s) AS name", (table,)).fetchone()["name"]:
                    from psycopg import sql
                    db.execute(sql.SQL("DELETE FROM {} WHERE user_id=%s").format(sql.Identifier(table)),
                               (self.user_id,))
