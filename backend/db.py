import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from .config import DATABASE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER NOT NULL, uploaded_at TEXT NOT NULL, status TEXT NOT NULL, chunks INTEGER NOT NULL DEFAULT 0, content TEXT NOT NULL, fictional INTEGER NOT NULL DEFAULT 0, indexed_at TEXT, embedding_model TEXT, indexing_error TEXT);
CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]', confidence REAL, escalated INTEGER NOT NULL DEFAULT 0, latency_ms REAL, tokens_in INTEGER NOT NULL DEFAULT 0, tokens_out INTEGER NOT NULL DEFAULT 0, model TEXT NOT NULL DEFAULT '', FOREIGN KEY(conversation_id) REFERENCES conversations(id));
CREATE TABLE IF NOT EXISTS evaluations(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, created_at TEXT NOT NULL, total INTEGER NOT NULL, passed INTEGER NOT NULL, failed INTEGER NOT NULL, escalated INTEGER NOT NULL, duration_ms REAL NOT NULL, details TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS escalations(id TEXT PRIMARY KEY, question TEXT NOT NULL, category TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL, priority TEXT NOT NULL, status TEXT NOT NULL, assignee TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '', response TEXT NOT NULL DEFAULT '', conversation_id TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL, helpful INTEGER NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('employee','hr_specialist','administrator')), active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS app_settings(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS claim_audits(id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL, claim TEXT NOT NULL, verdict TEXT NOT NULL CHECK(verdict IN ('supported','unsupported','incorrect','uncertain','requires_review')), auditor_email TEXT NOT NULL, created_at TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '', UNIQUE(message_id,claim), FOREIGN KEY(message_id) REFERENCES messages(id));
"""

@contextmanager
def connect():
    con = sqlite3.connect(DATABASE_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()

def init_db():
    with connect() as con:
        con.executescript(SCHEMA)
        # Additive migrations preserve existing SQLite rows and leave legacy
        # conversations unowned so they cannot leak into a newly authenticated account.
        for table, column in (("conversations", "owner_user_id"), ("escalations", "owner_user_id")):
            present = {r["name"] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in present:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
        document_columns={r["name"] for r in con.execute("PRAGMA table_info(documents)").fetchall()}
        for column in ("indexed_at", "embedding_model", "indexing_error"):
            if column not in document_columns:
                con.execute(f"ALTER TABLE documents ADD COLUMN {column} TEXT")
        audit_info=con.execute("PRAGMA table_info(claim_audits)").fetchall()
        audit_columns={r["name"] for r in audit_info}
        audit_sql=con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='claim_audits'").fetchone()[0]
        if "incorrect" not in audit_sql or "requires_review" not in audit_sql:
            con.execute("ALTER TABLE claim_audits RENAME TO claim_audits_legacy")
            con.execute("CREATE TABLE claim_audits(id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL, claim TEXT NOT NULL, verdict TEXT NOT NULL CHECK(verdict IN ('supported','unsupported','incorrect','uncertain','requires_review')), auditor_email TEXT NOT NULL, created_at TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '', UNIQUE(message_id,claim), FOREIGN KEY(message_id) REFERENCES messages(id))")
            legacy_columns={r["name"] for r in con.execute("PRAGMA table_info(claim_audits_legacy)").fetchall()}
            notes_expr="notes" if "notes" in legacy_columns else "''"
            con.execute(f"INSERT INTO claim_audits(id,message_id,claim,verdict,auditor_email,created_at,notes) SELECT id,message_id,claim,verdict,auditor_email,created_at,{notes_expr} FROM claim_audits_legacy")
            con.execute("DROP TABLE claim_audits_legacy")
        elif "notes" not in audit_columns:
            con.execute("ALTER TABLE claim_audits ADD COLUMN notes TEXT NOT NULL DEFAULT ''")

def now():
    return datetime.now(timezone.utc).isoformat()

def rows(query, args=()):
    with connect() as con:
        return [dict(r) for r in con.execute(query, args).fetchall()]

def row(query, args=()):
    with connect() as con:
        result = con.execute(query, args).fetchone()
        return dict(result) if result else None
