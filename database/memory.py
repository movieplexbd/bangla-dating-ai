"""
SQLite Memory System — conversation history, user memory, context retrieval.
"""

import sqlite3
import json
import time
import os
from typing import List, Dict, Optional, Any


DB_PATH = os.environ.get('DB_PATH', 'database/bangla_ai.db')


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def init_db():
    """Initialize all tables."""
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            created_at REAL DEFAULT (unixepoch('now')),
            title TEXT DEFAULT 'নতুন কথোপকথন',
            is_active INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
            content TEXT NOT NULL,
            timestamp REAL DEFAULT (unixepoch('now')),
            tokens_used INTEGER DEFAULT 0,
            metadata TEXT DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS user_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at REAL DEFAULT (unixepoch('now')),
            UNIQUE(session_id, key)
        );

        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            size_bytes INTEGER DEFAULT 0,
            line_count INTEGER DEFAULT 0,
            uploaded_at REAL DEFAULT (unixepoch('now')),
            status TEXT DEFAULT 'ready',
            stats TEXT DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_name TEXT NOT NULL,
            model_config TEXT NOT NULL,
            dataset_id INTEGER REFERENCES datasets(id),
            started_at REAL DEFAULT (unixepoch('now')),
            ended_at REAL,
            status TEXT DEFAULT 'pending',
            current_epoch INTEGER DEFAULT 0,
            total_epochs INTEGER DEFAULT 0,
            current_loss REAL DEFAULT 0,
            best_loss REAL DEFAULT 9999,
            log_path TEXT,
            checkpoint_path TEXT
        );

        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            model_path TEXT NOT NULL,
            tokenizer_path TEXT,
            training_run_id INTEGER REFERENCES training_runs(id),
            created_at REAL DEFAULT (unixepoch('now')),
            vocab_size INTEGER DEFAULT 0,
            num_parameters INTEGER DEFAULT 0,
            config TEXT DEFAULT '{}',
            is_active INTEGER DEFAULT 0,
            description TEXT DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
        CREATE INDEX IF NOT EXISTS idx_messages_time ON messages(timestamp);
        CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id);
        CREATE INDEX IF NOT EXISTS idx_user_memory_session ON user_memory(session_id);
    """)

    conn.commit()
    conn.close()
    print("[DB] Initialized.")


# ─────────────────────────── Conversation ────────────────────────────────────

def create_conversation(session_id: str, title: str = 'নতুন কথোপকথন') -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO conversations (session_id, title) VALUES (?, ?)",
        (session_id, title)
    )
    conv_id = cur.lastrowid
    conn.commit()
    conn.close()
    return conv_id


def get_or_create_conversation(session_id: str) -> int:
    conn = get_connection()
    row = conn.execute(
        "SELECT id FROM conversations WHERE session_id=? AND is_active=1 ORDER BY created_at DESC LIMIT 1",
        (session_id,)
    ).fetchone()
    conn.close()
    if row:
        return row['id']
    return create_conversation(session_id)


def add_message(conversation_id: int, role: str, content: str,
                tokens_used: int = 0, metadata: dict = None) -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, tokens_used, metadata) VALUES (?,?,?,?,?)",
        (conversation_id, role, content, tokens_used, json.dumps(metadata or {}))
    )
    msg_id = cur.lastrowid
    conn.commit()
    conn.close()
    return msg_id


def get_conversation_history(conversation_id: int, limit: int = 20) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT role, content, timestamp FROM messages WHERE conversation_id=? ORDER BY timestamp DESC LIMIT ?",
        (conversation_id, limit)
    ).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def list_conversations(session_id: str) -> List[Dict]:
    conn = get_connection()
    rows = conn.execute(
        """SELECT c.id, c.title, c.created_at,
           (SELECT content FROM messages WHERE conversation_id=c.id ORDER BY timestamp DESC LIMIT 1) as last_msg
           FROM conversations c WHERE c.session_id=? ORDER BY c.created_at DESC""",
        (session_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_conversation(conversation_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
    conn.commit()
    conn.close()


# ─────────────────────────── User Memory ────────────────────────────────────

def set_memory(session_id: str, key: str, value: Any):
    conn = get_connection()
    conn.execute(
        "INSERT INTO user_memory (session_id, key, value, updated_at) VALUES (?,?,?,?) "
        "ON CONFLICT(session_id, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (session_id, key, json.dumps(value), time.time())
    )
    conn.commit()
    conn.close()


def get_memory(session_id: str, key: str) -> Optional[Any]:
    conn = get_connection()
    row = conn.execute(
        "SELECT value FROM user_memory WHERE session_id=? AND key=?",
        (session_id, key)
    ).fetchone()
    conn.close()
    return json.loads(row['value']) if row else None


def get_all_memory(session_id: str) -> Dict[str, Any]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT key, value FROM user_memory WHERE session_id=?", (session_id,)
    ).fetchall()
    conn.close()
    return {r['key']: json.loads(r['value']) for r in rows}


# ─────────────────────────── Dataset ────────────────────────────────────────

def save_dataset_record(name: str, file_path: str, file_type: str,
                        size_bytes: int, line_count: int, stats: dict = None) -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO datasets (name, file_path, file_type, size_bytes, line_count, stats) VALUES (?,?,?,?,?,?)",
        (name, file_path, file_type, size_bytes, line_count, json.dumps(stats or {}))
    )
    ds_id = cur.lastrowid
    conn.commit()
    conn.close()
    return ds_id


def list_datasets() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM datasets ORDER BY uploaded_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_dataset(dataset_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
    conn.commit()
    conn.close()


# ─────────────────────────── Training Runs ──────────────────────────────────

def create_training_run(run_name: str, model_config: dict,
                        dataset_id: int, total_epochs: int) -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO training_runs (run_name, model_config, dataset_id, total_epochs, status) VALUES (?,?,?,?,'running')",
        (run_name, json.dumps(model_config), dataset_id, total_epochs)
    )
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    return run_id


def update_training_run(run_id: int, **kwargs):
    if not kwargs:
        return
    fields = ', '.join(f"{k}=?" for k in kwargs)
    values = list(kwargs.values()) + [run_id]
    conn = get_connection()
    conn.execute(f"UPDATE training_runs SET {fields} WHERE id=?", values)
    conn.commit()
    conn.close()


def get_training_run(run_id: int) -> Optional[Dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM training_runs WHERE id=?", (run_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_training_runs() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM training_runs ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─────────────────────────── Models ─────────────────────────────────────────

def save_model_record(name: str, model_path: str, tokenizer_path: str,
                      training_run_id: int, vocab_size: int,
                      num_parameters: int, config: dict, description: str = '') -> int:
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO models (name, model_path, tokenizer_path, training_run_id, vocab_size, num_parameters, config, description) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (name, model_path, tokenizer_path, training_run_id, vocab_size,
         num_parameters, json.dumps(config), description)
    )
    model_id = cur.lastrowid
    conn.commit()
    conn.close()
    return model_id


def set_active_model(model_id: int):
    conn = get_connection()
    conn.execute("UPDATE models SET is_active=0")
    conn.execute("UPDATE models SET is_active=1 WHERE id=?", (model_id,))
    conn.commit()
    conn.close()


def get_active_model() -> Optional[Dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM models WHERE is_active=1 LIMIT 1").fetchone()
    conn.close()
    return dict(row) if row else None


def list_models() -> List[Dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_model_record(model_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM models WHERE id=?", (model_id,))
    conn.commit()
    conn.close()
