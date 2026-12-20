import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import mood
from .database import read_only
from .self_memory import SCHEMA as SELF_SCHEMA
from .relationship import SCHEMA as RELATION_SCHEMA


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    emotion TEXT,
    created_at TEXT NOT NULL,
    memory_processed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS messages_by_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS pending_memory ON messages(session_id, id)
    WHERE role = 'user' AND memory_processed = 0;
CREATE INDEX IF NOT EXISTS pending_dialogue_memory ON messages(session_id, id)
    WHERE memory_processed < 2;
"""

EMOTION = re.compile(r"^\[([a-z]+)\]\s*")
PARAGRAPH = re.compile(r"(?:[ \t]*\r?\n){2,}")
REPEATED_TAG = re.compile(
    r"(\r?\n)[ \t]*\[(?:default|pleased|happy|excited|sad|angry|shame|surprised|teasing|contempt)\][ \t]*"
)


def assistant_context(text):
    """Keep generated text intact outside the model's conversation context."""
    if "\n" not in text or "```" in text:
        return text
    return REPEATED_TAG.sub(r"\1", PARAGRAPH.sub("\n", text))


def split_emotion(content):
    stripped = content.lstrip()
    match = EMOTION.match(stripped)
    return (match[1], stripped[match.end():]) if match else (None, content)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def history_page(connection, before, limit):
    condition = "WHERE id < ?" if before is not None else ""
    parameters = (before, limit + 1) if before is not None else (limit + 1,)
    rows = connection.execute(
        f"SELECT id, role, content, created_at FROM messages {condition} ORDER BY id DESC LIMIT ?",
        parameters,
    ).fetchall()
    page = rows[:limit]
    next_before = page[-1][0] if len(rows) > limit else None
    return [row[1:] for row in reversed(page)], next_before


def read_history(path, *, before=None, limit=48):
    if not path.is_file():
        return [], None
    with read_only(path) as connection:
        return history_page(connection, before, limit)


class History:
    def __init__(self, connection):
        self.connection = connection
        self.allow_memory = True
        self.connection.executescript(SCHEMA + RELATION_SCHEMA + mood.SCHEMA + SELF_SCHEMA)
        self.on_mood = lambda state: None

    @contextmanager
    def session(self):
        with self.connection:
            session_id = self.connection.execute(
                "INSERT INTO sessions (started_at) VALUES (?)", (utc_now(),)
            ).lastrowid
        try:
            yield session_id
        finally:
            with self.connection:
                self.connection.execute(
                    "UPDATE sessions SET ended_at = ? WHERE id = ?", (utc_now(), session_id)
                )

    def save(self, session_id, role, content, *, relation_question=None, self_context=None):
        emotion, content = split_emotion(content) if role == "assistant" else (None, content)
        with self.connection:
            # 3 excludes an opt-out session from future extraction and retrieval.
            mid = self.connection.execute(
                "INSERT INTO messages (session_id, role, content, emotion, created_at, memory_processed) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, role, content, emotion, utc_now(), 0 if self.allow_memory else 3),
            ).lastrowid
            if relation_question is not None:
                self.connection.execute("INSERT INTO relation_pending VALUES (?,?)", (mid, relation_question))
            if self.allow_memory and self_context is not None and role == "assistant":
                question, recalled = self_context
                self.connection.execute("INSERT INTO self_pending VALUES (?,?,?)",
                                        (mid, question, json.dumps(recalled, ensure_ascii=False)))
            if role == "assistant":
                state = mood.current(self.connection).react(emotion or "default")
                state.save(self.connection)
        if role == "assistant":
            self.on_mood(state)
        return mid

    def recent(self, limit=300):
        rows = self.connection.execute(
            "SELECT role, content, created_at FROM messages ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return list(reversed(rows))

    def page(self, *, before=None, limit=48):
        return history_page(self.connection, before, limit)

    def pending(self, session_id, *, previous=False, after=(0, 0), limit=-1):
        condition = "<" if previous else "="
        return self.connection.execute(
            f"""SELECT m.id, m.session_id, m.role, m.content, m.emotion, m.created_at
                FROM messages AS m
                WHERE m.session_id {condition} ? AND m.memory_processed < 2
                  AND (m.session_id, m.id) > (?, ?)
                  AND EXISTS (
                      SELECT 1 FROM messages AS u
                      WHERE u.session_id = m.session_id AND u.role = 'user'
                  )
                ORDER BY m.session_id, m.id LIMIT ?""", (session_id, *after, limit)
        )

    def pending_rows(self, session_id, *, previous=False):
        # Finish each read before writing extraction results to the same table.
        after = (0, 0)
        while True:
            rows = self.pending(session_id, previous=previous, after=after, limit=64).fetchall()
            yield from rows
            if len(rows) < 64:
                return
            after = rows[-1][1], rows[-1][0]

    def mark_processed(self, ids):
        with self.connection:
            self.connection.executemany(
                "UPDATE messages SET memory_processed = 2 WHERE id = ?", ((i,) for i in ids)
            )


@contextmanager
def open_history(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield History(connection)
    finally:
        connection.close()
