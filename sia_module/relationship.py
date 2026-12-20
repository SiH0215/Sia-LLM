"""Durable pending turns and relationship ledger, independent of Mem0 deduplication."""
import json
from datetime import datetime

from .gemma import complete, prompt_token_count, CONTEXT_SIZE
from .database import saved_state
from .relationship_events import INITIAL, MOOD_ONLY, RULES, apply, parse
from . import mood

SCHEMA = """
CREATE TABLE IF NOT EXISTS relation_base(
    id INTEGER PRIMARY KEY, day TEXT, scores TEXT, earned TEXT
);
CREATE TABLE IF NOT EXISTS relation_pending(
    answer INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    question INTEGER REFERENCES messages(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS relation_events(
    answer INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    day TEXT NOT NULL, kind TEXT NOT NULL, scores TEXT NOT NULL, earned TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS relation_days ON relation_events(day,answer);
"""


def latest(db):
    row = db.execute("SELECT scores FROM relation_events ORDER BY answer DESC LIMIT 1").fetchone()
    if not row:
        row = db.execute("SELECT scores FROM relation_base WHERE id=1").fetchone()
    return json.loads(row[0]) if row else list(INITIAL)


def saved_scores(path):
    return saved_state(path, latest, lambda: list(INITIAL))


class Relationship:
    def __init__(self, db, url, notify, warn):
        self.db, self.url = db, url
        self.notify, self.warn = notify, warn
        self.scores = latest(db)
        self.on_mood = lambda state: None
        notify(self.scores[:])

    def analyze(self, rows):
        previous = self.db.execute("""
            SELECT role, content FROM messages WHERE session_id=? AND id < (
                SELECT question FROM relation_pending WHERE answer=?
            ) ORDER BY id DESC LIMIT 4
        """, (rows[0][1], rows[0][0])).fetchall()
        context = "\n".join(f"{role}: {text[-120:]}" for role, text in reversed(previous))
        limit = 600
        while True:
            parts = [f"{i}. 사용자: {user[:limit]}\n시아: {answer[:limit]}"
                     for i, (_, _, user, answer, _) in enumerate(rows, 1)]
            if context:
                parts.insert(0, "이전 맥락(채점 제외):\n" + context + "\n새 평가 대상:")
            messages = [{"role": "system", "content": RULES},
                        {"role": "user", "content": "\n".join(parts)}]
            if prompt_token_count(self.url, messages) <= CONTEXT_SIZE - 528:
                break
            limit //= 2
            if limit < 16:
                raise ValueError("관계 분석 입력 한도 초과")
        raw = complete(self.url, messages, temperature=0, max_tokens=512,
                       response_format={"type": "json_object"})
        return parse(raw, len(rows))

    def flush(self, final=False):
        try:
            while True:
                rows = self.db.execute("""
                    SELECT a.id,a.session_id,q.content,a.content,a.created_at
                    FROM relation_pending p JOIN messages a ON a.id=p.answer
                    JOIN messages q ON q.id=p.question ORDER BY p.answer LIMIT 11
                """).fetchall()
                if not rows or (not final and len(rows)<10 and rows[0][1]==rows[-1][1]):
                    return
                batch = [r for r in rows[:10] if r[1]==rows[0][1]]
                events = self.analyze(batch)
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    removed = self.db.executemany("DELETE FROM relation_pending WHERE answer=?",
                                                  [(row[0],) for row in batch])
                    if removed.rowcount != len(batch):
                        raise RuntimeError("이미 처리된 대화입니다.")
                    scores = latest(self.db)
                    mood.apply_events(self.db, events, batch)
                    for turn, kind in events:
                        if kind in MOOD_ONLY:
                            continue
                        mid, _, _, _, stamp = batch[turn-1]
                        day = datetime.fromisoformat(stamp).astimezone().date().isoformat()
                        last = self.db.execute(
                            "SELECT earned FROM relation_events WHERE day=? ORDER BY answer DESC LIMIT 1",
                            (day,)).fetchone()
                        if not last:
                            last = self.db.execute("SELECT earned FROM relation_base WHERE day=?", (day,)).fetchone()
                        earned = json.loads(last[0]) if last else [0.] * 4
                        apply(scores, earned, kind)
                        self.db.execute("INSERT INTO relation_events VALUES (?,?,?,?,?)",
                                        (mid, day, kind, json.dumps(scores), json.dumps(earned)))
                self.scores = scores
                self.on_mood(mood.current(self.db))
                self.notify(scores[:])
        except Exception as error:
            self.warn(f"관계 분석을 다음 처리 시점으로 미룹니다. {error}")
