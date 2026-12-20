"""Retrieve original messages using Mem0's loaded CPU E5 encoder."""

from heapq import nlargest

from .history import assistant_context


class DialogueSearch:
    def __init__(self, connection, memory):
        self.db = connection
        self.encoder = memory.embedding_model
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS dialogue_e5_v1 (
                message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                vectors BLOB NOT NULL
            )
        """)

    def backfill(self, before, stop_event=None):
        import numpy as np

        while True:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError()
            rows = self.db.execute("""
                SELECT id, content FROM messages
                WHERE id < ? AND id NOT IN (SELECT message_id FROM dialogue_e5_v1)
                  AND memory_processed != 3
                  AND (role = 'user' OR EXISTS (
                      SELECT 1 FROM messages u WHERE u.session_id = messages.session_id
                      AND u.role = 'user' AND u.id < messages.id))
                ORDER BY id DESC LIMIT 16
            """, (before,)).fetchall()
            if not rows:
                return
            before = rows[-1][0]
            records = []
            passages = []
            for mid, text in rows:
                start = len(passages)
                passages.extend("passage: " + text[i:i+320]
                                for i in range(0, max(1, len(text)), 280))
                records.append((mid, start, len(passages)))
            vectors = np.asarray(self.encoder.embed_batch(passages), dtype="<f4")
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO dialogue_e5_v1 VALUES (?, ?)",
                    ((mid, vectors[a:b].tobytes()) for mid, a, b in records),
                )

    def search(self, query, before, after=0):
        import numpy as np

        if len(query.strip()) < 4:
            return []
        self.backfill(before)
        bounds = (after + 1, before - 1)
        # Do not hold a SQLite read cursor during CPU inference.
        within = "FROM dialogue_e5_v1 WHERE message_id BETWEEN ? AND ?"
        if not self.db.execute(f"SELECT 1 {within} LIMIT 1", bounds).fetchone():
            return []
        q = np.asarray(self.encoder.embed("query: " + query, "search"), dtype="<f4")
        q /= max(np.linalg.norm(q), 1e-9)

        def matches():
            for mid, blob in self.db.execute(f"SELECT message_id, vectors {within}", bounds):
                scores = np.frombuffer(blob, dtype="<f4").reshape(-1, q.size) @ q
                best = int(scores.argmax())
                if scores[best] >= 0.82:
                    yield float(scores[best]), mid, best * 280

        results = []
        used = set()
        # The first excerpt consumes at most three IDs, leaving a second match.
        for _, mid, offset in nlargest(4, matches()):
            if mid in used:
                continue
            context = self.db.execute("""
                SELECT id, role, content, created_at FROM messages
                WHERE session_id = (SELECT session_id FROM messages WHERE id = ?)
                  AND id BETWEEN ? AND ? ORDER BY id
            """, (mid, max(after + 1, mid - 1), min(before - 1, mid + 1))).fetchall()
            lines = []
            for key, role, text, date in context:
                if key in used:
                    continue
                used.add(key)
                pos = offset if key == mid else 0
                part = text[pos:pos + (320 if key == mid else 120)]
                if role == "assistant":
                    part = assistant_context(part)
                speaker = "사용자" if role == "user" else "시아"
                line = f"{date[:10]} {speaker}: {part}"
                if key == mid:
                    match = line
                lines.append(line)
            results.append(("\n".join(lines), match[:160]))
            if len(results) == 2:
                break
        return results
