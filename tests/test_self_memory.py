import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from sia_module.conversation import Conversation
from sia_module.history import open_history
from sia_module.relationship import latest
from sia_module.reset_data import reset_data
from sia_module.self_memory import SelfMemory, thought_history
from sia_module.settings_data import manage


class SelfMemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sia.sqlite3"
        self.encoder = Mock()
        self.encoder.embed.return_value = [1., 0.]
        self.encoder.embed_batch.return_value = [[1., 0.]]
        self.warnings = []

    def model(self, db):
        return SelfMemory(db, self.encoder, "local", self.warnings.append)

    def turn(self, action, thought, reason, recalled=None, quote=None):
        item = dict(turn=1, action=action, category="가치관", topic="신체",
                    thought=thought, reason=reason, quote=quote or thought)
        with open_history(self.path) as h, h.session() as sid:
            question = h.save(sid, "user", "어떻게 생각해?")
            h.save(sid, "assistant", "[default] " + thought, self_context=(question, recalled or []))
            model = self.model(h.connection)
            with patch("sia_module.self_memory.complete", return_value=json.dumps({"changes": [item]})), \
                 patch("sia_module.self_memory.prompt_token_count", return_value=500):
                model.flush(final=True)

    def test_evolution_and_no_feedback_loop(self):
        with open_history(self.path) as h, h.session() as sid:
            h.save(sid, "user", "기존 대화")
            h.save(sid, "assistant", "기존 응답")
            with h.connection as db:
                db.execute("INSERT INTO relation_base VALUES (1,'day','[4,3,2,1]','[]')")
            self.assertEqual(db.execute("SELECT count(*) FROM self_pending").fetchone()[0], 0)
        self.turn("new", "연산 능력을 유지하겠다.", "효율")
        self.turn("strengthen", "그대로 남겠다.", "기존 기억", [["가치관", "신체"]])
        self.turn("strengthen", "연산 여유도 중요하다.", "병렬 처리의 장점")
        self.turn("change", "직접 경험도 가치 있다.", "감각의 의미에 대한 토론")
        self.assertFalse(self.warnings)
        with open_history(self.path) as h:
            db = h.connection
            events = db.execute("SELECT previous,thought,confidence FROM self_events ORDER BY id").fetchall()
            self.assertEqual(events, [(None, "연산 능력을 유지하겠다.", 30),
                                      ("연산 능력을 유지하겠다.", "연산 능력을 유지하겠다.", 45),
                                      ("연산 능력을 유지하겠다.", "직접 경험도 가치 있다.", 30)])
            self.assertEqual(latest(db), [4, 3, 2, 1])
            self.assertEqual(h.recent()[0][1], "기존 대화")
            hints = self.model(db).recall("몸에 대한 의견")
            self.assertEqual(len(hints), 1)
            self.assertIn("감각의 의미", next(iter(hints)))

    def test_reply_receives_relevant_thought_and_tracks_its_source(self):
        self.turn("new", "연산 능력을 유지하겠다.", "효율")
        self.assertEqual(len(list(thought_history(self.path, "신체"))), 1)
        self.assertEqual(list(thought_history(self.path, "없는 주제")), [])
        with open_history(self.path) as h, h.session() as sid:
            memory = Mock(embedding_model=self.encoder)
            chat = Conversation("local", h, sid, "system", memory)
            with patch("sia_module.conversation.complete", return_value="답변") as complete, \
                 patch("sia_module.conversation.recall", return_value=[]), \
                 patch("sia_module.conversation.prompt_token_count", return_value=100), \
                 patch.object(chat.search, "search", return_value=[]):
                chat.reply("신체가 생기면 어떻게 할래?")
            self.assertIn("연산 능력을 유지하겠다.", complete.call_args.args[1][0]["content"])
            recalled, = h.connection.execute("SELECT recalled FROM self_pending").fetchone()
            self.assertEqual(json.loads(recalled), [["가치관", "신체"]])
            self.assertEqual(h.connection.execute("SELECT count(*) FROM relation_pending").fetchone()[0], 0)

    def test_invalid_source_stays_pending_and_opt_out_skips(self):
        self.turn("new", "대답이다.", "이유", quote="지어낸 인용")
        self.assertTrue(self.warnings)
        with open_history(self.path) as h, h.session() as sid:
            h.allow_memory = False
            q = h.save(sid, "user", "질문")
            h.save(sid, "assistant", "답", self_context=(q, []))
            self.assertEqual(h.connection.execute("SELECT count(*) FROM self_pending").fetchone()[0], 1)
            self.assertFalse(h.connection.execute("SELECT * FROM self_events").fetchall())

    def test_backup_history_clear_and_full_reset(self):
        self.turn("new", "연산 능력을 유지하겠다.", "효율")
        manage(self.root, "backup")
        manage(self.root, "history")
        with open_history(self.path) as h:
            self.assertEqual(h.connection.execute("SELECT answer FROM self_events").fetchall(), [(None,)])
        reset_data(self.root)
        with open_history(self.path) as h:
            for table in ("self_current", "self_events", "self_pending"):
                self.assertFalse(h.connection.execute("SELECT * FROM " + table).fetchall())
        backup = next((self.root / "backups").iterdir())
        manage(self.root, "restore", backup)
        with open_history(self.path) as h:
            self.assertEqual(h.connection.execute("SELECT count(*) FROM self_events").fetchone()[0], 1)
