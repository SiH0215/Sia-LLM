import sqlite3
import subprocess
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from sia_module import session
from sia_module import private_session
from sia_module.history import open_history
from sia_module.relationship import latest


class TestPrivateSession(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        storage = patch.object(session, "STORAGE", self.root)
        storage.start()
        self.addCleanup(storage.stop)
        with open_history(session.history_path()) as h, h.session() as sid:
            h.save(sid, "user", "기존 대화")
            with h.connection as db:
                db.execute("INSERT INTO relation_base VALUES(1,'day','[4,3,2,1]','[]')")
                db.execute("""INSERT INTO self_events
                    (category,topic,action,thought,confidence,reason,occurred_at)
                    VALUES('취향','음악','new','재즈',30,'대화','2026-12-01')""")
        self.vector = self.root / "mem0" / "vectors" / "storage.sqlite"
        self.vector.parent.mkdir(parents=True)
        conn = sqlite3.connect(self.vector)
        conn.executescript("CREATE TABLE memories(text); INSERT INTO memories VALUES('기존 기억');")
        conn.close()
        self.original = self.contents()

    def test_crash_cleanup(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        temp = Path(sandbox.name)
        unrelated = temp / ("el-sia-test-" + "a" * 32)
        unrelated.mkdir()
        unrelated.with_suffix(".lease").write_bytes(b"unrelated")
        script = """
import os, sys
from pathlib import Path
from sia_module import private_session as p
p.gettempdir = lambda: sys.argv[1]
with p.test_storage(Path(sys.argv[2]), True) as root:
    print(root.name, flush=True)
    os._exit(0)
"""
        name = subprocess.check_output(
            [sys.executable, "-B", "-c", script, str(temp), str(self.root)], text=True
        ).strip()
        stale = temp / name
        self.assertTrue((stale / "sia.sqlite3").exists())
        with patch.object(private_session, "gettempdir", return_value=str(temp)):
            with private_session.test_storage(self.root, True) as active:
                private_session.cleanup_stale_tests()
                self.assertTrue((active / "sia.sqlite3").exists())
                self.assertFalse(stale.exists())
                self.assertFalse(stale.with_suffix(".lease").exists())
                self.assertTrue(unrelated.exists())
        self.assertEqual(self.contents(), self.original)

    def contents(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_two_sessions_keep_original_progress(self):
        def open_copy(url, directory, cache):
            path = directory / "vectors" / self.vector.name
            self.assertNotEqual(path, self.vector)
            conn = sqlite3.connect(path)
            try:
                self.assertEqual(conn.execute("SELECT * FROM memories").fetchall(), [("기존 기억",)])
                with conn:
                    conn.execute("DELETE FROM memories")
            finally:
                conn.close()
            return nullcontext(Mock())

        paths = []
        for _ in range(2):
            with patch.object(session, "gemma_server", return_value=nullcontext("local")), \
                 patch.object(session, "open_memory", side_effect=open_copy), \
                 patch.object(session, "remember_pending"), \
                 patch.object(session, "load_dialogue_preference", return_value=None), \
                 patch.object(session, "warm_up"), \
                 patch("sia_module.dialogue_search.DialogueSearch.backfill"), \
                 session.open_session(test_mode=True, greet=False, on_database=paths.append,
                                      on_status=lambda _: None, on_warning=self.fail) as (chat, _):
                db = chat.history.connection
                self.assertEqual(chat.history.recent()[0][1], "기존 대화")
                self.assertEqual(latest(db), [4, 3, 2, 1])
                self.assertEqual(db.execute("SELECT thought FROM self_events").fetchone(), ("재즈",))
                chat.greet("테스트", "[sad] 임시 답변")
                with db:
                    db.execute("DELETE FROM self_events")
                    db.execute("DELETE FROM relation_base")
                self.assertEqual(len(chat.history.recent()), 2)
            self.assertFalse(paths[-1].parent.exists())
            self.assertEqual(self.contents(), self.original)

    def test_failed_start_is_discarded(self):
        paths = []
        with patch.object(session, "gemma_server", side_effect=RuntimeError("startup")), \
             self.assertRaisesRegex(RuntimeError, "startup"):
            with session.open_session(test_mode=True, use_memory=False, on_database=paths.append,
                                      on_status=lambda _: None):
                self.fail("unexpected startup")
        self.assertFalse(paths[0].parent.exists())
        self.assertEqual(self.contents(), self.original)
