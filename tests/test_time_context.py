import sqlite3
import unittest
from datetime import datetime
from unittest.mock import patch

from sia_module.conversation import Conversation
from sia_module.history import History
from sia_module.time_context import KST, SessionClock, wrap_up


class ClockTests(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.h = History(db)
        db.executescript("""
            INSERT INTO sessions VALUES(1,'2026-12-17T14:00:00+00:00','2026-12-17T15:00:00+00:00');
            INSERT INTO sessions VALUES(2,'2026-12-17T17:00:00+00:00',NULL);
            INSERT INTO messages(session_id,role,content,created_at)
                VALUES(1,'user','test','2026-12-17T14:55:00+00:00');
        """)
        self.now = datetime(2026,12,18,4,12,tzinfo=KST)

    def test_intervals(self):
        context = SessionClock(self.h.connection,2,True).context(now=self.now)
        for phrase in ("금요일 04:12 겨울 새벽","세션 경과 2시간 12분",
                       "직전 사용자 발화 후 4시간 17분","직전 종료 후 4시간 12분"):
            self.assertIn(phrase,context)
        private = SessionClock(self.h.connection,2,False)
        self.assertNotIn("직전",private.context(now=self.now))
        self.assertIn("아침",private.context(now=self.now.replace(hour=6)))

    def test_intent(self):
        self.assertTrue(wrap_up("피곤하다..",self.now))
        self.assertTrue(wrap_up("나 슬슬 자야겠다",self.now.replace(hour=22)))
        self.assertFalse(wrap_up("피곤해",self.now.replace(hour=12)))
        self.assertFalse(wrap_up("피곤한데 질문 하나만 할게",self.now))

    def test_opening_verbatim(self):
        from sia_module.session import generate_opening
        c = Conversation("", self.h, 2, "test")
        body = "왔는가?\n  반갑다."
        with patch("sia_module.session.datetime") as clock, patch("sia_module.session.complete") as model:
            clock.now.return_value = self.now
            for prefix in ("[custom] ", "", "[기쁨] ", "[teasing] "):
                model.return_value = prefix + body
                expected = prefix if prefix == "[teasing] " else "[default] "
                self.assertEqual(generate_opening(c), expected + body)

    def test_reply(self):
        c = Conversation("", self.h, 2, "test")
        with patch("sia_module.conversation.datetime") as clock, \
             patch("sia_module.conversation.prompt_token_count",return_value=200), \
             patch("sia_module.conversation.complete",return_value="[default] 더 얘기할까?") as reply:
            clock.now.return_value=self.now
            self.assertEqual(c.reply("피곤하다.."), reply.return_value)
            self.assertEqual(c.messages[-1]["content"], reply.return_value)
            self.assertIn("04:12",reply.call_args.args[1][0]["content"])
            clock.now.return_value=self.now.replace(hour=7)
            self.assertIn("?",c.reply("뭐 하고 놀까?"))
            self.assertIn("직전 사용자 발화 후 3시간",reply.call_args.args[1][0]["content"])
