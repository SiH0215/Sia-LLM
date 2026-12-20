import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sia_module.history import History, open_history
from sia_module.mood import BASE, Mood, current, saved_mood
from sia_module.relationship import INITIAL, Relationship
from sia_module.reset_data import reset_data


class MoodTests(unittest.TestCase):
    def test_decay_and_repetition(self):
        first = Mood().react("excited", 100)
        self.assertEqual(first.values, (4, 55, 69))
        self.assertEqual(first.react("excited", 100).values, (6, 57.5, 68.5))
        self.assertEqual(first.at(1900).values, (2, 52.5, 69.5))
        self.assertEqual(first.at(700).trend, (2, 2.5, -.5))
        self.assertEqual(first.at(1900).streak, 0)
        self.assertEqual(first.shift((-500, 500, -500)).values, (-100, 100, 0))

    def test_reopen_reset(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sia.sqlite3"
            with open_history(path) as history, history.session() as sid:
                history.save(sid, "user", "[angry] ignored")
                self.assertEqual(current(history.connection).values, BASE)
                history.save(sid, "assistant", "[pleased] test")
            self.assertEqual(saved_mood(path).values, (2, 51, 71))
            reset_data(Path(directory))
            self.assertEqual(saved_mood(path).values, BASE)

    def test_mood_only_event_once(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        history = History(db)
        with history.session() as sid:
            relation = Relationship(db, "", lambda scores: None, self.fail)
            for i in range(10):
                mid = history.save(sid, "user", "test")
                history.save(sid, "assistant", "[default] test", relation_question=mid)
            with patch("sia_module.relationship.prompt_token_count", return_value=500), \
                 patch("sia_module.relationship.complete", return_value=
                       '{"events":[{"turn":1,"type":"praise","confidence":0.98}]}') as llm:
                relation.flush()
                relation.flush(final=True)
                self.assertEqual(llm.call_count, 1)
            self.assertAlmostEqual(current(db).values[0], 4, places=1)
            self.assertEqual(relation.scores, list(INITIAL))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM relation_events").fetchone()[0], 0)
