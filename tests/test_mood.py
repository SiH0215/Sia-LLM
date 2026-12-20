import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sia_module.history import History, open_history
from sia_module.mood import BASE, Mood, current, saved_mood
from sia_module.relationship import INITIAL, Relationship
from sia_module.relationship_events import apply
from sia_module.reset_data import reset_data


class MoodTests(unittest.TestCase):
    def test_decay_and_repetition(self):
        first = Mood().react("excited", 100)
        self.assertEqual(first.values, (4, 5, -1))
        self.assertEqual(first.react("excited", 100).values, (6, 7.5, -1.5))
        self.assertEqual(first.at(1900).values, (2, 2.5, -.5))
        self.assertEqual(first.at(700).trend, (2, 2.5, -.5))
        self.assertEqual(first.at(1900).streak, 0)
        self.assertEqual(first.shift((-500, 500, -500)).values, (-100, 100, -100))

    def test_relaxed_daily_limits(self):
        scores = [3., 1., 2., 0.]
        earned = scores.copy()
        for _ in range(10):
            apply(scores, earned, "shared")
            apply(scores, earned, "promise")
        self.assertEqual(scores, [6., 2., 4., 3.])
        self.assertEqual(earned, scores)

    def test_existing_bond_above_daily_limit(self):
        scores, earned = [18., 6., 12., 55.82], [6., 2., 4., 15.27]
        apply(scores, earned, "accord")
        self.assertEqual(scores[3], 55.82)
        apply(scores, earned, "conflict")
        self.assertEqual(scores[3], 55.02)
        apply(scores, [0.] * 4, "shared")
        self.assertEqual(scores[3], 55.62)

    def test_bond_per_event_and_signed_limits(self):
        scores, earned = list(INITIAL), [0.] * 4
        for kind in ("accord", "insight", "respect"):
            apply(scores, earned, kind)
        self.assertEqual(scores[3], 1.2)
        for kind in ("clash", "conflict", "conflict"):
            apply(scores, earned, kind)
        self.assertEqual(scores[3], -.75)
        scores[3] = -99.9
        apply(scores, earned, "conflict")
        self.assertEqual(scores[3], -100)
        scores[3] = 99.9
        apply(scores, earned, "repair")
        self.assertEqual(scores[3], 100)

    def test_existing_snapshot(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        History(db)
        db.execute("INSERT INTO mood_state VALUES(1,1,10,42,75,0,0,0,'',0)")
        self.assertEqual(current(db).values, (10, -8, 5))
        Mood(values=(-100, 100, -100)).save(db)
        self.assertEqual(current(db).values, (-100, 100, -100))

    def test_reopen_reset(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sia.sqlite3"
            with open_history(path) as history, history.session() as sid:
                history.save(sid, "user", "[angry] ignored")
                self.assertEqual(current(history.connection).values, BASE)
                history.save(sid, "assistant", "[pleased] test")
            self.assertEqual(saved_mood(path).values, (2, 1, 1))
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
