import sqlite3
import unittest
from unittest.mock import Mock, patch

from sia_module.conversation import Conversation
from sia_module.dialogue_search import DialogueSearch
from sia_module.history import History, assistant_context
from sia_module.memory import remember_pending


class RuntimeCosts(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.history = History(self.db)
        with self.history.session() as sid:
            self.sid = sid

    def test_token_counts_are_reused_only_within_one_reply(self):
        chat = Conversation("local", self.history, self.sid, "prompt")
        with patch("sia_module.conversation.prompt_token_count", return_value=100) as count, \
             patch("sia_module.conversation.complete", return_value="[default] reply") as answer:
            chat.reply("hello")
            self.assertEqual(count.call_count, 1)
            chat.reply("hello")
            self.assertEqual(count.call_count, 3)
            self.assertEqual([m["role"] for m in answer.call_args.args[1]],
                             ["system", "user", "assistant", "user"])

    def test_formatting_only_affects_model_history(self):
        chat = Conversation("local", self.history, self.sid, "prompt")
        question = "첫째\n\n둘째"
        answer = "[default] 하나.\n\n[pleased] 둘.\n\n셋."
        with patch("sia_module.conversation.prompt_token_count", return_value=100), \
             patch("sia_module.conversation.complete", return_value=answer):
            self.assertEqual(chat.reply(question), answer)
        self.assertEqual(chat.messages[0]["content"], question)
        self.assertEqual(chat.messages[1]["content"], "[default] 하나.\n둘.\n셋.")
        self.assertEqual(self.history.recent()[-1][1], answer.partition(" ")[2])

    def test_context_preserves_code_and_non_emotion_labels(self):
        code = "```python\nx = 1\n\ny = 2\n```"
        self.assertEqual(assistant_context(code), code)
        self.assertEqual(assistant_context("가\r\n \r\n[조건] 나"), "가\n[조건] 나")

    def test_pending_pages_survive_incremental_writes(self):
        texts = [str(i) + "x" * 90 for i in range(135)]
        for text in texts:
            self.history.save(self.sid, "user", text)
        memory = Mock()
        remember_pending(memory, self.history, self.sid)
        saved = [msg["content"] for call in memory.add.call_args_list for msg in call.args[0]]
        self.assertEqual(saved, texts)
        self.assertIsNone(self.history.pending(self.sid).fetchone())

    def test_search_batches_and_overlapping_matches(self):
        memory = Mock()
        encoder = memory.embedding_model
        encoder.embed.return_value = [1., 0.]
        encoder.embed_batch.side_effect = lambda texts: [
            [1., 0.] if item.endswith("best") else [0.9, 0.4] for item in texts
        ]
        search = DialogueSearch(self.db, memory)
        self.assertEqual(search.search("test", 1), [])
        encoder.embed.assert_not_called()
        for i in range(40):
            self.history.save(self.sid, "user", "best" if i == 38 else f"row-{i}")
        hits = search.search("test", 41)
        self.assertEqual(encoder.embed_batch.call_count, 3)
        self.assertEqual(len(hits), 2)
        self.assertTrue(hits[0][1].endswith("best"))
        self.assertTrue(hits[1][1].endswith("row-36"))
        self.assertEqual(search.search("test", 41), hits)
        self.assertEqual(encoder.embed_batch.call_count, 3)
