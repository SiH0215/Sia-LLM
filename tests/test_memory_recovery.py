import sqlite3
import unittest
from unittest.mock import Mock

from sia_module.history import History
from sia_module.memory import filter_duplicate_memories, remember_pending
from sia_module.memory_format import MEMORY, MemoryFormatError, normalize, structured


class Recovery(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        self.history = History(db)
        with self.history.session() as sid:
            self.sid = sid

    def pending(self):
        return [r[0] for r in self.history.pending(self.sid)]

    def test_repair(self):
        generate = Mock(side_effect=['{"memory":[null]}', '{"memories":["a",{"memory":"b"}]}'])
        result = structured(generate, [{"content":"test"}], MEMORY, normalize,
                            response_format={"type":"json_object"})
        self.assertEqual(result, [{"text":"a"},{"text":"b"}])
        self.assertEqual(generate.call_args.kwargs["response_format"]["type"], "json_schema")
        self.assertEqual(normalize({"memory":[]}), [])
        self.assertRaises(MemoryFormatError, structured, Mock(return_value="bad"),
                          [{"content":"test"}], MEMORY, normalize)

    def test_dedup(self):
        store = Mock()
        store.search.return_value = {"results":[]}
        generate = Mock(side_effect=['{"duplicates":[{"draft":1,"matching_memory":"fake"}]}',
                                     '{"duplicates":[{"draft":1,"matching_memory":"draft-0"}]}'])
        entries = [{"text":"a"},{"text":"b"}]
        self.assertEqual(filter_duplicate_memories(store,entries,generate), entries[:1])

    def test_split(self):
        def add(rows, **kwargs):
            if any("!" in m["content"] for m in rows):
                raise RuntimeError("wrapped") from MemoryFormatError()
        store = Mock()
        store.add.side_effect = add
        for text in ["first", "!", "third", "!" + "a"*1400]:
            self.history.save(self.sid,"user",text)
        self.assertRaises(MemoryFormatError,remember_pending,store,self.history,self.sid)
        self.assertEqual(self.pending(),[2,4])
        store.add.side_effect = None
        remember_pending(store,self.history,self.sid+1,previous=True)
        self.assertEqual(self.pending(),[])
        self.assertEqual(len(self.history.recent()),4)

    def test_storage_failure(self):
        store = Mock()
        store.add.side_effect = OSError()
        for text in ["first", "second"]:
            self.history.save(self.sid,"user",text)
        self.assertRaises(OSError, remember_pending,store,self.history,self.sid)
        self.assertEqual(self.pending(),[1,2])
        self.assertEqual(store.add.call_count,1)


if __name__ == "__main__":
    unittest.main()
