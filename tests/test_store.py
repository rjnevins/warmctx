import tempfile
import unittest
from array import array
from pathlib import Path

from warmctx.store import SessionStore


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cache = root / "cache"
        self.engine = root / "engine"
        self.engine.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _store(self, fp="fp1", max_bytes=0):
        return SessionStore(self.cache, self.engine, max_bytes=max_bytes, engine_fp=fp)

    def _snapshot(self, store: SessionStore, key: str, tokens, now: float):
        filename = store.make_filename(key, now)
        (self.engine / filename).write_bytes(b"x" * 100)
        return store.put_snapshot(key, f"sess-{key}", array("I", tokens), 2, filename, len(tokens), 100, now)

    def test_put_best_snapshot_and_supersede(self):
        store = self._store()
        old = self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        self.assertIsNone(old)
        self.assertEqual(store.total_bytes(), 100)
        cand = store.best_snapshot(array("I", list(range(80)) + [9999]), 64)
        self.assertIsNotNone(cand)
        self.assertEqual(cand.key, "a" * 32)
        self.assertEqual(cand.lcp, 80)
        self.assertIsNone(store.best_snapshot(array("I", [7] * 100), 64))

        old2 = self._snapshot(store, "a" * 32, list(range(120)), 2.0)
        self.assertIsNotNone(old2)
        self.assertNotEqual(old2, store.get("a" * 32).snapshot_file)
        self.assertEqual(len(store.list_dicts()), 1)
        candidate = store.best_snapshot(array("I", list(range(120))), 64)
        self.assertEqual(candidate.lcp, 120)
        store.close()

    def test_preferred_key_breaks_ties(self):
        store = self._store()
        tokens = list(range(100))
        self._snapshot(store, "a" * 32, tokens, 1.0)
        self._snapshot(store, "b" * 32, tokens, 2.0)
        cand = store.best_snapshot(array("I", tokens), 64, preferred_key="a" * 32)
        self.assertEqual(cand.key, "a" * 32)
        cand2 = store.best_snapshot(array("I", tokens), 64)
        self.assertEqual(cand2.key, "b" * 32)  # more recently used
        store.close()

    def test_persistence_orphans_and_unrelated_files(self):
        store = self._store()
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        kept_file = store.get("a" * 32).snapshot_file
        unrelated = self.engine / "someone-else.bin"
        unrelated.write_bytes(b"keep me")
        orphan = self.engine / (store.file_prefix + "orphan.bin")
        orphan.write_bytes(b"delete me")
        store.close()

        reopened = self._store()
        self.assertEqual(len(reopened.list_dicts()), 1)
        self.assertFalse(orphan.exists())
        self.assertTrue((self.engine / kept_file).exists())
        self.assertTrue(unrelated.exists())
        reopened.close()

    def test_engine_fingerprint_change_purges_owned_files_only(self):
        store = self._store(fp="fp1")
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        owned = store.get("a" * 32).snapshot_file
        unrelated = self.engine / "keep.bin"
        unrelated.write_bytes(b"keep")
        store.close()

        changed = self._store(fp="fp2")
        self.assertEqual(changed.list_dicts(), [])
        self.assertFalse((self.engine / owned).exists())
        self.assertTrue(unrelated.exists())
        changed.close()

    def test_missing_file_is_reconciled_on_load(self):
        store = self._store()
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        owned = store.get("a" * 32).snapshot_file
        store.close()
        (self.engine / owned).unlink()
        reopened = self._store()
        self.assertEqual(reopened.list_dicts(), [])
        reopened.close()

    def test_eviction_candidates_order(self):
        store = self._store(max_bytes=150)
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        self._snapshot(store, "b" * 32, list(range(100)), 2.0)
        self._snapshot(store, "c" * 32, list(range(100)), 3.0)
        order = [r.key for r in store.eviction_candidates(set(), {"c" * 32})]
        # Non-live sessions are preferred victims; a live session's snapshot is
        # included last because the scheduler can evict it and mark the slot dirty.
        self.assertEqual(order, ["a" * 32, "b" * 32, "c" * 32])
        removed = store.remove("a" * 32)
        self.assertEqual(removed.snapshot_bytes, 100)
        order2 = [r.key for r in store.eviction_candidates({"b" * 32}, set())]
        self.assertEqual(order2, ["c" * 32])
        store.close()


if __name__ == "__main__":
    unittest.main()
