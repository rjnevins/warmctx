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

    def test_quarantine_drops_file_and_persists_across_reopen(self):
        store = self._store()
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        self.assertEqual(store.record_ineffective("a" * 32), 1)
        old = store.quarantine("a" * 32, expected_file=store.get("a" * 32).snapshot_file)
        self.assertIsNotNone(old)
        (self.engine / old).unlink()  # the scheduler deletes the returned file
        self.assertFalse((self.engine / old).exists())
        rec = store.get("a" * 32)
        self.assertTrue(rec.quarantined)
        self.assertIsNone(rec.snapshot_file)
        self.assertEqual(store.total_bytes(), 0)
        self.assertIsNone(store.best_snapshot(array("I", list(range(100))), 64))
        with self.assertRaises(ValueError):
            self._snapshot(store, "a" * 32, list(range(100)), 2.0)
        store.close()

        reopened = self._store()
        rec2 = reopened.get("a" * 32)
        self.assertIsNotNone(rec2)
        self.assertTrue(rec2.quarantined)
        self.assertIsNone(rec2.snapshot_file)
        self.assertEqual(rec2.ineffective, 1)
        self.assertEqual(reopened.list_dicts()[0]["quarantined"], True)
        reopened.close()

    def test_fork_snapshot_is_independent_link_or_copy(self):
        store = self._store()
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        source = store.get("a" * 32)
        forked = store.fork_snapshot("a" * 32, "b" * 32, "fork-b", now=2.0)
        self.assertEqual(forked.session_id, "fork-b")
        self.assertEqual(list(forked.tokens), list(source.tokens))
        self.assertNotEqual(forked.snapshot_file, source.snapshot_file)
        self.assertEqual(
            (self.engine / forked.snapshot_file).read_bytes(),
            (self.engine / source.snapshot_file).read_bytes(),
        )
        with self.assertRaises(FileExistsError):
            store.fork_snapshot("a" * 32, "b" * 32, "fork-b")
        with self.assertRaises(LookupError):
            store.fork_snapshot("c" * 32, "d" * 32, "fork-d")
        # Dropping the source must leave the fork readable.
        removed = store.remove("a" * 32)
        (self.engine / removed.snapshot_file).unlink()
        self.assertTrue((self.engine / forked.snapshot_file).is_file())
        cand = store.best_snapshot(array("I", list(range(100))), 64)
        self.assertEqual(cand.key, "b" * 32)
        store.close()

    def test_expire_older_than(self):
        store = self._store()
        self._snapshot(store, "a" * 32, list(range(100)), 1.0)
        self._snapshot(store, "b" * 32, list(range(100)), 10.0)
        expired = store.expire_older_than(5.0)
        self.assertEqual([r.key for r in expired], ["a" * 32])
        self.assertIsNone(store.get("a" * 32))
        self.assertIsNotNone(store.get("b" * 32))
        self.assertEqual(store.expire_older_than(20.0, exclude_keys={"b" * 32}), [])
        store.close()

    def test_migrates_v1_database(self):
        import sqlite3

        db = self.cache / "warmctx.sqlite3"
        self.cache.mkdir(parents=True)
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE sessions (
                key TEXT PRIMARY KEY, session_id TEXT NOT NULL, tokens BLOB NOT NULL,
                n_msgs INTEGER NOT NULL, snapshot_file TEXT,
                snapshot_tokens INTEGER NOT NULL DEFAULT 0,
                snapshot_bytes INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                last_used_at REAL NOT NULL, restores INTEGER NOT NULL DEFAULT 0,
                ineffective INTEGER NOT NULL DEFAULT 0
            );
            PRAGMA user_version=1;
            """
        )
        conn.commit()
        conn.close()
        store = self._store()
        version = store.conn.execute("PRAGMA user_version").fetchone()[0]
        self.assertEqual(version, 2)
        cols = [r["name"] for r in store.conn.execute("PRAGMA table_info(sessions)")]
        self.assertIn("quarantined", cols)
        store.close()


if __name__ == "__main__":
    unittest.main()
