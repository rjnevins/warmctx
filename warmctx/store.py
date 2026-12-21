"""Durable session/snapshot index and disk layout.

SQLite stores metadata and token prefixes. The large KV files themselves are
written by llama-server into --slot-save-path, which must equal engine_dir.
Only files using this store's private prefix are ever deleted by WarmCtx.
"""

from __future__ import annotations

import os
import secrets
import shutil
import sqlite3
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

from .prompt import lcp_len, pack_tokens, unpack_tokens
from .util import sha256_hex

SCHEMA_VERSION = 2


@dataclass
class SessionRecord:
    key: str
    session_id: str
    tokens: array
    n_msgs: int
    snapshot_file: str | None
    snapshot_tokens: int
    snapshot_bytes: int
    created_at: float
    updated_at: float
    last_used_at: float
    restores: int = 0
    ineffective: int = 0
    quarantined: bool = False


@dataclass
class Candidate:
    key: str
    session_id: str
    snapshot_file: str
    lcp: int
    snapshot_tokens: int
    snapshot_bytes: int


class SessionStore:
    def __init__(
        self,
        cache_dir: str | os.PathLike[str],
        engine_dir: str | os.PathLike[str],
        *,
        max_bytes: int,
        engine_fp: str | None = None,
        logger=None,
    ) -> None:
        self.lock = threading.RLock()
        self.cache_dir = Path(cache_dir).expanduser()
        self.engine_dir = Path(engine_dir).expanduser()
        self.max_bytes = max(0, int(max_bytes))
        self.log = logger
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "warmctx.sqlite3"
        self.file_prefix = "wc-" + sha256_hex(str(self.cache_dir.resolve()))[:8] + "-"
        self.conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=5.0
        )
        self.conn.row_factory = sqlite3.Row
        self._index: dict[str, SessionRecord] = {}
        with self.lock:
            self._setup_locked(engine_fp)

    # -- setup ------------------------------------------------------------

    def _setup_locked(self, engine_fp: str | None) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        version = int(self.conn.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tokens BLOB NOT NULL,
                    n_msgs INTEGER NOT NULL,
                    snapshot_file TEXT,
                    snapshot_tokens INTEGER NOT NULL DEFAULT 0,
                    snapshot_bytes INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_used_at REAL NOT NULL,
                    restores INTEGER NOT NULL DEFAULT 0,
                    ineffective INTEGER NOT NULL DEFAULT 0,
                    quarantined INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self.conn.commit()
        elif version == 1:
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN quarantined INTEGER NOT NULL DEFAULT 0"
            )
            self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self.conn.commit()
        elif version > SCHEMA_VERSION:
            raise RuntimeError(
                f"database {self.db_path} uses schema {version}, "
                f"this WarmCtx understands {SCHEMA_VERSION}"
            )

        stored_fp = self._get_meta_locked("engine_fp")
        purged = 0
        if stored_fp and engine_fp and stored_fp != engine_fp:
            purged = self._purge_rows_and_files_locked()
            if self.log:
                self.log.warning(
                    "engine fingerprint changed; dropped %d old snapshot(s)", purged
                )
        if engine_fp:
            self._set_meta_locked("engine_fp", engine_fp)

        self._load_index_locked()
        self._reconcile_orphans_locked()

    def _get_meta_locked(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta_locked(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.conn.commit()

    def _load_index_locked(self) -> None:
        self._index.clear()
        rows = self.conn.execute("SELECT * FROM sessions").fetchall()
        for row in rows:
            quarantined = bool(row["quarantined"])
            file = row["snapshot_file"]
            if quarantined:
                # Quarantined sessions keep only their metadata/counters; any
                # stray snapshot file is collected by orphan reconciliation.
                file = None
            elif not file or not (self.engine_dir / file).is_file():
                self._delete_row_locked(row["key"])
                continue
            try:
                tokens = unpack_tokens(row["tokens"])
            except Exception:
                self._delete_row_locked(row["key"])
                continue
            self._index[row["key"]] = SessionRecord(
                key=row["key"],
                session_id=row["session_id"],
                tokens=tokens,
                n_msgs=row["n_msgs"],
                snapshot_file=file,
                snapshot_tokens=row["snapshot_tokens"],
                snapshot_bytes=0 if quarantined else row["snapshot_bytes"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                last_used_at=row["last_used_at"],
                restores=row["restores"],
                ineffective=row["ineffective"],
                quarantined=quarantined,
            )

    def _reconcile_orphans_locked(self) -> None:
        referenced = {
            rec.snapshot_file for rec in self._index.values() if rec.snapshot_file
        }
        for path in self._snapshot_files_locked():
            if path.name not in referenced:
                try:
                    path.unlink()
                except OSError:
                    pass

    def _snapshot_files_locked(self) -> list[Path]:
        return [p for p in self.engine_dir.glob(self.file_prefix + "*.bin") if p.is_file()]

    def _delete_row_locked(self, key: str) -> None:
        self.conn.execute("DELETE FROM sessions WHERE key=?", (key,))
        self.conn.commit()

    def _purge_rows_and_files_locked(self) -> int:
        rows = self.conn.execute("SELECT COUNT(*) AS n FROM sessions").fetchone()["n"]
        self.conn.execute("DELETE FROM sessions")
        self.conn.commit()
        self._index.clear()
        for path in self._snapshot_files_locked():
            try:
                path.unlink()
            except OSError:
                pass
        return int(rows)

    # -- snapshots --------------------------------------------------------

    def make_filename(self, key: str, now: float | None = None) -> str:
        now = time.time() if now is None else now
        return f"{self.file_prefix}{key[:12]}-{int(now * 1000)}-{secrets.token_hex(3)}.bin"

    def put_snapshot(
        self,
        key: str,
        session_id: str,
        tokens: array,
        n_msgs: int,
        filename: str,
        n_saved: int,
        size: int,
        now: float | None = None,
    ) -> str | None:
        """Upsert a session snapshot. Returns a superseded filename to delete."""
        now = time.time() if now is None else now
        blob = pack_tokens(tokens)
        with self.lock:
            existing = self._index.get(key)
            if existing is not None and existing.quarantined:
                raise ValueError(f"session {key} is quarantined")
            old_file = existing.snapshot_file if existing else None
            created_at = existing.created_at if existing else now
            restores = existing.restores if existing else 0
            ineffective = existing.ineffective if existing else 0
            self.conn.execute(
                """
                INSERT INTO sessions(
                    key, session_id, tokens, n_msgs, snapshot_file,
                    snapshot_tokens, snapshot_bytes, created_at, updated_at,
                    last_used_at, restores, ineffective, quarantined
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(key) DO UPDATE SET
                    session_id=excluded.session_id,
                    tokens=excluded.tokens,
                    n_msgs=excluded.n_msgs,
                    snapshot_file=excluded.snapshot_file,
                    snapshot_tokens=excluded.snapshot_tokens,
                    snapshot_bytes=excluded.snapshot_bytes,
                    updated_at=excluded.updated_at,
                    last_used_at=excluded.last_used_at
                """,
                (
                    key,
                    session_id,
                    blob,
                    int(n_msgs),
                    filename,
                    int(n_saved),
                    int(size),
                    created_at,
                    now,
                    now,
                    restores,
                    ineffective,
                ),
            )
            self.conn.commit()
            self._index[key] = SessionRecord(
                key=key,
                session_id=session_id,
                tokens=array("I", tokens),
                n_msgs=int(n_msgs),
                snapshot_file=filename,
                snapshot_tokens=int(n_saved),
                snapshot_bytes=int(size),
                created_at=created_at,
                updated_at=now,
                last_used_at=now,
                restores=restores,
                ineffective=ineffective,
                quarantined=False,
            )
            if old_file and old_file != filename:
                return old_file
            return None

    def drop_snapshot(self, key: str, expected_file: str | None = None) -> str | None:
        """Remove a session's snapshot metadata. Returns its filename if removed."""
        with self.lock:
            rec = self._index.get(key)
            if rec is None:
                return None
            if expected_file is not None and rec.snapshot_file != expected_file:
                return None
            self._index.pop(key, None)
            self._delete_row_locked(key)
            return rec.snapshot_file

    def quarantine(self, key: str, expected_file: str | None = None) -> str | None:
        """Mark a session un-restorable and drop its snapshot. Returns its file."""
        now = time.time()
        with self.lock:
            rec = self._index.get(key)
            if rec is None or rec.quarantined:
                return None
            if expected_file is not None and rec.snapshot_file != expected_file:
                return None
            old_file = rec.snapshot_file
            rec.quarantined = True
            rec.snapshot_file = None
            rec.snapshot_bytes = 0
            rec.updated_at = now
            self.conn.execute(
                "UPDATE sessions SET snapshot_file=NULL, snapshot_bytes=0, "
                "quarantined=1, updated_at=? WHERE key=?",
                (now, key),
            )
            self.conn.commit()
            return old_file

    def is_quarantined(self, key: str) -> bool:
        with self.lock:
            rec = self._index.get(key)
            return bool(rec and rec.quarantined)

    def best_snapshot(
        self,
        tokens: array,
        min_match_tokens: int,
        *,
        preferred_key: str | None = None,
    ) -> Candidate | None:
        """Find the parked session with the longest token-prefix match."""
        if not tokens:
            return None
        with self.lock:
            best: Candidate | None = None
            best_rank: tuple[int, int, float] = (-1, 0, 0.0)
            for rec in self._index.values():
                if rec.quarantined or not rec.snapshot_file or not rec.tokens:
                    continue
                common = lcp_len(tokens, rec.tokens)
                if common < max(1, min_match_tokens) or common <= 0:
                    continue
                rank = (common, 1 if rec.key == preferred_key else 0, rec.last_used_at)
                if rank > best_rank:
                    best_rank = rank
                    best = Candidate(
                        key=rec.key,
                        session_id=rec.session_id,
                        snapshot_file=rec.snapshot_file,
                        lcp=common,
                        snapshot_tokens=rec.snapshot_tokens,
                        snapshot_bytes=rec.snapshot_bytes,
                    )
            return best

    def touch(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            rec = self._index.get(key)
            if rec is None:
                return
            rec.last_used_at = now
            self.conn.execute(
                "UPDATE sessions SET last_used_at=? WHERE key=?", (now, key)
            )
            self.conn.commit()

    def record_ineffective(self, key: str) -> int:
        with self.lock:
            rec = self._index.get(key)
            if rec is None:
                return 0
            rec.ineffective += 1
            self.conn.execute(
                "UPDATE sessions SET ineffective=ineffective+1 WHERE key=?", (key,)
            )
            self.conn.commit()
            return rec.ineffective

    def record_restore(self, key: str) -> None:
        with self.lock:
            rec = self._index.get(key)
            if rec is None:
                return
            rec.restores += 1
            self.conn.execute(
                "UPDATE sessions SET restores=restores+1 WHERE key=?", (key,)
            )
            self.conn.commit()

    # -- eviction / listing ----------------------------------------------

    def total_bytes(self) -> int:
        with self.lock:
            return sum(rec.snapshot_bytes for rec in self._index.values())

    def eviction_candidates(
        self, protect_keys: set[str], live_keys: set[str]
    ) -> list[SessionRecord]:
        with self.lock:
            records = [
                rec
                for key, rec in self._index.items()
                if rec.snapshot_file and key not in protect_keys
            ]
            records.sort(
                key=lambda rec: (1 if rec.key in live_keys else 0, rec.last_used_at, rec.key)
            )
            return records

    def expire_older_than(
        self, cutoff: float, exclude_keys: set[str] | None = None
    ) -> list[SessionRecord]:
        """Remove snapshots last used before cutoff. Returns removed records."""
        exclude = exclude_keys or set()
        with self.lock:
            expired: list[SessionRecord] = []
            for key, rec in list(self._index.items()):
                if key in exclude or not rec.snapshot_file:
                    continue
                if rec.last_used_at < cutoff:
                    self._index.pop(key, None)
                    self._delete_row_locked(key)
                    expired.append(rec)
            return expired

    def fork_snapshot(
        self, source_key: str, new_key: str, new_session_id: str, now: float | None = None
    ) -> SessionRecord:
        """Create an independent session pointing at a copy/link of a snapshot."""
        now = time.time() if now is None else now
        with self.lock:
            source = self._index.get(source_key)
            if source is None:
                raise LookupError("source session not found")
            if source.quarantined or not source.snapshot_file:
                raise ValueError("source session has no restorable snapshot")
            if new_key in self._index:
                raise FileExistsError("target session already exists")
            source_path = self.engine_dir / source.snapshot_file
            if not source_path.is_file():
                raise FileNotFoundError("source snapshot file is missing")
            new_filename = self.make_filename(new_key, now)
            new_path = self.engine_dir / new_filename
            try:
                os.link(source_path, new_path)
            except OSError:
                shutil.copyfile(source_path, new_path)
            blob = pack_tokens(source.tokens)
            try:
                self.conn.execute(
                    """
                    INSERT INTO sessions(
                        key, session_id, tokens, n_msgs, snapshot_file,
                        snapshot_tokens, snapshot_bytes, created_at, updated_at,
                        last_used_at, restores, ineffective, quarantined
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0)
                    """,
                    (
                        new_key,
                        new_session_id,
                        blob,
                        int(source.n_msgs),
                        new_filename,
                        int(source.snapshot_tokens),
                        int(source.snapshot_bytes),
                        now,
                        now,
                        now,
                    ),
                )
                self.conn.commit()
            except Exception:
                try:
                    new_path.unlink()
                except OSError:
                    pass
                raise
            record = SessionRecord(
                key=new_key,
                session_id=new_session_id,
                tokens=array("I", source.tokens),
                n_msgs=int(source.n_msgs),
                snapshot_file=new_filename,
                snapshot_tokens=int(source.snapshot_tokens),
                snapshot_bytes=int(source.snapshot_bytes),
                created_at=now,
                updated_at=now,
                last_used_at=now,
                restores=0,
                ineffective=0,
                quarantined=False,
            )
            self._index[new_key] = record
            return record

    def remove(self, key: str) -> SessionRecord | None:
        with self.lock:
            rec = self._index.pop(key, None)
            if rec is None:
                return None
            self._delete_row_locked(key)
            return rec

    def list_dicts(self) -> list[dict]:
        with self.lock:
            out = []
            for rec in sorted(
                self._index.values(), key=lambda r: r.last_used_at, reverse=True
            ):
                out.append(
                    {
                        "key": rec.key,
                        "session_id": rec.session_id,
                        "prompt_tokens": len(rec.tokens),
                        "n_msgs": rec.n_msgs,
                        "snapshot_file": rec.snapshot_file,
                        "snapshot_tokens": rec.snapshot_tokens,
                        "snapshot_bytes": rec.snapshot_bytes,
                        "created_at": rec.created_at,
                        "updated_at": rec.updated_at,
                        "last_used_at": rec.last_used_at,
                        "restores": rec.restores,
                        "ineffective_restores": rec.ineffective,
                        "quarantined": rec.quarantined,
                    }
                )
            return out

    def get(self, key: str) -> SessionRecord | None:
        with self.lock:
            return self._index.get(key)

    def purge_all(self) -> list[SessionRecord]:
        with self.lock:
            records = list(self._index.values())
            self._purge_rows_and_files_locked()
            return records

    def close(self) -> None:
        with self.lock:
            try:
                self.conn.close()
            except Exception:
                pass
