"""Multi-slot session scheduler.

Invariants:
* A slot is owned by at most one session key and is busy while a request is
  being prepared, running, saved, or aborted on it.
* Every successful request is snapshotted before its slot is handed to another
  session, so parking an idle slot is normally free (its state is already on
  disk).
* Snapshot files currently being restored are reference-counted; superseded
  files are deleted only when no restore can still be reading them.
"""

from __future__ import annotations

import math
import os
import threading
import time
from array import array
from dataclasses import dataclass
from typing import Any

from .metrics import Outcome, Stats
from .prompt import lcp_len
from .store import SessionStore
from .upstream import Upstream, UpstreamError


class QueueTimeout(Exception):
    """No slot became available before the configured deadline."""


class BusyError(Exception):
    """An administrative operation needs idle slots first."""


@dataclass
class SlotState:
    id: int
    n_ctx: int
    owner: str | None = None
    owner_session_id: str | None = None
    owner_tokens: array | None = None
    owner_n_msgs: int = 0
    busy: bool = False
    dirty: bool = False
    last_used: float = 0.0


@dataclass
class Lease:
    scheduler: "SlotScheduler"
    key: str
    session_id: str
    slot_id: int
    plan: str
    expected: int
    prompt_tokens: array
    n_msgs: int
    restore_owner: str | None = None
    restore_file: str | None = None
    restore_attempted: bool = False
    restore_ms: float = 0.0
    _closed: bool = False


class SlotScheduler:
    def __init__(
        self,
        upstream: Upstream,
        store: SessionStore,
        stats: Stats,
        slots_info: list[dict[str, Any]],
        *,
        min_match_tokens: int = 64,
        queue_timeout: float = 600.0,
        logger=None,
    ) -> None:
        self.upstream = upstream
        self.store = store
        self.stats = stats
        self.min_match_tokens = max(1, int(min_match_tokens))
        self.queue_timeout = max(0.0, float(queue_timeout))
        self.cv = threading.Condition()
        self._slots = [
            SlotState(id=int(info["id"]), n_ctx=int(info.get("n_ctx") or 0))
            for info in sorted(slots_info, key=lambda x: int(x["id"]))
        ]
        self.slots: dict[int, SlotState] = {s.id: s for s in self._slots}
        self._owner_slot: dict[str, int] = {}
        self._transitioning: set[str] = set()
        self._in_flight: dict[str, int] = {}
        self._pending_deletes: set[str] = set()
        import logging

        self.log = logger or logging.getLogger("warmctx.scheduler")

    # -- startup ----------------------------------------------------------

    def initialize(self, *, reset_slots: bool = True) -> None:
        if not self._slots:
            raise ValueError("llama-server reported no slots")
        if reset_slots:
            for slot in self._slots:
                try:
                    self.upstream.erase_slot(slot.id)
                except UpstreamError as exc:
                    self.log.warning(
                        "could not reset slot %d at startup: %s", slot.id, exc
                    )

    # -- low-level helpers (all *_locked require self.cv) -----------------

    def _engine_file(self, filename: str | None):
        if not filename or os.path.basename(filename) != filename:
            return None
        return self.store.engine_dir / filename

    def _safe_delete_locked(self, filename: str | None) -> None:
        if not filename:
            return
        if self._in_flight.get(filename, 0) > 0:
            self._pending_deletes.add(filename)
            return
        self._pending_deletes.discard(filename)
        path = self._engine_file(filename)
        if path is None:
            return
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.log.warning("could not delete snapshot %s: %s", filename, exc)

    def _flush_pending_deletes_locked(self) -> None:
        for filename in list(self._pending_deletes):
            if self._in_flight.get(filename, 0) <= 0:
                self._safe_delete_locked(filename)

    def _drop_snapshot_locked(self, key: str | None, expected_file: str | None) -> None:
        if not key:
            return
        removed = self.store.drop_snapshot(key, expected_file=expected_file)
        if removed:
            self._safe_delete_locked(removed)

    def _evict_to_budget_locked(self, protect_keys: set[str]) -> None:
        max_bytes = self.store.max_bytes
        if max_bytes <= 0:
            return
        live_keys = set(self._owner_slot)
        for rec in self.store.eviction_candidates(protect_keys, live_keys):
            if self.store.total_bytes() <= max_bytes:
                break
            if rec.snapshot_file and self._in_flight.get(rec.snapshot_file, 0) > 0:
                continue
            removed = self.store.remove(rec.key)
            if removed is None:
                continue
            self._safe_delete_locked(removed.snapshot_file)
            live_slot_id = self._owner_slot.get(removed.key)
            if live_slot_id is not None:
                slot = self.slots.get(live_slot_id)
                if slot is not None and slot.owner == removed.key:
                    # The live KV state still exists; mark it dirty so it is
                    # re-saved if the slot is ever handed to another session.
                    slot.dirty = True
            self.stats.note_eviction(removed.snapshot_bytes)

    def _wait_locked(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise QueueTimeout("timed out waiting for a free slot")
        self.cv.wait(timeout=remaining)

    # -- saving -----------------------------------------------------------

    def _persist_slot(
        self,
        key: str,
        session_id: str,
        slot_id: int,
        tokens: array,
        n_msgs: int,
        now: float,
    ) -> tuple[bool, float]:
        filename = self.store.make_filename(key, now)
        t0 = time.perf_counter()
        save_ms = 0.0
        ok = False
        n_saved = 0
        size = 0
        try:
            result = self.upstream.save_slot(slot_id, filename)
            save_ms = (time.perf_counter() - t0) * 1000.0
            path = self._engine_file(filename)
            if path is None or not path.is_file():
                raise UpstreamError(
                    f"llama-server reported save but {filename} is missing from "
                    f"{self.store.engine_dir}; engine --slot-save-path must equal "
                    "--engine-cache-dir"
                )
            size = path.stat().st_size
            n_saved = int(result.get("n_saved") or len(tokens))
            ok = True
        except (UpstreamError, OSError) as exc:
            if save_ms == 0.0:
                save_ms = (time.perf_counter() - t0) * 1000.0
            self.log.warning(
                "snapshot save failed for session %s on slot %d: %s",
                session_id,
                slot_id,
                exc,
            )
        self.stats.note_save(ok, save_ms)
        if not ok:
            return False, save_ms
        with self.cv:
            old = self.store.put_snapshot(
                key, session_id, tokens, n_msgs, filename, n_saved, size, now
            )
            if old:
                self._safe_delete_locked(old)
            self._evict_to_budget_locked(protect_keys={key})
        return True, save_ms

    def _park_live(
        self,
        key: str,
        session_id: str,
        slot_id: int,
        tokens: array,
        n_msgs: int,
    ) -> None:
        """Best-effort save of a live slot that is about to be reassigned."""
        self._persist_slot(key, session_id, slot_id, tokens, n_msgs, time.time())

    # -- acquire ----------------------------------------------------------

    def acquire(
        self,
        key: str,
        session_id: str,
        tokens: array | None,
        n_msgs: int = 0,
    ) -> Lease:
        tokens = tokens if isinstance(tokens, array) else array("I", tokens or [])
        deadline = time.monotonic() + self.queue_timeout
        waited = False
        with self.cv:
            while True:
                now = time.time()
                if key in self._transitioning:
                    waited = True
                    self._wait_locked(deadline)
                    continue

                sid = self._owner_slot.get(key)
                if sid is not None:
                    slot = self.slots[sid]
                    if not slot.busy:
                        slot.busy = True
                        slot.last_used = now
                        expected = lcp_len(tokens, slot.owner_tokens or array("I"))
                        lease = Lease(
                            scheduler=self,
                            key=key,
                            session_id=session_id,
                            slot_id=sid,
                            plan="live",
                            expected=expected,
                            prompt_tokens=tokens,
                            n_msgs=n_msgs,
                        )
                        if waited:
                            self.stats.note_slot_wait()
                        return lease
                    waited = True
                    self._wait_locked(deadline)
                    continue

                idle = [s for s in self._slots if not s.busy]
                if not idle:
                    waited = True
                    self._wait_locked(deadline)
                    continue

                unowned = [s for s in idle if s.owner is None]
                if unowned:
                    victim = min(unowned, key=lambda s: s.id)
                else:
                    victim = min(idle, key=lambda s: (s.last_used, s.id))

                prev_owner = victim.owner
                prev_session_id = victim.owner_session_id
                prev_tokens = victim.owner_tokens
                prev_nmsgs = victim.owner_n_msgs
                prev_dirty = victim.dirty

                cand = (
                    self.store.best_snapshot(
                        tokens, self.min_match_tokens, preferred_key=key
                    )
                    if tokens
                    else None
                )

                if prev_owner and prev_owner != key:
                    self._owner_slot.pop(prev_owner, None)
                    self._transitioning.add(prev_owner)

                victim.busy = True
                victim.owner = key
                victim.owner_session_id = session_id
                victim.owner_tokens = tokens
                victim.owner_n_msgs = n_msgs
                victim.dirty = True
                self._owner_slot[key] = victim.id

                restore_file = cand.snapshot_file if cand else None
                if cand and restore_file:
                    self._in_flight[restore_file] = (
                        self._in_flight.get(restore_file, 0) + 1
                    )
                    plan = "restore" if cand.key == key else "shared"
                    expected = cand.lcp
                    restore_owner = cand.key
                else:
                    plan = "cold"
                    expected = 0
                    restore_owner = None

                lease = Lease(
                    scheduler=self,
                    key=key,
                    session_id=session_id,
                    slot_id=victim.id,
                    plan=plan,
                    expected=expected,
                    prompt_tokens=tokens,
                    n_msgs=n_msgs,
                    restore_owner=restore_owner,
                    restore_file=restore_file,
                )
                break

        if waited:
            self.stats.note_slot_wait()

        prep_error: Exception | None = None
        try:
            if prev_owner and prev_owner != key and prev_dirty and prev_tokens:
                self._park_live(
                    prev_owner,
                    prev_session_id or prev_owner,
                    victim.id,
                    prev_tokens,
                    prev_nmsgs,
                )
            if lease.restore_file:
                lease.restore_attempted = True
                t0 = time.perf_counter()
                try:
                    self.upstream.restore_slot(lease.slot_id, lease.restore_file)
                    lease.restore_ms = (time.perf_counter() - t0) * 1000.0
                except UpstreamError as exc:
                    lease.restore_ms = (time.perf_counter() - t0) * 1000.0
                    self.log.warning(
                        "restore of %s into slot %d failed (%s); using cold prefill",
                        lease.restore_file,
                        lease.slot_id,
                        exc,
                    )
                    if exc.status in (400, 404):
                        with self.cv:
                            self._drop_snapshot_locked(
                                lease.restore_owner, lease.restore_file
                            )
                    lease.plan = "cold"
                    lease.expected = 0
                    lease.restore_owner = None
        except Exception as exc:  # pragma: no cover - defensive path
            prep_error = exc
            self.log.exception("unexpected error preparing slot %d", lease.slot_id)
        finally:
            with self.cv:
                if lease.restore_file:
                    remaining = self._in_flight.get(lease.restore_file, 0) - 1
                    if remaining <= 0:
                        self._in_flight.pop(lease.restore_file, None)
                    else:
                        self._in_flight[lease.restore_file] = remaining
                    self._flush_pending_deletes_locked()
                if prev_owner:
                    self._transitioning.discard(prev_owner)
                if (
                    prep_error is None
                    and lease.restore_attempted
                    and lease.plan in ("restore", "shared")
                    and lease.restore_owner
                ):
                    self.store.touch(lease.restore_owner, time.time())
                self.cv.notify_all()

        if prep_error is not None:
            self.abort(lease, status="error")
            raise prep_error
        return lease

    # -- verification -----------------------------------------------------

    @staticmethod
    def classify(
        lease: Lease, actual_reused: int | None, prompt_tokens_actual: int | None
    ) -> tuple[bool | None, bool]:
        """Return (verified, ineffective_restore) from engine-reported reuse.

        A restore is verified when the engine reports at least 98% (minus 8
        tokens) of the prefix WarmCtx expected. Anything less is a miss, not a
        claimed hit; a restore/shared plan below that bar is flagged as an
        ineffective restore.
        """
        if actual_reused is None:
            return None, False
        actual = max(0, int(actual_reused))
        expected = lease.expected
        if prompt_tokens_actual is not None:
            expected = min(expected, max(0, int(prompt_tokens_actual)))
        if expected <= 0:
            return False, False
        tolerance = max(8, math.ceil(expected * 0.02))
        if actual >= expected - tolerance:
            return True, False
        ineffective = lease.plan in ("restore", "shared")
        return False, ineffective

    # -- finish / abort ---------------------------------------------------

    def finish(
        self,
        lease: Lease,
        *,
        actual_reused: int | None = None,
        prompt_tokens_actual: int | None = None,
        computed_tokens: int | None = None,
        prefill_ms: float | None = None,
        predicted_n: int | None = None,
        wall_ms: float = 0.0,
        ttft_ms: float | None = None,
        save: bool = True,
    ) -> Outcome:
        if lease._closed:
            raise RuntimeError("lease already closed")
        verified, ineffective = self.classify(
            lease, actual_reused, prompt_tokens_actual
        )
        prompt_total = (
            int(prompt_tokens_actual)
            if prompt_tokens_actual is not None
            else len(lease.prompt_tokens)
        )
        if computed_tokens is None and actual_reused is not None:
            computed_tokens = max(0, prompt_total - max(0, int(actual_reused)))

        now = time.time()
        save_ok = False
        save_ms = 0.0
        if save and len(lease.prompt_tokens):
            try:
                save_ok, save_ms = self._persist_slot(
                    lease.key,
                    lease.session_id,
                    lease.slot_id,
                    lease.prompt_tokens,
                    lease.n_msgs,
                    now,
                )
            except Exception:  # pragma: no cover - defensive path
                self.log.exception("unexpected error committing snapshot")

        slot = self.slots[lease.slot_id]
        with self.cv:
            if slot.owner == lease.key and slot.busy:
                slot.owner = lease.key
                slot.owner_session_id = lease.session_id
                slot.owner_tokens = (
                    lease.prompt_tokens
                    if isinstance(lease.prompt_tokens, array)
                    else array("I", lease.prompt_tokens)
                )
                slot.owner_n_msgs = lease.n_msgs
                slot.last_used = now
                slot.busy = False
                slot.dirty = not save_ok
                self._owner_slot[lease.key] = slot.id
                if verified and lease.restore_owner:
                    self.store.record_restore(lease.restore_owner)
                if ineffective and lease.restore_owner:
                    self.store.record_ineffective(lease.restore_owner)
                lease._closed = True
                self.cv.notify_all()

        outcome = Outcome(
            plan=lease.plan,
            expected_tokens=lease.expected,
            actual_reused=actual_reused,
            prompt_tokens=prompt_total,
            computed_tokens=computed_tokens,
            prefill_ms=prefill_ms,
            predicted_n=predicted_n,
            wall_ms=wall_ms,
            ttft_ms=ttft_ms,
            restore_attempted=lease.restore_attempted,
            restore_ms=lease.restore_ms,
            save_ms=save_ms,
            verified=verified,
            ineffective=ineffective,
            saved_snapshot=save_ok,
            status="completed",
        )
        self.stats.record(outcome)
        return outcome

    def abort(self, lease: Lease, *, status: str = "aborted", wall_ms: float = 0.0) -> Outcome:
        if lease._closed:
            return Outcome(plan=lease.plan, status=status, wall_ms=wall_ms)
        slot = self.slots[lease.slot_id]
        try:
            self.upstream.erase_slot(lease.slot_id)
        except (UpstreamError, OSError) as exc:
            self.log.warning(
                "could not erase slot %d after %s: %s", lease.slot_id, status, exc
            )
        now = time.time()
        with self.cv:
            if slot.owner == lease.key and slot.busy:
                slot.owner = None
                slot.owner_session_id = None
                slot.owner_tokens = None
                slot.owner_n_msgs = 0
                slot.busy = False
                slot.dirty = False
                slot.last_used = now
                if self._owner_slot.get(lease.key) == slot.id:
                    self._owner_slot.pop(lease.key, None)
            lease._closed = True
            self.cv.notify_all()
        outcome = Outcome(
            plan=lease.plan,
            expected_tokens=lease.expected,
            restore_attempted=lease.restore_attempted,
            restore_ms=lease.restore_ms,
            wall_ms=wall_ms,
            status=status,
        )
        self.stats.record(outcome)
        return outcome

    # -- administration ---------------------------------------------------

    def purge(self, key: str) -> dict[str, Any]:
        slot = None
        with self.cv:
            sid = self._owner_slot.get(key)
            if sid is not None:
                slot = self.slots[sid]
                if slot.busy:
                    raise BusyError("session is currently processing")
                slot.busy = True
                self._owner_slot.pop(key, None)
                slot.owner = None
                slot.owner_session_id = None
                slot.owner_tokens = None
                slot.owner_n_msgs = 0
                slot.dirty = False
            removed = self.store.drop_snapshot(key)
            if removed:
                self._safe_delete_locked(removed)
            self.cv.notify_all()

        live_erased = False
        if slot is not None:
            try:
                self.upstream.erase_slot(slot.id)
                live_erased = True
            except (UpstreamError, OSError) as exc:
                self.log.warning("could not erase slot %d during purge: %s", slot.id, exc)
            with self.cv:
                slot.busy = False
                slot.last_used = time.time()
                self.cv.notify_all()
        if removed or live_erased:
            self.stats.note_purge(1)
        return {
            "key": key,
            "snapshot_removed": bool(removed),
            "live_slot_erased": live_erased,
        }

    def purge_all(self) -> dict[str, Any]:
        with self.cv:
            if any(s.busy for s in self._slots):
                raise BusyError("one or more slots are currently processing")
            for slot in self._slots:
                slot.busy = True
                slot.owner = None
                slot.owner_session_id = None
                slot.owner_tokens = None
                slot.owner_n_msgs = 0
                slot.dirty = False
            self._owner_slot.clear()
            self.cv.notify_all()
        records = self.store.purge_all()
        erased = 0
        for slot in self._slots:
            try:
                self.upstream.erase_slot(slot.id)
                erased += 1
            except (UpstreamError, OSError) as exc:
                self.log.warning("could not erase slot %d during purge: %s", slot.id, exc)
        with self.cv:
            for slot in self._slots:
                slot.busy = False
                slot.last_used = time.time()
            self.cv.notify_all()
        self.stats.note_purge(max(1, len(records) + erased))
        return {
            "snapshots_removed": len(records),
            "live_slots_erased": erased,
        }

    # -- reporting --------------------------------------------------------

    def slots_report(self) -> list[dict[str, Any]]:
        with self.cv:
            out = []
            for slot in self._slots:
                out.append(
                    {
                        "id": slot.id,
                        "n_ctx": slot.n_ctx,
                        "busy": slot.busy,
                        "owner_key": slot.owner,
                        "owner_session": slot.owner_session_id,
                        "live_prompt_tokens": len(slot.owner_tokens)
                        if slot.owner_tokens
                        else 0,
                        "dirty": slot.dirty,
                        "last_used_at": slot.last_used,
                    }
                )
            return out

    def live_keys(self) -> set[str]:
        with self.cv:
            return set(self._owner_slot)
