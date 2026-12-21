"""Request outcomes and process-wide metrics."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class Outcome:
    plan: str
    expected_tokens: int = 0
    actual_reused: int | None = None
    prompt_tokens: int | None = None
    computed_tokens: int | None = None
    prefill_ms: float | None = None
    predicted_n: int | None = None
    wall_ms: float = 0.0
    ttft_ms: float | None = None
    restore_attempted: bool = False
    restore_ms: float = 0.0
    save_ms: float = 0.0
    verified: bool | None = None
    ineffective: bool = False
    saved_snapshot: bool = False
    status: str = "completed"  # completed | aborted | error


class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.completed = 0
        self.aborted = 0
        self.errors = 0
        self.unverified = 0
        self.plans: dict[str, int] = {}
        self.verified_hits = 0
        self.partial_hits = 0
        self.misses = 0
        self.ineffective_restores = 0
        self.prompt_tokens = 0
        self.reused_tokens = 0
        self.computed_tokens = 0
        self.prefill_ms = 0.0
        self.verified_reused_tokens = 0
        self.opportunistic_tokens = 0
        self.baseline_tokens = 0
        self.baseline_ms = 0.0
        self.ttft_count = 0
        self.ttft_ms = 0.0
        self.restore_count = 0
        self.restore_ms = 0.0
        self.save_count = 0
        self.save_ms = 0.0
        self.snapshots_saved = 0
        self.snapshots_failed = 0
        self.evictions = 0
        self.evicted_bytes = 0
        self.expirations = 0
        self.expired_bytes = 0
        self.quarantines = 0
        self.forks = 0
        self.purges = 0
        self.slot_waits = 0

    # -- recording --------------------------------------------------------

    def record(self, outcome: Outcome) -> None:
        with self.lock:
            self.requests += 1
            if outcome.status == "aborted":
                self.aborted += 1
                return
            if outcome.status == "error":
                self.errors += 1
                return
            self.completed += 1
            self.plans[outcome.plan] = self.plans.get(outcome.plan, 0) + 1
            if outcome.restore_attempted:
                self.restore_count += 1
                self.restore_ms += max(0.0, outcome.restore_ms)
            actual = outcome.actual_reused
            if actual is None:
                self.unverified += 1
            else:
                actual = max(0, int(actual))
                self.reused_tokens += actual
                if outcome.verified is True:
                    self.verified_hits += 1
                    self.verified_reused_tokens += actual
                elif outcome.expected_tokens > 0:
                    self.partial_hits += 1
                    if outcome.ineffective:
                        self.ineffective_restores += 1
                else:
                    self.misses += 1
                    if actual:
                        self.opportunistic_tokens += actual
            prompt_tokens = outcome.prompt_tokens or 0
            computed = outcome.computed_tokens or 0
            self.prompt_tokens += prompt_tokens
            self.computed_tokens += computed
            if outcome.prefill_ms is not None:
                self.prefill_ms += max(0.0, outcome.prefill_ms)
            if (
                actual is not None
                and actual == 0
                and computed > 0
                and outcome.prefill_ms is not None
            ):
                self.baseline_tokens += computed
                self.baseline_ms += max(0.0, outcome.prefill_ms)
            if outcome.ttft_ms is not None:
                self.ttft_count += 1
                self.ttft_ms += max(0.0, outcome.ttft_ms)

    def note_save(self, ok: bool, save_ms: float) -> None:
        with self.lock:
            self.save_count += 1
            self.save_ms += max(0.0, save_ms)
            if ok:
                self.snapshots_saved += 1
            else:
                self.snapshots_failed += 1

    def note_eviction(self, size: int) -> None:
        with self.lock:
            self.evictions += 1
            self.evicted_bytes += max(0, size)

    def note_expiration(self, size: int) -> None:
        with self.lock:
            self.expirations += 1
            self.expired_bytes += max(0, size)

    def note_quarantine(self) -> None:
        with self.lock:
            self.quarantines += 1

    def note_fork(self) -> None:
        with self.lock:
            self.forks += 1

    def note_purge(self, count: int) -> None:
        with self.lock:
            self.purges += count

    def note_slot_wait(self) -> None:
        with self.lock:
            self.slot_waits += 1

    # -- reporting --------------------------------------------------------

    def report(self) -> dict[str, Any]:
        with self.lock:
            ms_per_token = (
                self.baseline_ms / self.baseline_tokens
                if self.baseline_tokens > 0
                else None
            )
            est_saved_ms = (
                self.verified_reused_tokens * ms_per_token
                if ms_per_token is not None
                else None
            )
            prefill_without = (
                self.prefill_ms + est_saved_ms if est_saved_ms is not None else None
            )
            speedup = (
                prefill_without / self.prefill_ms
                if prefill_without is not None and self.prefill_ms > 0
                else None
            )
            return {
                "started_at": self.started_at,
                "uptime_s": round(time.time() - self.started_at, 1),
                "requests": self.requests,
                "completed": self.completed,
                "aborted": self.aborted,
                "errors": self.errors,
                "plans": dict(self.plans),
                "verified_hits": self.verified_hits,
                "partial_hits": self.partial_hits,
                "misses": self.misses,
                "ineffective_restores": self.ineffective_restores,
                "unverified": self.unverified,
                "hit_rate": round(self.verified_hits / self.completed, 4)
                if self.completed
                else None,
                "prompt_tokens": self.prompt_tokens,
                "reused_tokens": self.reused_tokens,
                "computed_tokens": self.computed_tokens,
                "verified_reused_tokens": self.verified_reused_tokens,
                "opportunistic_tokens": self.opportunistic_tokens,
                "prefill_ms": round(self.prefill_ms, 2),
                "ms_per_token_baseline": round(ms_per_token, 4)
                if ms_per_token is not None
                else None,
                "est_ms_saved": round(est_saved_ms, 1)
                if est_saved_ms is not None
                else None,
                "est_prompt_speedup": round(speedup, 2)
                if speedup is not None
                else None,
                "average_ttft_ms": round(self.ttft_ms / self.ttft_count, 1)
                if self.ttft_count
                else None,
                "restore_count": self.restore_count,
                "restore_ms": round(self.restore_ms, 2),
                "average_restore_ms": round(self.restore_ms / self.restore_count, 1)
                if self.restore_count
                else None,
                "save_count": self.save_count,
                "save_ms": round(self.save_ms, 2),
                "snapshots_saved": self.snapshots_saved,
                "snapshots_failed": self.snapshots_failed,
                "evictions": self.evictions,
                "evicted_bytes": self.evicted_bytes,
                "expirations": self.expirations,
                "expired_bytes": self.expired_bytes,
                "quarantines": self.quarantines,
                "forks": self.forks,
                "purges": self.purges,
                "slot_waits": self.slot_waits,
            }
