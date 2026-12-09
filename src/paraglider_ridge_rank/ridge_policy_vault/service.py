from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from paraglider_ridge_rank.glider_rank_journal.service import GliderRankJournalService
from paraglider_ridge_rank.launch_safety_ranker.contracts import SafetyRankerConfig
from paraglider_ridge_rank.launch_safety_ranker.service import LaunchSafetyRankerService
from paraglider_ridge_rank.ridge_wal_db import (
    OptimisticLockError,
    PolicyNotFoundError,
    RidgeWalStore,
    StaleDispatchError,
)
from paraglider_ridge_rank.shear_win_rerank.contracts import ShearWinConfig
from paraglider_ridge_rank.shear_win_rerank.service import ShearWinRerankService

from .contracts import PolicyRevision, PolicyTransitionReceipt

DEFAULT_POLICY_ID = "ridge-default-policy"


def compute_policy_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 config_hash over policy parameters."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def validate_policy_payload(payload: dict[str, Any]) -> None:
    """Validate critical policy bounds before committing to SQLite WAL."""
    temp = float(payload.get("temperature", 1.0))
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    half_life = float(payload.get("thermal_half_life_min", 90.0))
    if half_life <= 0.0:
        raise ValueError("thermal_half_life_min must be positive")
    max_consec = int(payload.get("max_consecutive_aspect", 1))
    if max_consec < 1:
        raise ValueError("max_consecutive_aspect must be >= 1")
    weights = payload.get("category_weights")
    if not isinstance(weights, dict) or not weights or sum(max(0.0, float(v)) for v in weights.values()) <= 0.0:
        raise ValueError("category_weights must be a non-empty mapping with positive total weight")


class RidgePolicyVaultService:
    """Optimistic-locked SQLite WAL policy vault with downstream cache invalidation."""

    def __init__(
        self,
        store: RidgeWalStore,
        policy_id: str = DEFAULT_POLICY_ID,
        ranker: LaunchSafetyRankerService | None = None,
        shear_reranker: ShearWinRerankService | None = None,
        journal: GliderRankJournalService | None = None,
    ) -> None:
        self.store = store
        self.policy_id = policy_id
        self.ranker = ranker
        self.shear_reranker = shear_reranker
        self.journal = journal
        # In-memory active revision cache: avoids a SQLite round trip per
        # dispatch while staying coherent because every mutating path
        # refreshes or invalidates it under the vault lock.
        self._active_cache: PolicyRevision | None = None
        self._cache_lock = threading.RLock()

    def bind_downstream(
        self,
        ranker: LaunchSafetyRankerService | None = None,
        shear_reranker: ShearWinRerankService | None = None,
        journal: GliderRankJournalService | None = None,
    ) -> None:
        if ranker is not None:
            self.ranker = ranker
        if shear_reranker is not None:
            self.shear_reranker = shear_reranker
        if journal is not None:
            self.journal = journal

    def load_seed_file(self, seed_path: str | Path) -> PolicyRevision:
        raw = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        return self.bootstrap(raw)

    def bootstrap(self, default_payload: dict[str, Any]) -> PolicyRevision:
        payload = dict(default_payload)
        payload.setdefault("policy_id", self.policy_id)
        validate_policy_payload(payload)
        cfg_hash = compute_policy_hash(payload)
        rec = self.store.seed_policy_if_empty(
            policy_id=self.policy_id,
            payload=payload,
            config_hash=cfg_hash,
            actor="system",
            note="bootstrap seed policy",
        )
        revision = self._to_revision(rec)
        self._propagate_config(revision)
        with self._cache_lock:
            self._active_cache = revision
        return revision

    def get_active(self) -> PolicyRevision:
        with self._cache_lock:
            if self._active_cache is not None:
                return self._active_cache
        rec = self.store.get_active_policy(self.policy_id)
        if rec is None:
            raise PolicyNotFoundError(f"no active policy for {self.policy_id}")
        revision = self._to_revision(rec)
        with self._cache_lock:
            self._active_cache = revision
        return revision

    def invalidate_active_cache(self) -> None:
        """Drop the cached active revision (used after external store changes)."""
        with self._cache_lock:
            self._active_cache = None

    def assert_dispatch_current(self, config_hash: str) -> PolicyRevision:
        """Gate dispatch emission on the policy revision still being active.

        When a shear-strategy rollback lands while a dispatch is in flight,
        the dispatch computed under the pre-rollback ``config_hash`` fails
        this check with :class:`StaleDispatchError` so the stale ranking is
        neither sent nor journaled.  Unaffected dispatches (same config
        hash as the now-active revision) pass and emit on time.
        """

        active = self.get_active()
        if config_hash != active.config_hash:
            raise StaleDispatchError(config_hash, active.config_hash)
        return active

    def list_history(self) -> list[dict[str, Any]]:
        return self.store.list_policy_versions(self.policy_id)

    def publish(
        self,
        expected_version: int,
        updates: dict[str, Any],
        actor: str = "dispatcher",
        note: str = "policy update",
    ) -> PolicyTransitionReceipt:
        current = self.get_active()
        prev_hash = current.config_hash
        merged_payload = dict(current.payload)
        for key, val in updates.items():
            if key in {"category_weights", "category_min_quotas", "wing_wind_limits_ms"} and isinstance(val, dict):
                sub = dict(merged_payload.get(key, {}))
                sub.update(val)
                merged_payload[key] = sub
            else:
                merged_payload[key] = val
        merged_payload["version"] = current.version + 1
        validate_policy_payload(merged_payload)
        new_hash = compute_policy_hash(merged_payload)

        rec = self.store.commit_policy_revision(
            policy_id=self.policy_id,
            expected_version=expected_version,
            payload=merged_payload,
            config_hash=new_hash,
            actor=actor,
            note=note,
        )
        revision = self._to_revision(rec)
        invalidated = self._propagate_config(revision)
        with self._cache_lock:
            self._active_cache = revision
        return PolicyTransitionReceipt(
            action="publish",
            revision=revision,
            previous_config_hash=prev_hash,
            invalidated_modules=invalidated,
            reason_codes=("OK",),
        )

    def rollback(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "dispatcher",
        note: str = "",
    ) -> PolicyTransitionReceipt:
        current = self.get_active()
        prev_hash = current.config_hash
        rec = self.store.rollback_policy_revision(
            policy_id=self.policy_id,
            expected_version=expected_version,
            target_version=target_version,
            actor=actor,
            note=note or f"rollback to v{target_version}",
        )
        revision = self._to_revision(rec)
        invalidated = self._propagate_config(revision)
        with self._cache_lock:
            self._active_cache = revision
        return PolicyTransitionReceipt(
            action="rollback",
            revision=revision,
            previous_config_hash=prev_hash,
            invalidated_modules=invalidated,
            reason_codes=("OK",),
        )

    def _to_revision(self, rec: dict[str, Any]) -> PolicyRevision:
        return PolicyRevision(
            policy_id=rec["policy_id"],
            version=rec["version"],
            config_hash=rec["config_hash"],
            payload=rec["payload"],
            actor=rec["actor"],
            note=rec["note"],
            created_utc=rec["created_utc"],
            is_active=True,
        )

    def _propagate_config(self, revision: PolicyRevision) -> dict[str, int]:
        invalidated: dict[str, int] = {}
        payload = revision.payload
        if self.ranker is not None:
            ranker_cfg = SafetyRankerConfig(
                temperature=float(payload.get("temperature", 1.25)),
                ood_energy_threshold=float(payload.get("ood_energy_threshold", -1.2)),
                ood_zscore_cap=float(payload.get("ood_zscore_cap", 6.5)),
            )
            cleared = self.ranker.update_config(ranker_cfg, revision.config_hash)
            invalidated["launch_safety_ranker"] = cleared
        if self.shear_reranker is not None:
            shear_cfg = ShearWinConfig(
                thermal_half_life_min=float(payload.get("thermal_half_life_min", 90.0)),
                min_thermal_decay_factor=float(payload.get("min_thermal_decay_factor", 0.2)),
            )
            cleared = self.shear_reranker.update_config(shear_cfg, revision.config_hash)
            invalidated["shear_win_rerank"] = cleared
        if self.journal is not None:
            cleared = self.journal.invalidate_cache(revision.config_hash)
            invalidated["glider_rank_journal"] = cleared
        return invalidated


__all__ = [
    "DEFAULT_POLICY_ID",
    "OptimisticLockError",
    "PolicyNotFoundError",
    "RidgePolicyVaultService",
    "StaleDispatchError",
    "compute_policy_hash",
    "validate_policy_payload",
]
