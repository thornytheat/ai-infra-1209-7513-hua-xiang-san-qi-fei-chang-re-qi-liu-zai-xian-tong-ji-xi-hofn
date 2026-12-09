from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY
from paraglider_ridge_rank.ridge_wal_db import RidgeWalStore
from paraglider_ridge_rank.shear_win_rerank.contracts import ShearRerankResult

from .contracts import ChainVerificationResult, JournalEntry, JournalExportResult

GENESIS_HASH = "0" * 64


def compute_entry_hash(
    prev_hash: str,
    request_id: str,
    config_hash: str,
    payload: dict[str, Any],
    created_utc: str,
) -> str:
    """Compute deterministic SHA-256 hash binding prev_hash and canonical payload."""
    envelope = {
        "prev_hash": prev_hash,
        "request_id": request_id,
        "config_hash": config_hash,
        "created_utc": created_utc,
        "payload": payload,
    }
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_hash_chain(entries: Sequence[JournalEntry | dict[str, Any]]) -> ChainVerificationResult:
    """Verify prev_hash linkage and recomputed SHA-256 digests across all entries."""
    if not entries:
        return ChainVerificationResult(
            valid=True,
            checked_count=0,
            broken_seq_id=None,
            reason_code="EMPTY_CHAIN_VALID",
            head_hash=GENESIS_HASH,
        )

    expected_prev = GENESIS_HASH
    last_hash = GENESIS_HASH
    for idx, raw in enumerate(entries, 1):
        if isinstance(raw, JournalEntry):
            seq_id = raw.seq_id
            req_id = raw.request_id
            cfg_hash = raw.config_hash
            prev_h = raw.prev_hash
            entry_h = raw.entry_hash
            created_utc = raw.created_utc
            payload = raw.payload
        else:
            seq_id = int(raw.get("seq_id", idx))
            req_id = str(raw.get("request_id", ""))
            cfg_hash = str(raw.get("config_hash", ""))
            prev_h = str(raw.get("prev_hash", ""))
            entry_h = str(raw.get("entry_hash", ""))
            created_utc = str(raw.get("created_utc", ""))
            payload = dict(raw.get("payload", {}))

        if prev_h != expected_prev:
            return ChainVerificationResult(
                valid=False,
                checked_count=idx,
                broken_seq_id=seq_id,
                reason_code="PREV_HASH_MISMATCH",
                head_hash=last_hash,
            )
        recomputed = compute_entry_hash(prev_h, req_id, cfg_hash, payload, created_utc)
        if recomputed != entry_h:
            return ChainVerificationResult(
                valid=False,
                checked_count=idx,
                broken_seq_id=seq_id,
                reason_code="ENTRY_DIGEST_TAMPERED",
                head_hash=last_hash,
            )
        expected_prev = entry_h
        last_hash = entry_h

    return ChainVerificationResult(
        valid=True,
        checked_count=len(entries),
        broken_seq_id=None,
        reason_code="OK",
        head_hash=last_hash,
    )


class GliderRankJournalService:
    """Hash-chained ranking audit journal with config_hash cache and atomic JSON export."""

    def __init__(self, store: RidgeWalStore, cache_capacity: int = DEFAULT_CACHE_CAPACITY) -> None:
        self.store = store
        self.active_config_hash = "bootstrap"
        self.invalidation_count = 0
        self._summary_cache: BoundedLruCache[str, dict[str, Any]] = BoundedLruCache(cache_capacity)

    @property
    def cache_stats(self) -> dict[str, Any]:
        return self._summary_cache.stats()

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        self.active_config_hash = new_config_hash
        self.invalidation_count += 1
        return cleared

    def record_rerank(
        self,
        request_id: str,
        config_hash: str,
        rerank_result: ShearRerankResult,
        extra_meta: dict[str, Any] | None = None,
    ) -> JournalEntry:
        """Record a dispatch audit entry, idempotently per request_id.

        A retry carrying the same ``request_id`` never appends a second row
        and never extends the hash chain: the original entry is returned with
        ``deduplicated=True`` so callers can tell replay traffic apart.
        """

        existing_row = self.store.find_journal_by_request_id(request_id)
        if existing_row is not None:
            self.active_config_hash = existing_row["config_hash"]
            return JournalEntry(
                seq_id=existing_row["seq_id"],
                request_id=existing_row["request_id"],
                config_hash=existing_row["config_hash"],
                prev_hash=existing_row["prev_hash"],
                entry_hash=existing_row["entry_hash"],
                created_utc=existing_row["created_utc"],
                payload=existing_row["payload"],
                deduplicated=True,
            )

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = {
            "launch_time_utc": rerank_result.launch_time_utc,
            "final_site_ids": [s.site_id for s in rerank_result.final_slots],
            "final_aspects": [s.aspect_bucket for s in rerank_result.final_slots],
            "excluded_site_ids": [e.site_id for e in rerank_result.excluded_sites],
            "final_slots": [s.to_dict() for s in rerank_result.final_slots],
            "excluded_sites": [e.to_dict() for e in rerank_result.excluded_sites],
            "meta": extra_meta or {},
        }
        _, prev_hash = self.store.last_journal_hash()
        entry_hash = compute_entry_hash(prev_hash, request_id, config_hash, payload, created_utc)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        seq_id, inserted = self.store.append_journal_row(
            request_id=request_id,
            config_hash=config_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload_json=payload_json,
            created_utc=created_utc,
        )
        if not inserted:
            # A racing retry won the insert inside the write transaction;
            # return the persisted original rather than a fabricated entry.
            winner = self.store.find_journal_by_request_id(request_id)
            assert winner is not None
            self.active_config_hash = winner["config_hash"]
            return JournalEntry(
                seq_id=winner["seq_id"],
                request_id=winner["request_id"],
                config_hash=winner["config_hash"],
                prev_hash=winner["prev_hash"],
                entry_hash=winner["entry_hash"],
                created_utc=winner["created_utc"],
                payload=winner["payload"],
                deduplicated=True,
            )
        self.active_config_hash = config_hash
        self._summary_cache.clear()
        return JournalEntry(
            seq_id=seq_id,
            request_id=request_id,
            config_hash=config_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_utc=created_utc,
            payload=payload,
            deduplicated=False,
        )

    def list_entries(self, limit: int = 100) -> list[JournalEntry]:
        rows = self.store.fetch_journal_rows(limit=limit)
        return [
            JournalEntry(
                seq_id=row["seq_id"],
                request_id=row["request_id"],
                config_hash=row["config_hash"],
                prev_hash=row["prev_hash"],
                entry_hash=row["entry_hash"],
                created_utc=row["created_utc"],
                payload=row["payload"],
            )
            for row in rows
        ]

    def get_cached_summary(self, config_hash: str | None = None) -> dict[str, Any]:
        eff_hash = config_hash or self.active_config_hash
        if eff_hash == self.active_config_hash:
            cached = self._summary_cache.get(eff_hash)
            if cached is not None:
                hydrated = dict(cached)
                hydrated["cache_hit"] = True
                return hydrated
        entries = self.list_entries(limit=500)
        verification = verify_hash_chain(entries)
        summary = {
            "config_hash": eff_hash,
            "total_entries": len(entries),
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
            "latest_request_id": entries[-1].request_id if entries else "",
            "cache_hit": False,
        }
        self.active_config_hash = eff_hash
        self._summary_cache.set(eff_hash, dict(summary))
        return summary

    def verify_persisted_chain(self, limit: int = 1000) -> ChainVerificationResult:
        return verify_hash_chain(self.list_entries(limit=limit))

    def export_atomic_json(self, output_path: str | Path, limit: int = 500) -> JournalExportResult:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_entries(limit=limit)
        verification = verify_hash_chain(entries)
        document = {
            "config_hash": self.active_config_hash,
            "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verification": verification.to_dict(),
            "entries": [entry.to_dict() for entry in entries],
        }
        raw_bytes = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        export_sha = hashlib.sha256(raw_bytes).hexdigest()

        fd, tmp_name = tempfile.mkstemp(prefix=".journal_", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            try:
                dir_fd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return JournalExportResult(
            output_path=str(target),
            entry_count=len(entries),
            config_hash=self.active_config_hash,
            chain_valid=verification.valid,
            export_sha256=export_sha,
            bytes_written=len(raw_bytes),
            reason_codes=("OK",) if verification.valid else ("CHAIN_INTEGRITY_WARNING",),
        )
