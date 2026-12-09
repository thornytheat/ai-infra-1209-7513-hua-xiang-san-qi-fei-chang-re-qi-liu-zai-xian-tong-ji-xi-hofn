from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JournalEntry:
    """Single immutable SHA-256 hash-chained ranking audit record."""

    seq_id: int
    request_id: str
    config_hash: str
    prev_hash: str
    entry_hash: str
    created_utc: str
    payload: dict[str, Any]
    deduplicated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "created_utc": self.created_utc,
            "deduplicated": self.deduplicated,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class ChainVerificationResult:
    """Result of full SHA-256 hash-chain integrity verification."""

    valid: bool
    checked_count: int
    broken_seq_id: int | None
    reason_code: str
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_count": self.checked_count,
            "broken_seq_id": self.broken_seq_id,
            "reason_code": self.reason_code,
            "head_hash": self.head_hash,
        }


@dataclass(frozen=True)
class JournalExportResult:
    """Metadata returned by atomic temp-file fsync + os.replace JSON export."""

    output_path: str
    entry_count: int
    config_hash: str
    chain_valid: bool
    export_sha256: str
    bytes_written: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "entry_count": self.entry_count,
            "config_hash": self.config_hash,
            "chain_valid": self.chain_valid,
            "export_sha256": self.export_sha256,
            "bytes_written": self.bytes_written,
            "reason_codes": list(self.reason_codes),
        }
