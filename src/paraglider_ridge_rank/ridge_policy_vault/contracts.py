from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyRevision:
    """Immutable snapshot of active or historical ridge ranking policy."""

    policy_id: str
    version: int
    config_hash: str
    payload: dict[str, Any]
    actor: str
    note: str
    created_utc: str
    is_active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "config_hash": self.config_hash,
            "payload": self.payload,
            "actor": self.actor,
            "note": self.note,
            "created_utc": self.created_utc,
            "is_active": self.is_active,
        }


@dataclass(frozen=True)
class PolicyTransitionReceipt:
    """Receipt emitted after policy publish or rollback with cache invalidations."""

    action: str
    revision: PolicyRevision
    previous_config_hash: str
    invalidated_modules: dict[str, int]
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "revision": self.revision.to_dict(),
            "previous_config_hash": self.previous_config_hash,
            "invalidated_modules": dict(self.invalidated_modules),
            "reason_codes": list(self.reason_codes),
        }
