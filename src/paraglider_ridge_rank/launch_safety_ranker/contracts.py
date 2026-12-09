from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SafetyRankerConfig:
    """Hyperparameters for batch-invariant launch scoring and OOD energy gating."""

    temperature: float = 1.25
    ood_energy_threshold: float = -1.2
    ood_zscore_cap: float = 6.5
    max_raw_logit: float = 500.0
    min_raw_logit: float = -500.0


@dataclass(frozen=True)
class RankedSiteCandidate:
    """Scored launch candidate with calibrated probability and Helmholtz energy."""

    site_id: str
    site_name: str
    ridge_zone: str
    terrain_type: str
    aspect_bucket: str
    launch_azimuth_deg: float
    raw_logit: float
    head_logits: tuple[float, ...]
    calibrated_prob: float
    helmholtz_energy: float
    ood_rejected: bool
    eligible: bool
    valid: bool
    thermal_lift_ms: float
    thermal_peak_utc: str
    shear_warnings: tuple[dict[str, Any], ...]
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "ridge_zone": self.ridge_zone,
            "terrain_type": self.terrain_type,
            "aspect_bucket": self.aspect_bucket,
            "launch_azimuth_deg": self.launch_azimuth_deg,
            "raw_logit": self.raw_logit,
            "head_logits": list(self.head_logits),
            "calibrated_prob": self.calibrated_prob,
            "helmholtz_energy": self.helmholtz_energy,
            "ood_rejected": self.ood_rejected,
            "eligible": self.eligible,
            "valid": self.valid,
            "thermal_lift_ms": self.thermal_lift_ms,
            "thermal_peak_utc": self.thermal_peak_utc,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class SafetyRankBatchResult:
    """Output of launch_safety_ranker over a candidate batch."""

    request_id: str
    config_hash: str
    candidates: tuple[RankedSiteCandidate, ...]
    batch_logsumexp: float
    ood_rejected_ids: tuple[str, ...]
    cache_hit: bool
    valid_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "batch_logsumexp": self.batch_logsumexp,
            "ood_rejected_ids": list(self.ood_rejected_ids),
            "cache_hit": self.cache_hit,
            "valid_count": self.valid_count,
            "candidates": [c.to_dict() for c in self.candidates],
        }
