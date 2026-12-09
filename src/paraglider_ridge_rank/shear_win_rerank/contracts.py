from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ShearWinConfig:
    """Configuration for half-open UTC shear filtering and thermal decay scoring."""

    thermal_half_life_min: float = 90.0
    min_thermal_decay_factor: float = 0.2
    base_score_weight: float = 0.65
    thermal_score_weight: float = 0.35


@dataclass(frozen=True)
class UtcHalfOpenInterval:
    """Half-open UTC time interval [start_epoch, end_epoch)."""

    start_epoch: float
    end_epoch: float
    start_utc: str
    end_utc: str
    severity: str = "moderate"

    def contains(self, instant_epoch: float) -> bool:
        return self.start_epoch <= instant_epoch < self.end_epoch

    def duration_seconds(self) -> float:
        return max(0.0, self.end_epoch - self.start_epoch)


@dataclass(frozen=True)
class FinalLaunchSlot:
    """Final ranked launch site after shear-window gating and thermal decay scoring."""

    site_id: str
    site_name: str
    ridge_zone: str
    terrain_type: str
    aspect_bucket: str
    launch_azimuth_deg: float
    final_rank: int
    base_score: float
    thermal_decay_factor: float
    final_score: float
    launch_time_utc: str
    thermal_peak_utc: str
    merged_shear_seconds: float
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "ridge_zone": self.ridge_zone,
            "terrain_type": self.terrain_type,
            "aspect_bucket": self.aspect_bucket,
            "launch_azimuth_deg": self.launch_azimuth_deg,
            "final_rank": self.final_rank,
            "base_score": self.base_score,
            "thermal_decay_factor": self.thermal_decay_factor,
            "final_score": self.final_score,
            "launch_time_utc": self.launch_time_utc,
            "thermal_peak_utc": self.thermal_peak_utc,
            "merged_shear_seconds": self.merged_shear_seconds,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class ExcludedShearSite:
    """Site blocked due to half-open wind-shear warning or expired thermal window."""

    site_id: str
    aspect_bucket: str
    terrain_type: str
    merged_shear_seconds: float
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "aspect_bucket": self.aspect_bucket,
            "terrain_type": self.terrain_type,
            "merged_shear_seconds": self.merged_shear_seconds,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class ShearRerankResult:
    """Result of shear_win_rerank stage."""

    launch_time_utc: str
    config_hash: str
    final_slots: tuple[FinalLaunchSlot, ...]
    excluded_sites: tuple[ExcludedShearSite, ...]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "launch_time_utc": self.launch_time_utc,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "final_slots": [item.to_dict() for item in self.final_slots],
            "excluded_sites": [item.to_dict() for item in self.excluded_sites],
        }
