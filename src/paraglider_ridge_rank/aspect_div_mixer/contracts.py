from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AspectMixConfig:
    """Configuration for Hamilton category quotas and sliding-window aspect scattering."""

    max_consecutive_aspect: int = 1
    sliding_window_size: int = 3
    diversity_penalty: float = 0.35
    category_weights: dict[str, float] = field(
        default_factory=lambda: {
            "ridge_soaring": 0.35,
            "thermal_bowl": 0.30,
            "coastal_cliff": 0.20,
            "alpine_launch": 0.15,
        }
    )
    category_min_quotas: dict[str, int] = field(
        default_factory=lambda: {
            "ridge_soaring": 1,
            "thermal_bowl": 1,
            "coastal_cliff": 0,
            "alpine_launch": 0,
        }
    )


@dataclass(frozen=True)
class DiversifiedCandidate:
    """Candidate selected after quota allocation and sliding-window aspect scattering."""

    site_id: str
    site_name: str
    ridge_zone: str
    terrain_type: str
    aspect_bucket: str
    launch_azimuth_deg: float
    base_score: float
    diversity_adjusted_score: float
    thermal_lift_ms: float
    thermal_peak_utc: str
    shear_warnings: tuple[dict[str, Any], ...]
    mix_rank: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "ridge_zone": self.ridge_zone,
            "terrain_type": self.terrain_type,
            "aspect_bucket": self.aspect_bucket,
            "launch_azimuth_deg": self.launch_azimuth_deg,
            "base_score": self.base_score,
            "diversity_adjusted_score": self.diversity_adjusted_score,
            "thermal_lift_ms": self.thermal_lift_ms,
            "thermal_peak_utc": self.thermal_peak_utc,
            "mix_rank": self.mix_rank,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class AspectMixResult:
    """Result bundle from aspect_div_mixer including quota conservation proof."""

    requested_slots: int
    allocated_slots: int
    terrain_quotas: dict[str, int]
    aspect_distribution: dict[str, int]
    max_consecutive_aspect_run: int
    selected: tuple[DiversifiedCandidate, ...]
    dropped_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_slots": self.requested_slots,
            "allocated_slots": self.allocated_slots,
            "terrain_quotas": dict(self.terrain_quotas),
            "aspect_distribution": dict(self.aspect_distribution),
            "max_consecutive_aspect_run": self.max_consecutive_aspect_run,
            "selected": [item.to_dict() for item in self.selected],
            "dropped_ids": list(self.dropped_ids),
        }
