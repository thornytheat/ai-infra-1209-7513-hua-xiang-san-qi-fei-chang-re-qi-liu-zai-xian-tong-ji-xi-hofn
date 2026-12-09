from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

METEO_FEATURE_KEYS: tuple[str, ...] = (
    "wind_speed_ms",
    "thermal_lift_ms",
    "lapse_rate_c_km",
    "turbulence_idx",
    "base_pressure_hpa",
)


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Single-pass Welford summary statistics for one meteo feature."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_dev: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class NormalizedSiteFeatures:
    """Z-score normalized meteo feature vector for a single launch site."""

    site_id: str
    raw_values: tuple[float, ...]
    z_scores: tuple[float, ...]
    max_abs_z: float
    constant_features: tuple[str, ...]
    valid: bool = True
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "raw_values": list(self.raw_values),
            "z_scores": list(self.z_scores),
            "max_abs_z": self.max_abs_z,
            "constant_features": list(self.constant_features),
            "valid": self.valid,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class WelfordBatchReport:
    """Batch output bundling per-feature Welford stats and normalized vectors."""

    feature_keys: tuple[str, ...]
    stats: dict[str, WelfordFeatureStats]
    site_features: tuple[NormalizedSiteFeatures, ...]
    valid_count: int
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_keys": list(self.feature_keys),
            "valid_count": self.valid_count,
            "reason_codes": list(self.reason_codes),
            "stats": {k: v.to_dict() for k, v in self.stats.items()},
            "site_features": [item.to_dict() for item in self.site_features],
        }
