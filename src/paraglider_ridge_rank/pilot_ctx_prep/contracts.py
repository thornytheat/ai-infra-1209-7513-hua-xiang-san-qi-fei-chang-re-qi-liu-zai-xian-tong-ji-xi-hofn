from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_WING_RATINGS = ("EN-A", "EN-B", "EN-C", "EN-D")

CARDINAL_AZIMUTH_DEG: dict[str, float] = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}

DEFAULT_WING_LIMITS: dict[str, dict[str, float]] = {
    "EN-A": {"max_wind_ms": 6.5, "max_crosswind_ms": 2.5, "max_turbulence": 0.35},
    "EN-B": {"max_wind_ms": 8.5, "max_crosswind_ms": 3.5, "max_turbulence": 0.50},
    "EN-C": {"max_wind_ms": 10.5, "max_crosswind_ms": 4.5, "max_turbulence": 0.68},
    "EN-D": {"max_wind_ms": 12.5, "max_crosswind_ms": 5.5, "max_turbulence": 0.85},
}


@dataclass(frozen=True)
class PilotRawInput:
    """Raw pilot dispatch request before canonicalization."""

    request_id: str
    wing_rating: str
    orientation: str | float | int
    wind_speed: str | float | int
    launch_time_utc: str
    top_k: int = 5


@dataclass(frozen=True)
class PilotContext:
    """Normalized pilot wing rating, orientation azimuth, and wind ceiling."""

    request_id: str
    wing_rating: str
    rating_rank: int
    target_azimuth_deg: float
    aspect_bucket: str
    preferred_wind_ms: float
    max_wind_ms: float
    max_crosswind_ms: float
    max_turbulence: float
    launch_time_utc: str
    top_k: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "wing_rating": self.wing_rating,
            "rating_rank": self.rating_rank,
            "target_azimuth_deg": self.target_azimuth_deg,
            "aspect_bucket": self.aspect_bucket,
            "preferred_wind_ms": self.preferred_wind_ms,
            "max_wind_ms": self.max_wind_ms,
            "max_crosswind_ms": self.max_crosswind_ms,
            "max_turbulence": self.max_turbulence,
            "launch_time_utc": self.launch_time_utc,
            "top_k": self.top_k,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class SiteSuitabilityResult:
    """Safety envelope verdict for a single launch site against a pilot context."""

    site_id: str
    eligible: bool
    wind_head_ms: float
    wind_cross_ms: float
    azimuth_delta_deg: float
    reason_codes: tuple[str, ...]
