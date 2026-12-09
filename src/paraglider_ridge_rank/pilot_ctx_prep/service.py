from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import re
import unicodedata
from typing import Any

from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY

from .contracts import (
    CARDINAL_AZIMUTH_DEG,
    DEFAULT_WING_LIMITS,
    PilotContext,
    PilotRawInput,
    SiteSuitabilityResult,
    VALID_WING_RATINGS,
)

_WIND_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z/]*)\s*$")
_RATING_ORDER = {code: idx + 1 for idx, code in enumerate(VALID_WING_RATINGS)}


class PilotInputError(ValueError):
    """Raised when pilot wing rating, orientation, or wind bounds cannot be parsed."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        super().__init__(f"{reason_code}: {detail}")


def _clean_text(raw: Any) -> str:
    text = unicodedata.normalize("NFKC", str(raw))
    return text.replace("\ufeff", "").replace("\u200b", "").strip()


def normalize_wing_rating(raw_rating: Any) -> tuple[str, int]:
    cleaned = _clean_text(raw_rating).upper().replace("_", "-").replace(" ", "")
    if cleaned in {"A", "B", "C", "D"}:
        cleaned = f"EN-{cleaned}"
    elif cleaned.startswith("EN") and not cleaned.startswith("EN-"):
        cleaned = f"EN-{cleaned[2:]}"
    if cleaned not in _RATING_ORDER:
        raise PilotInputError("INVALID_WING_RATING", f"unsupported wing rating: {raw_rating!r}")
    return cleaned, _RATING_ORDER[cleaned]


def normalize_orientation_deg(raw_orientation: Any) -> tuple[float, str]:
    if isinstance(raw_orientation, (int, float)) and not isinstance(raw_orientation, bool):
        deg = float(raw_orientation)
        if not math.isfinite(deg):
            raise PilotInputError("INVALID_ORIENTATION", "orientation must be finite")
        wrapped = deg % 360.0
        return round(wrapped, 4), azimuth_to_cardinal(wrapped)
    cleaned = _clean_text(raw_orientation).upper()
    if not cleaned:
        raise PilotInputError("INVALID_ORIENTATION", "empty orientation")
    if cleaned in CARDINAL_AZIMUTH_DEG:
        deg = CARDINAL_AZIMUTH_DEG[cleaned]
        return deg, azimuth_to_cardinal(deg)
    try:
        deg = float(cleaned.rstrip("°"))
    except ValueError as exc:
        raise PilotInputError("INVALID_ORIENTATION", f"unrecognized orientation: {raw_orientation!r}") from exc
    if not math.isfinite(deg):
        raise PilotInputError("INVALID_ORIENTATION", "orientation must be finite")
    wrapped = deg % 360.0
    return round(wrapped, 4), azimuth_to_cardinal(wrapped)


def azimuth_to_cardinal(deg: float) -> str:
    wrapped = deg % 360.0
    sectors = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(((wrapped + 22.5) % 360.0) // 45.0)
    return sectors[idx]


def normalize_wind_speed_ms(raw_speed: Any) -> float:
    if isinstance(raw_speed, (int, float)) and not isinstance(raw_speed, bool):
        val = float(raw_speed)
        if not math.isfinite(val) or val < 0.0:
            raise PilotInputError("INVALID_WIND_SPEED", f"negative or non-finite wind speed: {raw_speed!r}")
        return round(val, 4)
    cleaned = _clean_text(raw_speed).lower()
    match = _WIND_PATTERN.match(cleaned)
    if not match:
        raise PilotInputError("INVALID_WIND_SPEED", f"cannot parse wind speed: {raw_speed!r}")
    numeric = float(match.group(1))
    unit = match.group(2)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise PilotInputError("INVALID_WIND_SPEED", f"negative wind speed: {raw_speed!r}")
    if unit in {"", "m/s", "ms"}:
        converted = numeric
    elif unit in {"km/h", "kmh", "kph"}:
        converted = numeric / 3.6
    elif unit in {"kt", "kts", "knot", "knots"}:
        converted = numeric * 0.514444
    else:
        raise PilotInputError("INVALID_WIND_SPEED", f"unsupported wind unit {unit!r}")
    return round(converted, 4)


def normalize_utc_timestamp(raw_ts: Any) -> str:
    cleaned = _clean_text(raw_ts)
    if not cleaned:
        raise PilotInputError("INVALID_TIMESTAMP", "empty launch timestamp")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise PilotInputError("INVALID_TIMESTAMP", f"invalid ISO timestamp: {raw_ts!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def angular_diff_deg(a_deg: float, b_deg: float) -> float:
    diff = abs((a_deg - b_deg) % 360.0)
    return diff if diff <= 180.0 else 360.0 - diff


class PilotContextService:
    """Normalizes pilot wing ratings, orientations, and safety wind limits."""

    def __init__(
        self,
        wing_limits: dict[str, dict[str, float]] | None = None,
        cache_capacity: int = DEFAULT_CACHE_CAPACITY,
    ) -> None:
        self._limits = {k: dict(v) for k, v in (wing_limits or DEFAULT_WING_LIMITS).items()}
        # Site envelopes only depend on the pilot safety bounds and the site
        # telemetry; caching them avoids re-normalizing the same site on every
        # replay pass.  Cleared whenever wing limits change.
        self._envelope_cache: BoundedLruCache[str, SiteSuitabilityResult] = BoundedLruCache(cache_capacity)

    @property
    def cache_stats(self) -> dict[str, Any]:
        return self._envelope_cache.stats()

    def update_limits(self, wing_limits: dict[str, dict[str, float]]) -> None:
        self._limits = {k: dict(v) for k, v in wing_limits.items()}
        self._envelope_cache.clear()

    def _envelope_cache_key(self, pilot: PilotContext, site: dict[str, Any]) -> str:
        payload = {
            "rating": pilot.wing_rating,
            "rating_rank": pilot.rating_rank,
            "max_wind_ms": pilot.max_wind_ms,
            "max_crosswind_ms": pilot.max_crosswind_ms,
            "max_turbulence": pilot.max_turbulence,
            "azimuth": pilot.target_azimuth_deg,
            "site": {
                "min_wing_rating": site.get("min_wing_rating", "EN-A"),
                "wind_speed_ms": site.get("wind_speed_ms", 0.0),
                "wind_dir_deg": site.get("wind_dir_deg", 0.0),
                "launch_azimuth_deg": site.get("launch_azimuth_deg", 0.0),
                "turbulence_idx": site.get("turbulence_idx", 0.0),
            },
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def prepare(self, raw: PilotRawInput | dict[str, Any]) -> PilotContext:
        if isinstance(raw, dict):
            req_id = _clean_text(raw.get("request_id", "")) or "REQ-AUTO"
            wing_raw = raw.get("wing_rating")
            orient_raw = raw.get("orientation")
            wind_raw = raw.get("wind_speed")
            ts_raw = raw.get("launch_time_utc")
            top_k_raw = raw.get("top_k", 5)
        else:
            req_id = _clean_text(raw.request_id) or "REQ-AUTO"
            wing_raw = raw.wing_rating
            orient_raw = raw.orientation
            wind_raw = raw.wind_speed
            ts_raw = raw.launch_time_utc
            top_k_raw = raw.top_k

        if isinstance(top_k_raw, bool) or not isinstance(top_k_raw, int) or top_k_raw <= 0:
            raise PilotInputError("INVALID_TOP_K", f"top_k must be positive integer, got {top_k_raw!r}")

        rating, rating_rank = normalize_wing_rating(wing_raw)
        azimuth_deg, aspect_bucket = normalize_orientation_deg(orient_raw)
        wind_ms = normalize_wind_speed_ms(wind_raw)
        launch_utc = normalize_utc_timestamp(ts_raw)
        bounds = self._limits.get(rating, DEFAULT_WING_LIMITS[rating])

        reasons: list[str] = []
        max_wind = float(bounds["max_wind_ms"])
        if wind_ms > max_wind:
            reasons.append("PILOT_WIND_CAPPED_TO_RATING")
            wind_ms = max_wind

        return PilotContext(
            request_id=req_id,
            wing_rating=rating,
            rating_rank=rating_rank,
            target_azimuth_deg=azimuth_deg,
            aspect_bucket=aspect_bucket,
            preferred_wind_ms=wind_ms,
            max_wind_ms=max_wind,
            max_crosswind_ms=float(bounds["max_crosswind_ms"]),
            max_turbulence=float(bounds["max_turbulence"]),
            launch_time_utc=launch_utc,
            top_k=top_k_raw,
            reason_codes=tuple(reasons) if reasons else ("OK",),
        )

    def check_site_envelope(self, pilot: PilotContext, site: dict[str, Any]) -> SiteSuitabilityResult:
        key = self._envelope_cache_key(pilot, site)
        cached = self._envelope_cache.get(key)
        if cached is not None:
            return cached
        result = self._compute_site_envelope(pilot, site)
        self._envelope_cache.set(key, result)
        return result

    def _compute_site_envelope(self, pilot: PilotContext, site: dict[str, Any]) -> SiteSuitabilityResult:
        site_id = str(site.get("site_id", "UNKNOWN"))
        min_rating_raw = site.get("min_wing_rating", "EN-A")
        _, min_rank = normalize_wing_rating(min_rating_raw)
        site_wind = normalize_wind_speed_ms(site.get("wind_speed_ms", 0.0))
        wind_dir = float(site.get("wind_dir_deg", 0.0)) % 360.0
        launch_az = float(site.get("launch_azimuth_deg", 0.0)) % 360.0
        turbulence = float(site.get("turbulence_idx", 0.0))

        delta_rad = math.radians(wind_dir - launch_az)
        headwind = site_wind * math.cos(delta_rad)
        crosswind = abs(site_wind * math.sin(delta_rad))
        az_delta = angular_diff_deg(pilot.target_azimuth_deg, launch_az)

        reasons: list[str] = []
        if pilot.rating_rank < min_rank:
            reasons.append("WING_RATING_BELOW_SITE_MIN")
        if site_wind > pilot.max_wind_ms:
            reasons.append("WING_RATING_EXCEEDED")
        if crosswind > pilot.max_crosswind_ms:
            reasons.append("CROSSWIND_LIMIT_EXCEEDED")
        if headwind < -0.5:
            reasons.append("TAILWIND_LAUNCH_RISK")
        if turbulence > pilot.max_turbulence:
            reasons.append("TURBULENCE_ABOVE_RATING")

        eligible = len(reasons) == 0
        return SiteSuitabilityResult(
            site_id=site_id,
            eligible=eligible,
            wind_head_ms=round(headwind, 4),
            wind_cross_ms=round(crosswind, 4),
            azimuth_delta_deg=round(az_delta, 4),
            reason_codes=tuple(reasons) if reasons else ("OK",),
        )
