from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Sequence

from paraglider_ridge_rank.aspect_div_mixer.contracts import DiversifiedCandidate
from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY

from .contracts import (
    ExcludedShearSite,
    FinalLaunchSlot,
    ShearRerankResult,
    ShearWinConfig,
    UtcHalfOpenInterval,
)


def parse_utc_epoch(raw_ts: str) -> tuple[float, str]:
    """Parse ISO-8601 timestamp (Z or offset) to UTC Unix epoch seconds and canonical Z string."""
    cleaned = str(raw_ts).strip()
    if not cleaned:
        raise ValueError("empty timestamp")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def merge_half_open_intervals(
    warnings: Sequence[dict[str, Any]],
) -> tuple[tuple[UtcHalfOpenInterval, ...], float, tuple[str, ...]]:
    """Normalize and merge overlapping/adjacent [start, end) intervals without double counting."""
    parsed: list[UtcHalfOpenInterval] = []
    notes: list[str] = []
    for item in warnings:
        start_raw = item.get("start_utc") or item.get("start")
        end_raw = item.get("end_utc") or item.get("end")
        severity = str(item.get("severity", "moderate"))
        if not start_raw or not end_raw:
            notes.append("MALFORMED_SHEAR_INTERVAL")
            continue
        s_ep, s_iso = parse_utc_epoch(str(start_raw))
        e_ep, e_iso = parse_utc_epoch(str(end_raw))
        if s_ep >= e_ep:
            notes.append("DEGENERATE_EMPTY_INTERVAL")
            continue
        parsed.append(
            UtcHalfOpenInterval(
                start_epoch=s_ep,
                end_epoch=e_ep,
                start_utc=s_iso,
                end_utc=e_iso,
                severity=severity,
            )
        )
    if not parsed:
        return (), 0.0, tuple(dict.fromkeys(notes))

    parsed.sort(key=lambda iv: (iv.start_epoch, iv.end_epoch))
    merged: list[UtcHalfOpenInterval] = [parsed[0]]
    for nxt in parsed[1:]:
        last = merged[-1]
        if nxt.start_epoch <= last.end_epoch:
            if nxt.end_epoch > last.end_epoch:
                merged[-1] = UtcHalfOpenInterval(
                    start_epoch=last.start_epoch,
                    end_epoch=nxt.end_epoch,
                    start_utc=last.start_utc,
                    end_utc=nxt.end_utc,
                    severity=f"{last.severity}+{nxt.severity}" if nxt.severity != nxt.severity else last.severity,
                )
        else:
            merged.append(nxt)

    total_sec = sum(iv.duration_seconds() for iv in merged)
    return tuple(merged), round(total_sec, 4), tuple(dict.fromkeys(notes))


def compute_thermal_decay(
    launch_epoch: float,
    peak_epoch: float,
    half_life_min: float,
) -> float:
    """Exponential thermal lift decay factor around thermal_peak_utc."""
    if half_life_min <= 0.0:
        return 1.0
    delta_min = abs(launch_epoch - peak_epoch) / 60.0
    factor = 0.5 ** (delta_min / half_life_min)
    return round(max(0.0, min(1.0, factor)), 8)


class ShearWinRerankService:
    """Filters half-open [start, end) shear warnings and reranks by thermal decay."""

    def __init__(
        self,
        config: ShearWinConfig | None = None,
        cache_capacity: int = DEFAULT_CACHE_CAPACITY,
    ) -> None:
        self.config = config or ShearWinConfig()
        self.active_config_hash = "bootstrap"
        self.invalidation_count = 0
        self._cache: BoundedLruCache[str, ShearRerankResult] = BoundedLruCache(cache_capacity)
        # Interval merging is pure over the raw warning payload; memoize it so
        # replayed requests with identical warnings skip re-parsing timestamps.
        self._interval_cache: BoundedLruCache[str, tuple[tuple[UtcHalfOpenInterval, ...], float, tuple[str, ...]]] = (
            BoundedLruCache(cache_capacity)
        )

    @property
    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()

    def _merge_cached(
        self,
        warnings: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    ) -> tuple[tuple[UtcHalfOpenInterval, ...], float, tuple[str, ...]]:
        key = json.dumps(warnings, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        cached = self._interval_cache.get(key)
        if cached is not None:
            return cached
        merged = merge_half_open_intervals(warnings)
        self._interval_cache.set(key, merged)
        return merged

    def update_config(self, config: ShearWinConfig, config_hash: str) -> int:
        self.config = config
        return self.invalidate_cache(config_hash)

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._interval_cache.clear()
        self.active_config_hash = new_config_hash
        self.invalidation_count += 1
        return cleared

    def _cache_key(
        self,
        candidates: Sequence[DiversifiedCandidate],
        launch_utc: str,
        config_hash: str,
    ) -> str:
        payload = {
            "config_hash": config_hash,
            "launch_utc": launch_utc,
            "candidates": [
                {
                    "site_id": c.site_id,
                    "score": c.diversity_adjusted_score,
                    "peak": c.thermal_peak_utc,
                    "warnings": list(c.shear_warnings),
                }
                for c in candidates
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def rerank(
        self,
        candidates: Sequence[DiversifiedCandidate],
        launch_time_utc: str,
        config_hash: str | None = None,
        use_cache: bool = True,
    ) -> ShearRerankResult:
        eff_hash = config_hash or self.active_config_hash
        launch_epoch, canon_launch_utc = parse_utc_epoch(launch_time_utc)
        key = self._cache_key(candidates, canon_launch_utc, eff_hash)
        if use_cache and eff_hash == self.active_config_hash:
            cached = self._cache.get(key)
            if cached is not None:
                return ShearRerankResult(
                    launch_time_utc=cached.launch_time_utc,
                    config_hash=cached.config_hash,
                    final_slots=cached.final_slots,
                    excluded_sites=cached.excluded_sites,
                    cache_hit=True,
                )

        accepted_raw: list[tuple[float, DiversifiedCandidate, float, float, str, tuple[str, ...]]] = []
        excluded: list[ExcludedShearSite] = []

        for cand in candidates:
            merged_ivs, total_shear_sec, interval_notes = self._merge_cached(list(cand.shear_warnings))
            in_shear = any(iv.contains(launch_epoch) for iv in merged_ivs)
            peak_src = cand.thermal_peak_utc or canon_launch_utc
            peak_epoch, canon_peak = parse_utc_epoch(peak_src)
            decay = compute_thermal_decay(launch_epoch, peak_epoch, self.config.thermal_half_life_min)

            reasons: list[str] = list(interval_notes)
            if in_shear:
                reasons.append("SHEAR_WINDOW_EXCLUDED")
            if decay < self.config.min_thermal_decay_factor:
                reasons.append("THERMAL_EXPIRED")

            if in_shear or decay < self.config.min_thermal_decay_factor:
                excluded.append(
                    ExcludedShearSite(
                        site_id=cand.site_id,
                        aspect_bucket=cand.aspect_bucket,
                        terrain_type=cand.terrain_type,
                        merged_shear_seconds=total_shear_sec,
                        reason_codes=tuple(dict.fromkeys(reasons)),
                    )
                )
                continue

            combined = (
                self.config.base_score_weight * cand.diversity_adjusted_score
                + self.config.thermal_score_weight * (cand.thermal_lift_ms * decay)
            )
            slot_reasons = list(cand.reason_codes) + list(interval_notes) + ["SHEAR_CLEAR"]
            accepted_raw.append(
                (round(combined, 8), cand, decay, total_shear_sec, canon_peak, tuple(dict.fromkeys(slot_reasons)))
            )

        accepted_raw.sort(key=lambda row: (-row[0], -row[1].base_score, row[1].site_id))
        final_slots = tuple(
            FinalLaunchSlot(
                site_id=cand.site_id,
                site_name=cand.site_name,
                ridge_zone=cand.ridge_zone,
                terrain_type=cand.terrain_type,
                aspect_bucket=cand.aspect_bucket,
                launch_azimuth_deg=cand.launch_azimuth_deg,
                final_rank=idx,
                base_score=cand.diversity_adjusted_score,
                thermal_decay_factor=decay,
                final_score=score,
                launch_time_utc=canon_launch_utc,
                thermal_peak_utc=canon_peak,
                merged_shear_seconds=total_sec,
                reason_codes=reasons,
            )
            for idx, (score, cand, decay, total_sec, canon_peak, reasons) in enumerate(accepted_raw, 1)
        )

        result = ShearRerankResult(
            launch_time_utc=canon_launch_utc,
            config_hash=eff_hash,
            final_slots=final_slots,
            excluded_sites=tuple(excluded),
            cache_hit=False,
        )
        if use_cache:
            self.active_config_hash = eff_hash
            self._cache.set(key, result)
        return result
