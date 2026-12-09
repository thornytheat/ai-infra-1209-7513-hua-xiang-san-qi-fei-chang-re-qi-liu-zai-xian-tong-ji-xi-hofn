from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Any, Sequence

from paraglider_ridge_rank.common_caches import BoundedLruCache, DEFAULT_CACHE_CAPACITY
from paraglider_ridge_rank.pilot_ctx_prep.contracts import PilotContext, SiteSuitabilityResult
from paraglider_ridge_rank.thermal_welford_norm.contracts import NormalizedSiteFeatures

from .contracts import RankedSiteCandidate, SafetyRankBatchResult, SafetyRankerConfig


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Numerically stable logsumexp(logits / temperature) with max-shift."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")
    if not logits:
        return float("-inf")
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    if not math.isfinite(m):
        return m
    acc = math.fsum(math.exp(v - m) for v in scaled)
    return m + math.log(acc)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Numerically stable softmax(logits / temperature) invariant to ±500 shifts."""
    if not logits:
        return ()
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / denom for val in exps)


def decimal_reference_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """50-digit Decimal oracle for LogSumExp verification."""
    if not logits:
        return float("-inf")
    with localcontext() as ctx:
        ctx.prec = 50
        temp_d = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / temp_d for x in logits]
        m = max(scaled)
        total = sum((v - m).exp() for v in scaled)
        return float(m + total.ln())


def decimal_reference_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """50-digit Decimal oracle for Softmax verification."""
    if not logits:
        return ()
    with localcontext() as ctx:
        ctx.prec = 50
        temp_d = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / temp_d for x in logits]
        m = max(scaled)
        exps = [(v - m).exp() for v in scaled]
        denom = sum(exps)
        return tuple(float(v / denom) for v in exps)


def helmholtz_free_energy(head_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(z / T)."""
    if not head_logits:
        return float("inf")
    return -temperature * shifted_logsumexp(head_logits, temperature=temperature)


def expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[int],
    num_bins: int = 5,
) -> float:
    """Compute discrete Expected Calibration Error (ECE) over probability bins."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    n = len(confidences)
    if n == 0 or num_bins <= 0:
        return 0.0
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        indices = [
            i for i, p in enumerate(confidences)
            if (lo <= p <= hi if b == num_bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(outcomes[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_conf - avg_acc)
    return round(ece, 8)


def _clamp_logit(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _angular_diff(a_deg: float, b_deg: float) -> float:
    diff = abs((a_deg - b_deg) % 360.0)
    return diff if diff <= 180.0 else 360.0 - diff


class LaunchSafetyRankerService:
    """Batch-invariant safety ranker with Helmholtz OOD gating and bounded LRU cache."""

    def __init__(
        self,
        config: SafetyRankerConfig | None = None,
        cache_capacity: int = DEFAULT_CACHE_CAPACITY,
    ) -> None:
        self.config = config or SafetyRankerConfig()
        self.active_config_hash = "bootstrap"
        self.invalidation_count = 0
        self._cache: BoundedLruCache[str, SafetyRankBatchResult] = BoundedLruCache(cache_capacity)

    @property
    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()

    def update_config(self, config: SafetyRankerConfig, config_hash: str) -> int:
        self.config = config
        return self.invalidate_cache(config_hash)

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = self._cache.clear()
        self.active_config_hash = new_config_hash
        self.invalidation_count += 1
        return cleared

    def _request_cache_key(
        self,
        pilot: PilotContext,
        sites: Sequence[dict[str, Any]],
        valid_mask: Sequence[int] | None,
        config_hash: str,
    ) -> str:
        fingerprint_obj = {
            "config_hash": config_hash,
            "pilot": pilot.to_dict(),
            "mask": list(valid_mask) if valid_mask is not None else [1] * len(sites),
            "sites": [
                {
                    "site_id": s.get("site_id"),
                    "wind_speed_ms": s.get("wind_speed_ms"),
                    "thermal_lift_ms": s.get("thermal_lift_ms"),
                    "turbulence_idx": s.get("turbulence_idx"),
                    "launch_azimuth_deg": s.get("launch_azimuth_deg"),
                }
                for s in sites
            ],
        }
        raw = json.dumps(fingerprint_obj, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _compute_site_heads(
        self,
        pilot: PilotContext,
        site: dict[str, Any],
        norm_feat: NormalizedSiteFeatures | None,
        suitability: SiteSuitabilityResult | None,
    ) -> tuple[tuple[float, ...], float, bool, tuple[str, ...]]:
        lift = float(site.get("thermal_lift_ms", 0.0))
        lapse = float(site.get("lapse_rate_c_km", 6.5))
        turb = float(site.get("turbulence_idx", 0.25))
        wind_ms = float(site.get("wind_speed_ms", 0.0))
        launch_az = float(site.get("launch_azimuth_deg", 0.0)) % 360.0

        az_delta = suitability.azimuth_delta_deg if suitability else _angular_diff(pilot.target_azimuth_deg, launch_az)
        wind_margin = max(-8.0, pilot.max_wind_ms - wind_ms)
        turb_margin = max(-4.0, pilot.max_turbulence - turb)
        z_bonus = 0.0
        max_abs_z = 0.0
        if norm_feat is not None and norm_feat.valid:
            max_abs_z = norm_feat.max_abs_z
            z_lift = norm_feat.z_scores[1] if len(norm_feat.z_scores) > 1 else 0.0
            z_turb = norm_feat.z_scores[3] if len(norm_feat.z_scores) > 3 else 0.0
            z_bonus = 0.35 * z_lift - 0.30 * z_turb

        lift_head = 0.95 * lift + 0.25 * (lapse - 5.5) + z_bonus
        wind_head = 0.65 * wind_margin + 0.90 * turb_margin
        align_head = 2.4 * math.cos(math.radians(az_delta))
        stability_head = 1.6 - 2.2 * max(0.0, turb - 0.15)

        if turb > self.config.ood_zscore_cap * 0.45 or lift < -2.0:
            lift_head -= 6.5
            wind_head -= 6.5
            align_head -= 5.0
            stability_head -= 6.5

        heads = tuple(
            round(_clamp_logit(v, self.config.min_raw_logit, self.config.max_raw_logit), 8)
            for v in (lift_head, wind_head, align_head, stability_head)
        )
        raw_scalar = round(
            0.35 * heads[0] + 0.28 * heads[1] + 0.22 * heads[2] + 0.15 * heads[3],
            8,
        )

        energy = helmholtz_free_energy(heads, temperature=self.config.temperature)
        reasons: list[str] = []
        ood_rejected = False
        if energy > self.config.ood_energy_threshold or max_abs_z > self.config.ood_zscore_cap:
            ood_rejected = True
            reasons.append("OOD_ENERGY_REJECTED")
        if suitability is not None and not suitability.eligible:
            reasons.extend(suitability.reason_codes)

        return heads, raw_scalar, ood_rejected, tuple(reasons)

    def score_batch(
        self,
        pilot: PilotContext,
        sites: Sequence[dict[str, Any]],
        norm_features: Sequence[NormalizedSiteFeatures] | None = None,
        suitability_map: dict[str, SiteSuitabilityResult] | None = None,
        valid_mask: Sequence[int] | None = None,
        config_hash: str | None = None,
        use_cache: bool = True,
    ) -> SafetyRankBatchResult:
        """Score one pilot's candidate batch.

        Softmax / LogSumExp reductions stay scoped to this single pilot's
        valid sites, so padding slots and other pilots' sites can never
        pollute the calibrated probabilities (batch invariance).
        """

        eff_hash = config_hash or self.active_config_hash
        if valid_mask is not None and len(valid_mask) != len(sites):
            raise ValueError("valid_mask length must match sites length")
        if norm_features is not None and len(norm_features) != len(sites):
            raise ValueError("norm_features length must match sites length")

        cache_key = self._request_cache_key(pilot, sites, valid_mask, eff_hash)
        if use_cache and eff_hash == self.active_config_hash:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return SafetyRankBatchResult(
                    request_id=cached.request_id,
                    config_hash=cached.config_hash,
                    candidates=cached.candidates,
                    batch_logsumexp=cached.batch_logsumexp,
                    ood_rejected_ids=cached.ood_rejected_ids,
                    cache_hit=True,
                    valid_count=cached.valid_count,
                )

        mask = [1 if valid_mask is None else (1 if valid_mask[i] else 0) for i in range(len(sites))]
        valid_indices = [i for i, m in enumerate(mask) if m == 1]

        per_site_meta: list[tuple[tuple[float, ...], float, bool, tuple[str, ...]]] = []
        valid_raw_logits: list[float] = []
        for i, site in enumerate(sites):
            if mask[i] == 0:
                per_site_meta.append(((0.0, 0.0, 0.0, 0.0), 0.0, False, ("MASKED_PADDING",)))
                continue
            sid = str(site.get("site_id", f"SITE-{i}"))
            nf = norm_features[i] if norm_features is not None else None
            suit = suitability_map.get(sid) if suitability_map is not None else None
            heads, raw_logit, ood_rej, reasons = self._compute_site_heads(pilot, site, nf, suit)
            per_site_meta.append((heads, raw_logit, ood_rej, reasons))
            valid_raw_logits.append(raw_logit)

        # The reduction pool contains only this pilot's valid logits; padded
        # slots never enter the denominator regardless of batch shape.
        valid_probs = shifted_softmax(valid_raw_logits, temperature=self.config.temperature)
        batch_lse = shifted_logsumexp(valid_raw_logits, temperature=self.config.temperature)
        prob_by_idx = {idx: prob for idx, prob in zip(valid_indices, valid_probs)}

        ranked: list[RankedSiteCandidate] = []
        ood_ids: list[str] = []
        for i, site in enumerate(sites):
            heads, raw_logit, ood_rej, reasons = per_site_meta[i]
            sid = str(site.get("site_id", f"PAD-{i}"))
            if mask[i] == 0:
                ranked.append(
                    RankedSiteCandidate(
                        site_id=sid,
                        site_name=str(site.get("site_name", "PAD")),
                        ridge_zone="pad",
                        terrain_type="pad",
                        aspect_bucket="PAD",
                        launch_azimuth_deg=0.0,
                        raw_logit=0.0,
                        head_logits=heads,
                        calibrated_prob=0.0,
                        helmholtz_energy=0.0,
                        ood_rejected=False,
                        eligible=False,
                        valid=False,
                        thermal_lift_ms=0.0,
                        thermal_peak_utc="",
                        shear_warnings=(),
                        reason_codes=("MASKED_PADDING",),
                    )
                )
                continue

            energy = helmholtz_free_energy(heads, temperature=self.config.temperature)
            suit = suitability_map.get(sid) if suitability_map is not None else None
            base_eligible = suit.eligible if suit is not None else True
            eligible = base_eligible and (not ood_rej)
            if ood_rej:
                ood_ids.append(sid)
            final_reasons = reasons if reasons else ("OK",)
            ranked.append(
                RankedSiteCandidate(
                    site_id=sid,
                    site_name=str(site.get("site_name", sid)),
                    ridge_zone=str(site.get("ridge_zone", "unknown")),
                    terrain_type=str(site.get("terrain_type", "ridge_soaring")),
                    aspect_bucket=str(site.get("aspect_bucket", "N")),
                    launch_azimuth_deg=float(site.get("launch_azimuth_deg", 0.0)),
                    raw_logit=raw_logit,
                    head_logits=heads,
                    calibrated_prob=round(prob_by_idx[i], 10),
                    helmholtz_energy=round(energy, 8),
                    ood_rejected=ood_rej,
                    eligible=eligible,
                    valid=True,
                    thermal_lift_ms=float(site.get("thermal_lift_ms", 0.0)),
                    thermal_peak_utc=str(site.get("thermal_peak_utc", pilot.launch_time_utc)),
                    shear_warnings=tuple(site.get("shear_warnings", ())),
                    reason_codes=tuple(dict.fromkeys(final_reasons)),
                )
            )

        valid_ranked = [c for c in ranked if c.valid]
        invalid_ranked = [c for c in ranked if not c.valid]
        valid_ranked.sort(key=lambda c: (-int(c.eligible), -c.raw_logit, c.site_id))

        result = SafetyRankBatchResult(
            request_id=pilot.request_id,
            config_hash=eff_hash,
            candidates=tuple(valid_ranked + invalid_ranked),
            batch_logsumexp=round(batch_lse, 8) if math.isfinite(batch_lse) else batch_lse,
            ood_rejected_ids=tuple(ood_ids),
            cache_hit=False,
            valid_count=len(valid_indices),
        )
        if use_cache:
            self.active_config_hash = eff_hash
            self._cache.set(cache_key, result)
        return result

    def score_mixed_batch(
        self,
        pilots: Sequence[PilotContext],
        sites: Sequence[dict[str, Any]],
        pilot_assignments: Sequence[int],
        valid_mask: Sequence[int] | None = None,
        norm_features_by_pilot: dict[str, Sequence[NormalizedSiteFeatures]] | None = None,
        suitability_maps: dict[str, dict[str, SiteSuitabilityResult]] | None = None,
        config_hash: str | None = None,
    ) -> dict[str, SafetyRankBatchResult]:
        """Score a shuffled mixed batch carrying several pilots' candidates.

        ``pilot_assignments[i]`` indexes into ``pilots`` and says which pilot
        owns row ``i`` (padding rows use ``-1``).  Every pilot's Welford
        normalization and softmax/LSE reduction run over *that pilot's own
        valid sites only*, so the scores and final ranking are identical to
        computing each pilot standalone ("整算"), regardless of row order,
        batch size or padding slots.
        """

        if len(pilot_assignments) != len(sites):
            raise ValueError("pilot_assignments length must match sites length")
        if valid_mask is not None and len(valid_mask) != len(sites):
            raise ValueError("valid_mask length must match sites length")
        if not pilots:
            return {}

        grouped: dict[int, list[int]] = {}
        for row_idx, owner in enumerate(pilot_assignments):
            if owner is None or owner < 0:
                continue
            if valid_mask is not None and valid_mask[row_idx] == 0:
                continue
            if owner < 0 or owner >= len(pilots):
                raise ValueError(f"pilot assignment index {owner} out of range for {len(pilots)} pilots")
            grouped.setdefault(owner, []).append(row_idx)

        results: dict[str, SafetyRankBatchResult] = {}
        for owner, row_indices in grouped.items():
            pilot = pilots[owner]
            group_sites = [sites[i] for i in row_indices]
            group_mask = [1] * len(row_indices)
            if norm_features_by_pilot is not None:
                group_norm = norm_features_by_pilot.get(pilot.request_id)
            else:
                group_norm = None
            group_suit = (suitability_maps or {}).get(pilot.request_id)
            group_result = self.score_batch(
                pilot=pilot,
                sites=group_sites,
                norm_features=group_norm,
                suitability_map=group_suit,
                valid_mask=group_mask,
                config_hash=config_hash,
            )
            results[pilot.request_id] = group_result
        return results
