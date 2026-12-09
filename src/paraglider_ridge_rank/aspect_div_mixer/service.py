from __future__ import annotations

from collections import Counter
from decimal import Decimal, ROUND_DOWN
from typing import Sequence

from paraglider_ridge_rank.launch_safety_ranker.contracts import RankedSiteCandidate

from .contracts import AspectMixConfig, AspectMixResult, DiversifiedCandidate


def allocate_hamilton_quotas(
    total_slots: int,
    category_weights: dict[str, float],
    available_counts: dict[str, int],
    min_quotas: dict[str, int] | None = None,
) -> dict[str, int]:
    """Allocate integer category quotas via Decimal Hamilton largest-remainder method."""
    if total_slots <= 0:
        return {cat: 0 for cat in available_counts}
    total_available = sum(max(0, c) for c in available_counts.values())
    target = min(total_slots, total_available)
    if target == 0:
        return {cat: 0 for cat in available_counts}

    active_cats = [cat for cat, avail in sorted(available_counts.items()) if avail > 0]
    allocated: dict[str, int] = {cat: 0 for cat in available_counts}
    min_map = min_quotas or {}

    raw_weights: dict[str, Decimal] = {}
    for cat in active_cats:
        w = float(category_weights.get(cat, 0.0))
        raw_weights[cat] = Decimal(str(max(w, 0.01)))
    weight_sum = sum(raw_weights.values())

    exact_shares: dict[str, Decimal] = {}
    remainders: dict[str, Decimal] = {}
    for cat in active_cats:
        exact = (Decimal(target) * raw_weights[cat]) / weight_sum
        exact_shares[cat] = exact
        floor_val = int(exact.to_integral_value(rounding=ROUND_DOWN))
        min_req = min(max(0, int(min_map.get(cat, 0))), available_counts[cat])
        base = max(floor_val, min_req)
        allocated[cat] = min(base, available_counts[cat])
        remainders[cat] = exact - Decimal(allocated[cat])

    current_sum = sum(allocated.values())
    if current_sum > target:
        excess = current_sum - target
        trim_order = sorted(
            active_cats,
            key=lambda c: (allocated[c] - int(exact_shares[c]), c),
            reverse=True,
        )
        while excess > 0:
            changed = False
            for cat in trim_order:
                if allocated[cat] > 0 and excess > 0:
                    allocated[cat] -= 1
                    excess -= 1
                    changed = True
            if not changed:
                break

    remaining = target - sum(allocated.values())
    while remaining > 0:
        candidates = [c for c in active_cats if allocated[c] < available_counts[c]]
        if not candidates:
            break
        candidates.sort(key=lambda c: (-remainders[c], -raw_weights[c], c))
        chosen = candidates[0]
        allocated[chosen] += 1
        remainders[chosen] -= Decimal(1)
        remaining -= 1

    return allocated


def compute_max_consecutive_run(labels: Sequence[str]) -> int:
    """Measure the longest consecutive identical label run."""
    if not labels:
        return 0
    best = 1
    current = 1
    for prev, nxt in zip(labels, labels[1:]):
        if nxt == prev:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


class AspectDivMixerService:
    """Scatters launch sites across ridge wind aspects and terrain quotas."""

    def __init__(self, config: AspectMixConfig | None = None) -> None:
        self.config = config or AspectMixConfig()

    def update_config(self, config: AspectMixConfig) -> None:
        self.config = config

    def mix(
        self,
        candidates: Sequence[RankedSiteCandidate],
        top_k: int,
    ) -> AspectMixResult:
        eligible_pool = [c for c in candidates if c.valid and c.eligible]
        ineligible_ids = [c.site_id for c in candidates if c.valid and not c.eligible]
        if top_k <= 0 or not eligible_pool:
            return AspectMixResult(
                requested_slots=max(0, top_k),
                allocated_slots=0,
                terrain_quotas={},
                aspect_distribution={},
                max_consecutive_aspect_run=0,
                selected=(),
                dropped_ids=tuple(ineligible_ids + [c.site_id for c in eligible_pool]),
            )

        avail_by_terrain = Counter(c.terrain_type for c in eligible_pool)
        quotas = allocate_hamilton_quotas(
            total_slots=top_k,
            category_weights=self.config.category_weights,
            available_counts=dict(avail_by_terrain),
            min_quotas=self.config.category_min_quotas,
        )

        remaining_quota = dict(quotas)
        pool = sorted(eligible_pool, key=lambda c: (-c.raw_logit, c.site_id))
        chosen: list[DiversifiedCandidate] = []
        used_ids: set[str] = set()
        target_total = sum(quotas.values())

        for rank_idx in range(1, target_total + 1):
            available_with_quota = [
                c for c in pool if c.site_id not in used_ids and remaining_quota.get(c.terrain_type, 0) > 0
            ]
            if not available_with_quota:
                break

            recent_aspects = [item.aspect_bucket for item in chosen[-self.config.sliding_window_size :]]
            tail_aspect = chosen[-1].aspect_bucket if chosen else None
            tail_run = 0
            for item in reversed(chosen):
                if item.aspect_bucket == tail_aspect:
                    tail_run += 1
                else:
                    break

            non_repeating = [
                c
                for c in available_with_quota
                if not (tail_aspect is not None and c.aspect_bucket == tail_aspect and tail_run >= self.config.max_consecutive_aspect)
            ]
            active_candidates = non_repeating if non_repeating else available_with_quota

            scored_choices: list[tuple[float, RankedSiteCandidate, tuple[str, ...]]] = []
            for cand in active_candidates:
                aspect_hits = sum(1 for a in recent_aspects if a == cand.aspect_bucket)
                terrain_hits = sum(
                    1
                    for item in chosen[-self.config.sliding_window_size :]
                    if item.terrain_type == cand.terrain_type
                )
                penalty = self.config.diversity_penalty * (aspect_hits + 0.5 * terrain_hits)
                adjusted = round(cand.raw_logit - penalty, 8)
                notes: list[str] = ["QUOTA_CONSERVED"]
                if aspect_hits == 0:
                    notes.append("ASPECT_SCATTERED")
                elif not non_repeating:
                    notes.append("ASPECT_FALLBACK_ONLY_SAME")
                else:
                    notes.append("SLIDING_WINDOW_PENALIZED")
                scored_choices.append((adjusted, cand, tuple(notes)))

            scored_choices.sort(key=lambda pair: (-pair[0], -pair[1].raw_logit, pair[1].site_id))
            best_adj, best_cand, best_notes = scored_choices[0]
            used_ids.add(best_cand.site_id)
            remaining_quota[best_cand.terrain_type] -= 1
            chosen.append(
                DiversifiedCandidate(
                    site_id=best_cand.site_id,
                    site_name=best_cand.site_name,
                    ridge_zone=best_cand.ridge_zone,
                    terrain_type=best_cand.terrain_type,
                    aspect_bucket=best_cand.aspect_bucket,
                    launch_azimuth_deg=best_cand.launch_azimuth_deg,
                    base_score=best_cand.raw_logit,
                    diversity_adjusted_score=best_adj,
                    thermal_lift_ms=best_cand.thermal_lift_ms,
                    thermal_peak_utc=best_cand.thermal_peak_utc,
                    shear_warnings=best_cand.shear_warnings,
                    mix_rank=rank_idx,
                    reason_codes=best_notes,
                )
            )

        aspect_dist = dict(sorted(Counter(item.aspect_bucket for item in chosen).items()))
        max_run = compute_max_consecutive_run([item.aspect_bucket for item in chosen])
        dropped = [c.site_id for c in eligible_pool if c.site_id not in used_ids] + ineligible_ids

        return AspectMixResult(
            requested_slots=top_k,
            allocated_slots=len(chosen),
            terrain_quotas=quotas,
            aspect_distribution=aspect_dist,
            max_consecutive_aspect_run=max_run,
            selected=tuple(chosen),
            dropped_ids=tuple(dropped),
        )
