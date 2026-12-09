"""Deterministic replay traffic generator and latency/memory benchmarking.

The workload mirrors peak-time dispatch traffic: many pilots across all four
wing ratings, shuffled candidate batches with padding slots, retried request
ids, and policy rollback races.  Everything is stdlib-only and deterministic
so the same traffic can be replayed byte-for-byte before and after a change.
"""

from __future__ import annotations

import random
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Sequence

from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.ridge_policy_vault import StaleDispatchError

RATINGS = ("EN-A", "EN-B", "EN-C", "EN-D")
ORIENTATIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
TERRAINS = ("ridge_soaring", "thermal_bowl", "coastal_cliff", "alpine_launch")
ASPECTS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def build_sites(count: int = 48, seed: int = 20260615) -> list[dict[str, Any]]:
    """Build a deterministic pool of candidate launch sites."""
    rng = random.Random(seed)
    sites: list[dict[str, Any]] = []
    for i in range(count):
        terrain = TERRAINS[i % len(TERRAINS)]
        aspect = ASPECTS[(i * 3) % len(ASPECTS)]
        azimuth = (i * 37) % 360
        sites.append(
            {
                "site_id": f"SITE-{i:03d}",
                "site_name": f"Replay Ridge {i:03d}",
                "ridge_zone": f"zone-{i % 8}",
                "terrain_type": terrain,
                "aspect_bucket": aspect,
                "launch_azimuth_deg": float(azimuth),
                "min_wing_rating": RATINGS[i % len(RATINGS)],
                "wind_speed_ms": round(rng.uniform(3.5, 11.5), 3),
                "wind_dir_deg": float(azimuth),
                "thermal_lift_ms": round(rng.uniform(0.8, 4.2), 3),
                "lapse_rate_c_km": round(rng.uniform(5.8, 8.4), 3),
                "turbulence_idx": round(rng.uniform(0.12, 0.62), 3),
                "base_pressure_hpa": round(rng.uniform(100200.0, 100600.0), 3),
                "thermal_peak_utc": "2026-06-15T06:15:00Z",
                "shear_warnings": [],
            }
        )
    return sites


def build_pilot_requests(count: int = 64, seed: int = 20260616) -> list[dict[str, Any]]:
    """Deterministic spread of pilots across wing ratings and orientations."""
    rng = random.Random(seed)
    requests: list[dict[str, Any]] = []
    for i in range(count):
        requests.append(
            {
                "request_id": f"REPLAY-{i:04d}",
                "wing_rating": RATINGS[i % len(RATINGS)],
                "orientation": ORIENTATIONS[(i * 5) % len(ORIENTATIONS)],
                "wind_speed": round(rng.uniform(4.5, 9.5), 2),
                "launch_time_utc": "2026-06-15T06:30:00Z",
                "top_k": 5,
            }
        )
    return requests


@dataclass
class BenchmarkReport:
    total_dispatches: int
    cache_hits: int
    dedup_hits: int
    stale_rejected: int
    latencies_ms: list[float] = field(repr=False, default_factory=list)
    peak_memory_kb: float = 0.0
    elapsed_ms: float = 0.0
    cache_stats: dict[str, Any] = field(default_factory=dict)

    def _percentile(self, pct: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
        return ordered[idx]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_dispatches": self.total_dispatches,
            "cache_hits": self.cache_hits,
            "dedup_hits": self.dedup_hits,
            "stale_rejected": self.stale_rejected,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "latency_ms": {
                "mean": round(sum(self.latencies_ms) / len(self.latencies_ms), 4)
                if self.latencies_ms
                else 0.0,
                "p50": round(self._percentile(50), 4),
                "p95": round(self._percentile(95), 4),
                "p99": round(self._percentile(99), 4),
                "max": round(max(self.latencies_ms), 4) if self.latencies_ms else 0.0,
            },
            "peak_memory_kb": round(self.peak_memory_kb, 3),
            "caches": self.cache_stats,
        }


def _snapshot_cache_stats(pipeline: RidgeDispatchPipeline) -> dict[str, Any]:
    return {
        "pipeline_stage": pipeline.stage_cache_stats,
        "pilot_prep": pipeline.pilot_cache_stats,
        "pilot_ctx_prep": pipeline.pilot_service.cache_stats,
        "thermal_welford_norm": pipeline.welford_service.cache_stats,
        "launch_safety_ranker": pipeline.ranker_service.cache_stats,
        "shear_win_rerank": pipeline.shear_reranker.cache_stats,
        "glider_rank_journal": pipeline.journal_service.cache_stats,
    }


def replay_traffic(
    pipeline: RidgeDispatchPipeline,
    requests: Sequence[dict[str, Any]],
    sites: Sequence[dict[str, Any]],
    *,
    repeat: int = 2,
    shuffled: bool = True,
    seed: int = 20260617,
) -> BenchmarkReport:
    """Replay peak traffic, including retries and shuffled ordering.

    ``repeat`` replays the whole request set; the second and later passes are
    the "retry" traffic that must hit caches and the journal idempotency guard
    instead of recomputing or appending duplicate audit rows.
    """

    report = BenchmarkReport(total_dispatches=0, cache_hits=0, dedup_hits=0, stale_rejected=0)
    rng = random.Random(seed)
    ordered = list(requests)

    # Precompute each request's (shuffled) candidate slice once, so retry
    # passes replay byte-identical inputs and genuinely exercise the hot
    # result caches instead of generating fresh cache keys every pass.
    frozen_slices: list[tuple[dict[str, Any], ...]] = []
    for req in ordered:
        slice_size = min(len(sites), 12 + (int(req["request_id"][-4:]) % 8))
        site_slice = list(sites[:slice_size])
        if shuffled:
            rng.shuffle(site_slice)
        frozen_slices.append(tuple(site_slice))

    tracemalloc.start()
    start = time.perf_counter()
    try:
        order = list(range(len(ordered)))
        for pass_idx in range(max(1, repeat)):
            if shuffled:
                pass_order = list(order)
                rng.shuffle(pass_order)
            else:
                pass_order = order
            for req_idx in pass_order:
                req = ordered[req_idx]
                site_slice = list(frozen_slices[req_idx])

                t0 = time.perf_counter()
                out = pipeline.run_rerank(req, sites=site_slice)
                report.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                report.total_dispatches += 1

                entry = out.get("journal_entry")
                if entry and entry.get("deduplicated"):
                    report.dedup_hits += 1
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    report.elapsed_ms = (time.perf_counter() - start) * 1000.0
    report.peak_memory_kb = peak / 1024.0
    report.cache_stats = _snapshot_cache_stats(pipeline)
    # Whole-pipeline stage memoization is the top-level reuse signal; lower
    # layer caches are only reached on a stage miss.
    report.cache_hits = int(report.cache_stats["pipeline_stage"]["hits"])
    return report


def replay_fault_race(
    pipeline: RidgeDispatchPipeline,
    requests: Sequence[dict[str, Any]],
    sites: Sequence[dict[str, Any]],
) -> BenchmarkReport:
    """Replay a shear-policy rollback racing concurrent dispatches.

    Dispatches computed against the pre-rollback config must be rejected as
    stale (never journaled); dispatches recomputed under the active revision
    must still go out on time with a journal entry whose config_hash matches
    the active policy exactly.
    """

    report = BenchmarkReport(total_dispatches=0, cache_hits=0, dedup_hits=0, stale_rejected=0)
    active_before = pipeline.policy_vault.get_active()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        published = pipeline.publish_policy(
            expected_version=active_before.version,
            updates={"thermal_half_life_min": 120.0, "min_thermal_decay_factor": 0.25},
            actor="fault-replay",
            note="shear strategy change",
        )
        rollback_receipt = pipeline.rollback_policy(
            expected_version=published["revision"]["version"],
            target_version=active_before.version,
            actor="fault-replay",
            note="rollback shear strategy",
        )
        active_after = pipeline.policy_vault.get_active()
        assert active_after.config_hash == active_before.config_hash

        for req in requests:
            t0 = time.perf_counter()
            try:
                # Simulate a stale in-flight dispatch built on the transient
                # revision's config hash.
                pipeline.policy_vault.assert_dispatch_current(
                    published["revision"]["config_hash"]
                )
                stale_allowed = True
            except StaleDispatchError:
                stale_allowed = False
            if not stale_allowed:
                report.stale_rejected += 1

            out = pipeline.run_rerank(req, sites=list(sites[:14]))
            report.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            report.total_dispatches += 1
            entry = out.get("journal_entry")
            assert entry is not None
            # Journal evidence must match the dispatch basis (active revision).
            assert entry["config_hash"] == active_after.config_hash
            if entry.get("deduplicated"):
                report.dedup_hits += 1
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    report.elapsed_ms = (time.perf_counter() - start) * 1000.0
    report.peak_memory_kb = peak / 1024.0
    report.cache_stats = _snapshot_cache_stats(pipeline)
    return report


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Quantify p99 tail latency and peak memory deltas between two runs."""
    base_p99 = float(baseline["latency_ms"]["p99"])
    cand_p99 = float(candidate["latency_ms"]["p99"])
    base_mem = float(baseline["peak_memory_kb"])
    cand_mem = float(candidate["peak_memory_kb"])

    def _delta(base: float, cand: float) -> float:
        if base <= 0.0:
            return 0.0
        return round((cand - base) / base * 100.0, 3)

    return {
        "tail_p99_latency_delta_pct": _delta(base_p99, cand_p99),
        "peak_memory_delta_pct": _delta(base_mem, cand_mem),
        "baseline_p99_ms": base_p99,
        "candidate_p99_ms": cand_p99,
        "baseline_peak_memory_kb": base_mem,
        "candidate_peak_memory_kb": cand_mem,
        "meets_tail_target": _delta(base_p99, cand_p99) <= -20.0,
        "meets_memory_target": _delta(base_mem, cand_mem) <= -20.0,
    }
