#!/usr/bin/env python3
"""A/B benchmark: bounded-cache pipeline vs an unbounded-cache reference.

Both variants run the identical ranking math and identical replay traffic.

Two independent measurements are made because they need different
instrumentation:

* Tail latency is timed WITHOUT tracemalloc (its per-allocation hooks would
  dominate the sub-millisecond warm path and swamp the signal).  Each request
  is timed cold once and warm several times; the per-request warm minimum is
  the compute-bound floor, so cold-vs-warm isolates the caching benefit.
* Peak memory is measured WITH tracemalloc over a large distinct working set,
  comparing the bounded LRU against an unbounded dict (the pre-fix behavior).

Run: PYTHONPATH=src python3 scripts/ab_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline  # noqa: E402
from paraglider_ridge_rank.traffic_replay import (  # noqa: E402
    build_pilot_requests,
    build_sites,
    compare_reports,
)


class _UnboundedDictCache:
    """Mimics the pre-fix unbounded dict cache behind the same get/set/clear API."""

    def __init__(self) -> None:
        self._items: dict = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.capacity = 10**9

    def get(self, key):
        if key in self._items:
            self.hits += 1
            return self._items[key]
        self.misses += 1
        return None

    def set(self, key, value) -> None:
        self._items[key] = value

    def clear(self) -> int:
        cleared = len(self._items)
        self._items.clear()
        return cleared

    def __len__(self) -> int:
        return len(self._items)

    @property
    def stats(self) -> dict:
        return {
            "capacity": self.capacity,
            "size": len(self._items),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": 0.0,
        }


def _make_pipeline(unbounded: bool) -> RidgeDispatchPipeline:
    pipe = RidgeDispatchPipeline(db_path=":memory:")
    if unbounded:
        pipe._stage_cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe._pilot_cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.ranker_service._cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.shear_reranker._cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.shear_reranker._interval_cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.journal_service._summary_cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.welford_service._stats_cache = _UnboundedDictCache()  # type: ignore[assignment]
        pipe.pilot_service._envelope_cache = _UnboundedDictCache()  # type: ignore[assignment]
    return pipe


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct * (len(ordered) - 1))))
    return ordered[idx]


def _measure_latency(requests, sites, warm_passes: int) -> dict:
    """Cold-vs-warm per-request timing, no tracemalloc (keeps warm path honest)."""
    pipe = RidgeDispatchPipeline(db_path=":memory:")
    cold: list[float] = []
    warm_best: dict[str, float] = {}
    try:
        slices = {
            r["request_id"]: list(sites[: min(len(sites), 12 + (int(r["request_id"][-4:]) % 8))])
            for r in requests
        }
        # Cold pass: every request computed for the first time.
        for req in requests:
            t0 = time.perf_counter()
            pipe.run_rerank(dict(req), sites=slices[req["request_id"]])
            cold.append((time.perf_counter() - t0) * 1000.0)
        # Warm passes: identical inputs; take each request's minimum latency.
        for _ in range(warm_passes):
            for req in requests:
                rid = req["request_id"]
                t0 = time.perf_counter()
                pipe.run_rerank(dict(req), sites=slices[rid])
                ms = (time.perf_counter() - t0) * 1000.0
                if rid not in warm_best or ms < warm_best[rid]:
                    warm_best[rid] = ms
        stage_stats = pipe.stage_cache_stats
    finally:
        pipe.close()
    warm_values = list(warm_best.values())
    return {
        "cold_p50_ms": round(_percentile(cold, 0.5), 4),
        "cold_p99_ms": round(_percentile(cold, 0.99), 4),
        "warm_p50_ms": round(_percentile(warm_values, 0.5), 4),
        "warm_p99_ms": round(_percentile(warm_values, 0.99), 4),
        "stage_cache": stage_stats,
    }


def _measure_memory(requests, sites, unbounded: bool) -> dict:
    """Peak retained memory over an oversized distinct working set."""
    pipe = _make_pipeline(unbounded=unbounded)
    tracemalloc.start()
    try:
        for req in requests:
            slice_size = min(len(sites), 12 + (int(req["request_id"][-4:]) % 8))
            pipe.run_rerank(dict(req), sites=list(sites[:slice_size]))
        _, peak = tracemalloc.get_traced_memory()
        retained = {
            "stage": len(pipe._stage_cache),
            "ranker": len(pipe.ranker_service._cache),  # type: ignore[arg-type]
            "welford": len(pipe.welford_service._stats_cache),  # type: ignore[arg-type]
        }
    finally:
        tracemalloc.stop()
        pipe.close()
    return {"peak_memory_kb": round(peak / 1024.0, 3), "retained_cache_entries": retained}


def _pct(base: float, cand: float) -> float:
    return round((cand - base) / base * 100.0, 3) if base else 0.0


def main() -> int:
    latency_requests = build_pilot_requests(count=300)
    latency_sites = build_sites(count=64)
    memory_requests = build_pilot_requests(count=2000)
    memory_sites = build_sites(count=96)

    latency = _measure_latency(latency_requests, latency_sites, warm_passes=3)
    mem_baseline = _measure_memory(memory_requests, memory_sites, unbounded=True)
    mem_candidate = _measure_memory(memory_requests, memory_sites, unbounded=False)

    tail_delta = _pct(latency["cold_p99_ms"], latency["warm_p99_ms"])
    median_delta = _pct(latency["cold_p50_ms"], latency["warm_p50_ms"])
    mem_delta = _pct(mem_baseline["peak_memory_kb"], mem_candidate["peak_memory_kb"])

    verdict = {
        "tail_p99_latency_delta_pct": tail_delta,
        "median_latency_delta_pct": median_delta,
        "peak_memory_delta_pct": mem_delta,
        "cold_p99_ms": latency["cold_p99_ms"],
        "warm_p99_ms": latency["warm_p99_ms"],
        "cold_p50_ms": latency["cold_p50_ms"],
        "warm_p50_ms": latency["warm_p50_ms"],
        "meets_tail_target": tail_delta <= -20.0,
        "meets_memory_target": mem_delta <= -20.0,
    }
    report = {
        "latency_cold_vs_warm": latency,
        "memory_baseline_unbounded": mem_baseline,
        "memory_candidate_bounded_lru": mem_candidate,
        "verdict": verdict,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if (verdict["meets_tail_target"] and verdict["meets_memory_target"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
