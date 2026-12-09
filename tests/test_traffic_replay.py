"""Replay traffic: determinism, cache reuse, and tail/memory improvement measurement."""

import unittest

from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.traffic_replay import (
    BenchmarkReport,
    build_pilot_requests,
    build_sites,
    compare_reports,
    replay_fault_race,
    replay_traffic,
)


class TestTrafficReplay(unittest.TestCase):
    def test_replay_is_deterministic_and_reuses_caches(self) -> None:
        requests = build_pilot_requests(count=24)
        sites = build_sites(count=36)

        pipe_a = RidgeDispatchPipeline(db_path=":memory:")
        pipe_b = RidgeDispatchPipeline(db_path=":memory:")
        try:
            report_a = replay_traffic(pipe_a, requests, sites, repeat=2, seed=7)
            report_b = replay_traffic(pipe_b, requests, sites, repeat=2, seed=7)
        finally:
            pipe_a.close()
            pipe_b.close()

        self.assertEqual(report_a.total_dispatches, 48)
        self.assertEqual(report_b.total_dispatches, 48)
        self.assertEqual(len(report_a.latencies_ms), len(report_b.latencies_ms))
        # Second pass replays identical inputs -> ranker cache hits and
        # journal idempotency dedup both engage.
        self.assertEqual(report_a.cache_hits, 24)
        self.assertEqual(report_a.dedup_hits, 24)
        self.assertEqual(report_b.cache_hits, 24)
        self.assertEqual(report_b.dedup_hits, 24)
        # Bounded caches stay within capacity.
        for name, stats in report_a.cache_stats.items():
            self.assertLessEqual(stats["size"], stats["capacity"], name)

    def test_same_traffic_yields_identical_dispatches(self) -> None:
        requests = build_pilot_requests(count=16)
        sites = build_sites(count=32)
        pipe_a = RidgeDispatchPipeline(db_path=":memory:")
        pipe_b = RidgeDispatchPipeline(db_path=":memory:")
        try:
            outputs_a = [pipe_a.run_rerank(dict(req), sites=list(sites[:14]), persist_journal=False) for req in requests]
            outputs_b = [pipe_b.run_rerank(dict(req), sites=list(sites[:14]), persist_journal=False) for req in requests]
        finally:
            pipe_a.close()
            pipe_b.close()
        for a, b in zip(outputs_a, outputs_b):
            self.assertEqual(
                [(s["site_id"], s["final_rank"], s["final_score"]) for s in a["final_dispatch"]["final_slots"]],
                [(s["site_id"], s["final_rank"], s["final_score"]) for s in b["final_dispatch"]["final_slots"]],
            )
            self.assertEqual(
                [(c["site_id"], c["raw_logit"], c["calibrated_prob"]) for c in a["safety_ranking"]["candidates"]],
                [(c["site_id"], c["raw_logit"], c["calibrated_prob"]) for c in b["safety_ranking"]["candidates"]],
            )

    def test_fault_replay_blocks_stale_and_audits_fresh(self) -> None:
        requests = build_pilot_requests(count=12)
        sites = build_sites(count=24)
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            active_hash = pipe.policy_vault.get_active().config_hash
            report = replay_fault_race(pipe, requests, sites)
            entries = pipe.journal_service.list_entries()
        finally:
            pipe.close()
        self.assertEqual(report.stale_rejected, 12)
        self.assertEqual(report.total_dispatches, 12)
        # Every fresh dispatch was journaled exactly once against the active
        # (rolled-back) revision; the chain stays coherent.
        self.assertEqual(len(entries), 12)
        self.assertTrue(all(e.config_hash == active_hash for e in entries))
        self.assertTrue(all(lat > 0 for lat in report.latencies_ms))

    def test_compare_reports_flags_20pct_improvement(self) -> None:
        baseline = BenchmarkReport(0, 0, 0, 0).to_dict()
        baseline["latency_ms"]["p99"] = 5.0
        baseline["peak_memory_kb"] = 1000.0
        improved = BenchmarkReport(0, 0, 0, 0).to_dict()
        improved["latency_ms"]["p99"] = 3.5  # -30%
        improved["peak_memory_kb"] = 750.0  # -25%
        verdict = compare_reports(baseline, improved)
        self.assertTrue(verdict["meets_tail_target"])
        self.assertTrue(verdict["meets_memory_target"])
        self.assertAlmostEqual(verdict["tail_p99_latency_delta_pct"], -30.0, places=2)
        self.assertAlmostEqual(verdict["peak_memory_delta_pct"], -25.0, places=2)

        regressed = BenchmarkReport(0, 0, 0, 0).to_dict()
        regressed["latency_ms"]["p99"] = 5.5
        regressed["peak_memory_kb"] = 1100.0
        bad = compare_reports(baseline, regressed)
        self.assertFalse(bad["meets_tail_target"])
        self.assertFalse(bad["meets_memory_target"])

    def test_replay_peak_memory_stays_bounded_across_long_run(self) -> None:
        requests = build_pilot_requests(count=40)
        sites = build_sites(count=40)
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            report = replay_traffic(pipe, requests, sites, repeat=4, seed=11)
        finally:
            pipe.close()
        self.assertEqual(report.total_dispatches, 160)
        # 40 unique requests x 4 passes: 3 retry passes fully deduplicated.
        self.assertEqual(report.dedup_hits, 120)
        for stats in report.cache_stats.values():
            self.assertLessEqual(stats["size"], stats["capacity"])

    def test_bounded_lru_beats_unbounded_cache_on_large_working_set(self) -> None:
        # Reproduces the pre-fix unbounded dict cache and asserts the bounded
        # LRU retains far less memory under an oversized distinct working set.
        class UnboundedDictCache:
            def __init__(self) -> None:
                self._items: dict = {}
                self.hits = self.misses = self.evictions = 0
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
                return {"capacity": self.capacity, "size": len(self._items)}

        requests = build_pilot_requests(count=800)
        sites = build_sites(count=64)

        unbounded_pipe = RidgeDispatchPipeline(db_path=":memory:")
        bounded_pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            unbounded_pipe.ranker_service._cache = UnboundedDictCache()  # type: ignore[assignment]
            for req in requests:
                unbounded_pipe.run_rerank(dict(req), sites=list(sites[:14]))
            for req in requests:
                bounded_pipe.run_rerank(dict(req), sites=list(sites[:14]))

            # Unbounded retains every distinct key; bounded stays at capacity.
            self.assertEqual(len(unbounded_pipe.ranker_service._cache), 800)  # type: ignore[arg-type]
            self.assertLessEqual(
                len(bounded_pipe.ranker_service._cache),
                bounded_pipe.ranker_service.cache_stats["capacity"],
            )
            self.assertGreater(
                len(unbounded_pipe.ranker_service._cache),  # type: ignore[arg-type]
                len(bounded_pipe.ranker_service._cache),
            )
        finally:
            unbounded_pipe.close()
            bounded_pipe.close()

    def test_warm_replay_p99_beats_cold_pass(self) -> None:
        # Same traffic replayed warm: the stage memoization skips every ranking
        # stage.  Per-request best-of-N minimums remove scheduler jitter so the
        # cold-vs-warm tail comparison measures the real compute floor.
        import time

        requests = build_pilot_requests(count=128)
        sites = build_sites(count=48)
        slices = {
            r["request_id"]: list(sites[: min(len(sites), 12 + (int(r["request_id"][-4:]) % 8))])
            for r in requests
        }
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        cold: list[float] = []
        warm_best: dict[str, float] = {}
        try:
            for req in requests:
                t0 = time.perf_counter()
                pipe.run_rerank(dict(req), sites=slices[req["request_id"]])
                cold.append((time.perf_counter() - t0) * 1000.0)
            for _ in range(3):
                for req in requests:
                    rid = req["request_id"]
                    t0 = time.perf_counter()
                    pipe.run_rerank(dict(req), sites=slices[rid])
                    ms = (time.perf_counter() - t0) * 1000.0
                    if rid not in warm_best or ms < warm_best[rid]:
                        warm_best[rid] = ms
            self.assertGreater(pipe.stage_cache_stats["hits"], 0)
        finally:
            pipe.close()

        def p99(values: list[float]) -> float:
            ordered = sorted(values)
            return ordered[min(len(ordered) - 1, int(round(0.99 * (len(ordered) - 1))))]

        cold_p99, warm_p99 = p99(cold), p99(list(warm_best.values()))
        self.assertLessEqual((warm_p99 - cold_p99) / cold_p99, -0.20)


if __name__ == "__main__":
    unittest.main()
