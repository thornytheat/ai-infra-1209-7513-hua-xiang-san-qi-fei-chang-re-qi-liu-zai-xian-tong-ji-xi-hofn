"""Bounded LRU caches keep peak memory flat under replay traffic."""

import unittest

from paraglider_ridge_rank.common_caches import BoundedLruCache
from paraglider_ridge_rank.launch_safety_ranker import LaunchSafetyRankerService
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.shear_win_rerank import ShearWinRerankService, ShearWinConfig


class TestBoundedLruCache(unittest.TestCase):
    def test_eviction_respects_capacity_and_lru_order(self) -> None:
        cache: BoundedLruCache[str, int] = BoundedLruCache(3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.get("a"), 1)  # touch "a" so "b" is now LRU
        cache.set("d", 4)  # evicts "b"
        self.assertNotIn("b", cache)
        self.assertEqual(len(cache), 3)
        self.assertEqual(cache.evictions, 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.hits, 2)
        self.assertEqual(cache.misses, 1)

    def test_clear_returns_size_and_resets_entries(self) -> None:
        cache: BoundedLruCache[str, int] = BoundedLruCache(2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.clear(), 2)
        self.assertEqual(len(cache), 0)
        self.assertIsNone(cache.get("a"))

    def test_invalid_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BoundedLruCache(0)


class TestServiceCacheBounds(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot_svc = PilotContextService()
        self.pilot = self.pilot_svc.prepare(
            {
                "request_id": "REQ-CACHE",
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": 5.0,
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )

    def test_ranker_cache_never_exceeds_capacity(self) -> None:
        ranker = LaunchSafetyRankerService(cache_capacity=4)
        for i in range(20):
            site = {
                "site_id": f"S{i}",
                "terrain_type": "ridge_soaring",
                "aspect_bucket": "E",
                "launch_azimuth_deg": 90.0,
                "wind_speed_ms": 5.0 + i * 0.05,
                "thermal_lift_ms": 2.5,
                "lapse_rate_c_km": 7.0,
                "turbulence_idx": 0.2,
                "base_pressure_hpa": 100400.0,
            }
            ranker.score_batch(self.pilot, [site], config_hash="h1")
        stats = ranker.cache_stats
        self.assertLessEqual(stats["size"], 4)
        self.assertEqual(stats["capacity"], 4)
        self.assertGreaterEqual(stats["evictions"], 16)

    def test_shear_cache_never_exceeds_capacity(self) -> None:
        from paraglider_ridge_rank.aspect_div_mixer import DiversifiedCandidate

        shear = ShearWinRerankService(ShearWinConfig(), cache_capacity=3)

        def cand(site_id: str) -> DiversifiedCandidate:
            return DiversifiedCandidate(
                site_id=site_id,
                site_name=site_id,
                ridge_zone="z",
                terrain_type="ridge_soaring",
                aspect_bucket="E",
                launch_azimuth_deg=90.0,
                base_score=2.0,
                diversity_adjusted_score=2.0,
                thermal_lift_ms=3.0,
                thermal_peak_utc="2026-06-15T06:15:00Z",
                shear_warnings=(),
                mix_rank=1,
            )

        for i in range(10):
            shear.rerank([cand(f"S{i}")], "2026-06-15T06:30:00Z", config_hash="h1")
        stats = shear.cache_stats
        self.assertLessEqual(stats["size"], 3)
        self.assertGreaterEqual(stats["evictions"], 7)


if __name__ == "__main__":
    unittest.main()
