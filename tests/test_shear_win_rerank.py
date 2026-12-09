import unittest

from paraglider_ridge_rank.aspect_div_mixer import DiversifiedCandidate
from paraglider_ridge_rank.shear_win_rerank import (
    ShearWinConfig,
    ShearWinRerankService,
    merge_half_open_intervals,
)


def _div_cand(
    site_id: str,
    base_score: float,
    lift: float,
    peak_utc: str,
    warnings: tuple[dict, ...] = (),
) -> DiversifiedCandidate:
    return DiversifiedCandidate(
        site_id=site_id,
        site_name=site_id,
        ridge_zone="zone",
        terrain_type="ridge_soaring",
        aspect_bucket="E",
        launch_azimuth_deg=90.0,
        base_score=base_score,
        diversity_adjusted_score=base_score,
        thermal_lift_ms=lift,
        thermal_peak_utc=peak_utc,
        shear_warnings=warnings,
        mix_rank=1,
        reason_codes=("QUOTA_CONSERVED",),
    )


class TestShearWinRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ShearWinRerankService(
            ShearWinConfig(thermal_half_life_min=90.0, min_thermal_decay_factor=0.2)
        )

    def test_half_open_utc_and_merged_intervals(self) -> None:
        # Overlapping intervals in mixed +08:00 and Z offsets: [06:00Z, 06:30Z) and [06:15Z, 06:45Z)
        merged, total_sec, notes = merge_half_open_intervals(
            [
                {"start_utc": "2026-06-15T14:00:00+08:00", "end_utc": "2026-06-15T14:30:00+08:00"},
                {"start_utc": "2026-06-15T06:15:00Z", "end_utc": "2026-06-15T06:45:00Z"},
            ]
        )
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(total_sec, 2700.0, places=2)
        self.assertEqual(notes, ())

        cands = [
            _div_cand(
                "BOUNDARY-END-OK",
                3.0,
                2.5,
                "2026-06-15T06:20:00Z",
                warnings=({"start_utc": "2026-06-15T06:00:00Z", "end_utc": "2026-06-15T06:30:00Z"},),
            ),
            _div_cand(
                "BOUNDARY-START-EXCLUDED",
                4.0,
                3.0,
                "2026-06-15T06:20:00Z",
                warnings=({"start_utc": "2026-06-15T06:30:00Z", "end_utc": "2026-06-15T07:00:00Z"},),
            ),
        ]
        res = self.service.rerank(cands, launch_time_utc="2026-06-15T06:30:00Z", config_hash="h1")
        self.assertEqual([s.site_id for s in res.final_slots], ["BOUNDARY-END-OK"])
        self.assertEqual([e.site_id for e in res.excluded_sites], ["BOUNDARY-START-EXCLUDED"])
        self.assertIn("SHEAR_WINDOW_EXCLUDED", res.excluded_sites[0].reason_codes)

    def test_degenerate_empty_shear_interval_ignored(self) -> None:
        merged, total_sec, notes = merge_half_open_intervals(
            [{"start_utc": "2026-06-15T07:00:00Z", "end_utc": "2026-06-15T07:00:00Z"}]
        )
        self.assertEqual(merged, ())
        self.assertEqual(total_sec, 0.0)
        self.assertIn("DEGENERATE_EMPTY_INTERVAL", notes)

    def test_thermal_decay_reorders_by_peak_proximity(self) -> None:
        cands = [
            _div_cand("STALE-PEAK", 2.0, 4.0, "2026-06-15T03:30:00Z"),
            _div_cand("FRESH-PEAK", 2.0, 3.8, "2026-06-15T06:25:00Z"),
        ]
        res = self.service.rerank(cands, launch_time_utc="2026-06-15T06:30:00Z", config_hash="h2")
        self.assertEqual(res.final_slots[0].site_id, "FRESH-PEAK")
        self.assertGreater(res.final_slots[0].thermal_decay_factor, res.final_slots[1].thermal_decay_factor)

    def test_expired_thermal_window_excluded(self) -> None:
        cands = [_div_cand("EXPIRED", 3.0, 3.0, "2026-06-15T01:00:00Z")]
        res = self.service.rerank(cands, launch_time_utc="2026-06-15T06:30:00Z", config_hash="h3")
        self.assertEqual(len(res.final_slots), 0)
        self.assertEqual(len(res.excluded_sites), 1)
        self.assertIn("THERMAL_EXPIRED", res.excluded_sites[0].reason_codes)

    def test_config_hash_cache_invalidation_resets_result(self) -> None:
        cands = [_div_cand("S1", 2.5, 3.0, "2026-06-15T06:00:00Z")]
        r1 = self.service.rerank(cands, "2026-06-15T06:30:00Z", config_hash="h-old")
        self.assertFalse(r1.cache_hit)
        cleared = self.service.invalidate_cache("h-new")
        self.assertEqual(cleared, 1)
        r2 = self.service.rerank(cands, "2026-06-15T06:30:00Z", config_hash="h-new")
        self.assertFalse(r2.cache_hit)
        self.assertEqual(r2.config_hash, "h-new")

    def test_cache_hit_on_identical_request(self) -> None:
        cands = [_div_cand("S1", 2.5, 3.0, "2026-06-15T06:00:00Z")]
        r1 = self.service.rerank(cands, "2026-06-15T06:30:00Z", config_hash="h-same")
        r2 = self.service.rerank(cands, "2026-06-15T14:30:00+08:00", config_hash="h-same")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)


if __name__ == "__main__":
    unittest.main()
