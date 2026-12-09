import math
import unittest

from paraglider_ridge_rank.launch_safety_ranker import (
    LaunchSafetyRankerService,
    SafetyRankerConfig,
    decimal_reference_logsumexp,
    decimal_reference_softmax,
    expected_calibration_error,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.thermal_welford_norm import ThermalWelfordNormService


class TestLaunchSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot_svc = PilotContextService()
        self.norm_svc = ThermalWelfordNormService()
        self.ranker = LaunchSafetyRankerService(SafetyRankerConfig(temperature=1.25, ood_energy_threshold=-1.2))
        self.pilot = self.pilot_svc.prepare(
            {
                "request_id": "REQ-RANK-1",
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": 5.5,
                "launch_time_utc": "2026-06-15T06:30:00Z",
                "top_k": 4,
            }
        )

    def test_extreme_logits_decimal_parity(self) -> None:
        for logits in ([500.0, 498.5, -500.0], [-500.0, -499.0, -501.0], [-500.0, 0.0, 500.0]):
            lse_f = shifted_logsumexp(logits, temperature=1.25)
            lse_d = decimal_reference_logsumexp(logits, temperature=1.25)
            self.assertTrue(math.isfinite(lse_f))
            self.assertLess(abs(lse_f - lse_d), 1e-6)

            sm_f = shifted_softmax(logits, temperature=1.25)
            sm_d = decimal_reference_softmax(logits, temperature=1.25)
            self.assertAlmostEqual(sum(sm_f), 1.0, places=9)
            for a, b in zip(sm_f, sm_d):
                self.assertTrue(math.isfinite(a))
                self.assertLess(abs(a - b), 1e-6)

    def test_batch1_equals_padded_batch8(self) -> None:
        target_site = {
            "site_id": "SITE-DL-01",
            "site_name": "Cangshan East Ridge",
            "ridge_zone": "dali",
            "terrain_type": "ridge_soaring",
            "aspect_bucket": "E",
            "launch_azimuth_deg": 85.0,
            "min_wing_rating": "EN-A",
            "wind_speed_ms": 5.4,
            "wind_dir_deg": 90.0,
            "thermal_lift_ms": 2.9,
            "lapse_rate_c_km": 7.1,
            "turbulence_idx": 0.24,
            "base_pressure_hpa": 100420.0,
            "thermal_peak_utc": "2026-06-15T06:00:00Z",
        }
        pad_site = {
            "site_id": "PAD-X",
            "site_name": "Padding Slot",
            "terrain_type": "pad",
            "aspect_bucket": "N",
            "launch_azimuth_deg": 0.0,
            "wind_speed_ms": 99.0,
            "thermal_lift_ms": -50.0,
            "lapse_rate_c_km": 0.0,
            "turbulence_idx": 20.0,
            "base_pressure_hpa": 500.0,
        }
        locked_stats = self.norm_svc.fit_stats([target_site])
        norm_1 = self.norm_svc.transform_with_stats([target_site], locked_stats)
        res_1 = self.ranker.score_batch(
            pilot=self.pilot,
            sites=[target_site],
            norm_features=norm_1.site_features,
            valid_mask=[1],
            config_hash="cfg-v1",
            use_cache=False,
        )

        batch_8 = [target_site] + [dict(pad_site, site_id=f"PAD-{i}") for i in range(7)]
        mask_8 = [1, 0, 0, 0, 0, 0, 0, 0]
        norm_8 = self.norm_svc.transform_with_stats(batch_8, locked_stats, valid_mask=mask_8)
        res_8 = self.ranker.score_batch(
            pilot=self.pilot,
            sites=batch_8,
            norm_features=norm_8.site_features,
            valid_mask=mask_8,
            config_hash="cfg-v1",
            use_cache=False,
        )

        c1 = res_1.candidates[0]
        c8 = res_8.candidates[0]
        self.assertEqual(c1.site_id, c8.site_id)
        self.assertLess(abs(c1.raw_logit - c8.raw_logit), 1e-9)
        self.assertLess(abs(c1.calibrated_prob - c8.calibrated_prob), 1e-9)
        self.assertLess(abs(c1.helmholtz_energy - c8.helmholtz_energy), 1e-9)
        self.assertLess(abs(res_1.batch_logsumexp - res_8.batch_logsumexp), 1e-9)

    def test_helmholtz_ood_rejection_and_calibration(self) -> None:
        sites = [
            {
                "site_id": "SAFE-1",
                "terrain_type": "ridge_soaring",
                "aspect_bucket": "E",
                "launch_azimuth_deg": 88.0,
                "wind_speed_ms": 5.1,
                "thermal_lift_ms": 3.2,
                "lapse_rate_c_km": 7.3,
                "turbulence_idx": 0.21,
                "base_pressure_hpa": 100400.0,
            },
            {
                "site_id": "OOD-STORM",
                "terrain_type": "alpine_launch",
                "aspect_bucket": "NW",
                "launch_azimuth_deg": 310.0,
                "wind_speed_ms": 23.0,
                "thermal_lift_ms": -4.0,
                "lapse_rate_c_km": 11.0,
                "turbulence_idx": 3.8,
                "base_pressure_hpa": 99800.0,
            },
        ]
        norm = self.norm_svc.fit_transform(sites)
        res = self.ranker.score_batch(self.pilot, sites, norm_features=norm.site_features, config_hash="cfg-v1")
        self.assertIn("OOD-STORM", res.ood_rejected_ids)
        by_id = {c.site_id: c for c in res.candidates}
        self.assertTrue(by_id["OOD-STORM"].ood_rejected)
        self.assertFalse(by_id["OOD-STORM"].eligible)
        self.assertFalse(by_id["SAFE-1"].ood_rejected)
        ece = expected_calibration_error([0.9, 0.2, 0.85, 0.1], [1, 0, 1, 0], num_bins=5)
        self.assertLess(ece, 0.2)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        sites = [
            {
                "site_id": "SAFE-1",
                "terrain_type": "ridge_soaring",
                "aspect_bucket": "E",
                "launch_azimuth_deg": 90.0,
                "wind_speed_ms": 5.0,
                "thermal_lift_ms": 2.8,
                "lapse_rate_c_km": 7.0,
                "turbulence_idx": 0.22,
                "base_pressure_hpa": 100400.0,
            }
        ]
        first = self.ranker.score_batch(self.pilot, sites, config_hash="hash-1")
        second = self.ranker.score_batch(self.pilot, sites, config_hash="hash-1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        cleared = self.ranker.invalidate_cache("hash-2")
        self.assertEqual(cleared, 1)
        third = self.ranker.score_batch(self.pilot, sites, config_hash="hash-2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-2")

    def test_ineligible_site_sorted_after_eligible(self) -> None:
        sites = [
            {
                "site_id": "BAD-HIGH",
                "terrain_type": "alpine_launch",
                "aspect_bucket": "E",
                "launch_azimuth_deg": 90.0,
                "min_wing_rating": "EN-D",
                "wind_speed_ms": 5.0,
                "wind_dir_deg": 90.0,
                "thermal_lift_ms": 4.5,
                "lapse_rate_c_km": 8.0,
                "turbulence_idx": 0.20,
                "base_pressure_hpa": 100300.0,
            },
            {
                "site_id": "GOOD-MOD",
                "terrain_type": "ridge_soaring",
                "aspect_bucket": "SE",
                "launch_azimuth_deg": 120.0,
                "min_wing_rating": "EN-A",
                "wind_speed_ms": 5.0,
                "wind_dir_deg": 120.0,
                "thermal_lift_ms": 2.2,
                "lapse_rate_c_km": 6.8,
                "turbulence_idx": 0.22,
                "base_pressure_hpa": 100500.0,
            },
        ]
        suit_map = {s["site_id"]: self.pilot_svc.check_site_envelope(self.pilot, s) for s in sites}
        res = self.ranker.score_batch(self.pilot, sites, suitability_map=suit_map, config_hash="hash-order")
        self.assertEqual(res.candidates[0].site_id, "GOOD-MOD")
        self.assertTrue(res.candidates[0].eligible)
        self.assertFalse(res.candidates[1].eligible)

    def test_empty_logits_and_invalid_temperature(self) -> None:
        self.assertEqual(shifted_logsumexp([]), float("-inf"))
        self.assertEqual(shifted_softmax([]), ())
        self.assertEqual(helmholtz_free_energy([]), float("inf"))
        with self.assertRaises(ValueError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
