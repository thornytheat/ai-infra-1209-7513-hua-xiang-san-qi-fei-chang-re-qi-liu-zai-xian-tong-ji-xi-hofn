import math
import unittest

from paraglider_ridge_rank.thermal_welford_norm import (
    METEO_FEATURE_KEYS,
    ThermalWelfordNormService,
    WelfordAccumulator,
)


class TestThermalWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ThermalWelfordNormService()

    def test_large_offset_and_constant_vector(self) -> None:
        sites = [
            {
                "site_id": "S1",
                "wind_speed_ms": 5.0,
                "thermal_lift_ms": 2.0,
                "lapse_rate_c_km": 7.0,
                "turbulence_idx": 0.25,
                "base_pressure_hpa": 100000.001,
            },
            {
                "site_id": "S2",
                "wind_speed_ms": 5.0,
                "thermal_lift_ms": 3.0,
                "lapse_rate_c_km": 7.0,
                "turbulence_idx": 0.25,
                "base_pressure_hpa": 100000.002,
            },
            {
                "site_id": "S3",
                "wind_speed_ms": 5.0,
                "thermal_lift_ms": 4.0,
                "lapse_rate_c_km": 7.0,
                "turbulence_idx": 0.25,
                "base_pressure_hpa": 100000.003,
            },
        ]
        report = self.service.fit_transform(sites)
        pressure_stat = report.stats["base_pressure_hpa"]
        self.assertAlmostEqual(pressure_stat.mean, 100000.002, places=6)
        self.assertGreater(pressure_stat.variance, 0.0)
        self.assertFalse(pressure_stat.is_constant)

        wind_stat = report.stats["wind_speed_ms"]
        self.assertTrue(wind_stat.is_constant)
        self.assertEqual(wind_stat.std_dev, 0.0)

        for feat in report.site_features:
            self.assertIn("CONSTANT_FEATURE_GUARD", feat.reason_codes)
            self.assertEqual(feat.z_scores[0], 0.0)
            for val in feat.z_scores:
                self.assertTrue(math.isfinite(val))
        self.assertAlmostEqual(report.site_features[0].z_scores[4], -1.22474487, places=4)
        self.assertAlmostEqual(report.site_features[2].z_scores[4], 1.22474487, places=4)

    def test_masked_padding_excluded_from_stats(self) -> None:
        base_sites = [
            {
                "site_id": "S1",
                "wind_speed_ms": 4.0,
                "thermal_lift_ms": 2.0,
                "lapse_rate_c_km": 6.5,
                "turbulence_idx": 0.20,
                "base_pressure_hpa": 100500.0,
            },
            {
                "site_id": "S2",
                "wind_speed_ms": 8.0,
                "thermal_lift_ms": 4.0,
                "lapse_rate_c_km": 7.5,
                "turbulence_idx": 0.40,
                "base_pressure_hpa": 100700.0,
            },
        ]
        padded = base_sites + [
            {
                "site_id": "PAD-1",
                "wind_speed_ms": 999.0,
                "thermal_lift_ms": -999.0,
                "lapse_rate_c_km": 50.0,
                "turbulence_idx": 99.0,
                "base_pressure_hpa": 10.0,
            }
        ]
        rep_clean = self.service.fit_transform(base_sites)
        rep_padded = self.service.fit_transform(padded, valid_mask=[1, 1, 0])
        for key in METEO_FEATURE_KEYS:
            self.assertAlmostEqual(rep_clean.stats[key].mean, rep_padded.stats[key].mean, places=10)
            self.assertAlmostEqual(rep_clean.stats[key].std_dev, rep_padded.stats[key].std_dev, places=10)
        self.assertFalse(rep_padded.site_features[2].valid)
        self.assertEqual(rep_padded.site_features[2].reason_codes, ("MASKED_PADDING",))

    def test_fit_and_transform_parity_with_locked_stats(self) -> None:
        sites = [
            {"site_id": "A", "wind_speed_ms": 4.0, "thermal_lift_ms": 1.5, "lapse_rate_c_km": 6.0, "turbulence_idx": 0.1, "base_pressure_hpa": 100200.0},
            {"site_id": "B", "wind_speed_ms": 6.0, "thermal_lift_ms": 3.5, "lapse_rate_c_km": 8.0, "turbulence_idx": 0.3, "base_pressure_hpa": 100400.0},
        ]
        stats = self.service.fit_stats(sites)
        single = self.service.transform_with_stats([sites[0]], stats)
        full = self.service.transform_with_stats(sites, stats)
        self.assertEqual(single.site_features[0].z_scores, full.site_features[0].z_scores)

    def test_single_sample_triggers_constant_guard(self) -> None:
        sites = [
            {"site_id": "SOLO", "wind_speed_ms": 5.5, "thermal_lift_ms": 2.5, "lapse_rate_c_km": 7.0, "turbulence_idx": 0.25, "base_pressure_hpa": 100500.0}
        ]
        rep = self.service.fit_transform(sites)
        self.assertEqual(rep.valid_count, 1)
        self.assertTrue(all(st.is_constant for st in rep.stats.values()))
        self.assertEqual(rep.site_features[0].z_scores, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_empty_valid_batch_returns_explicit_reason(self) -> None:
        rep = self.service.fit_transform([{"site_id": "P0"}], valid_mask=[0])
        self.assertEqual(rep.valid_count, 0)
        self.assertIn("EMPTY_VALID_BATCH", rep.reason_codes)

    def test_non_finite_input_rejected(self) -> None:
        acc = WelfordAccumulator("wind_speed_ms")
        with self.assertRaises(ValueError):
            acc.update(float("nan"))


if __name__ == "__main__":
    unittest.main()
