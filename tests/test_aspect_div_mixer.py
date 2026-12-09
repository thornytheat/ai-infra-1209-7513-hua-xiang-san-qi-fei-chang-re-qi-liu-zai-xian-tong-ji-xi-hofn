import unittest

from paraglider_ridge_rank.aspect_div_mixer import (
    AspectDivMixerService,
    AspectMixConfig,
    allocate_hamilton_quotas,
    compute_max_consecutive_run,
)
from paraglider_ridge_rank.launch_safety_ranker import RankedSiteCandidate


def _cand(site_id: str, terrain: str, aspect: str, score: float, eligible: bool = True) -> RankedSiteCandidate:
    return RankedSiteCandidate(
        site_id=site_id,
        site_name=site_id,
        ridge_zone="zone",
        terrain_type=terrain,
        aspect_bucket=aspect,
        launch_azimuth_deg=90.0,
        raw_logit=score,
        head_logits=(score, score, score, score),
        calibrated_prob=0.1,
        helmholtz_energy=-3.0,
        ood_rejected=False,
        eligible=eligible,
        valid=True,
        thermal_lift_ms=2.5,
        thermal_peak_utc="2026-06-15T06:10:00Z",
        shear_warnings=(),
        reason_codes=("OK",),
    )


class TestAspectDivMixer(unittest.TestCase):
    def test_hamilton_quota_conservation_and_sliding_scatter(self) -> None:
        weights = {
            "ridge_soaring": 0.37,
            "thermal_bowl": 0.31,
            "coastal_cliff": 0.19,
            "alpine_launch": 0.13,
        }
        avail = {
            "ridge_soaring": 4,
            "thermal_bowl": 4,
            "coastal_cliff": 3,
            "alpine_launch": 3,
        }
        for k in (1, 3, 5, 7, 10):
            quotas = allocate_hamilton_quotas(k, weights, avail)
            self.assertEqual(sum(quotas.values()), k)
            for cat, q in quotas.items():
                self.assertLessEqual(q, avail[cat])

        mixer = AspectDivMixerService(AspectMixConfig(max_consecutive_aspect=1, sliding_window_size=3))
        pool = [
            _cand("R1", "ridge_soaring", "E", 5.0),
            _cand("R2", "ridge_soaring", "E", 4.8),
            _cand("R3", "ridge_soaring", "NE", 4.2),
            _cand("T1", "thermal_bowl", "SE", 4.6),
            _cand("T2", "thermal_bowl", "S", 4.1),
            _cand("C1", "coastal_cliff", "W", 3.9),
            _cand("A1", "alpine_launch", "NW", 3.7),
        ]
        res = mixer.mix(pool, top_k=5)
        self.assertEqual(res.allocated_slots, 5)
        self.assertEqual(sum(res.terrain_quotas.values()), 5)
        self.assertEqual(res.max_consecutive_aspect_run, 1)

    def test_hamilton_tie_breaking_deterministic(self) -> None:
        weights = {"alpha": 0.5, "beta": 0.5}
        avail = {"alpha": 3, "beta": 3}
        q1 = allocate_hamilton_quotas(3, weights, avail)
        q2 = allocate_hamilton_quotas(3, weights, {"beta": 3, "alpha": 3})
        self.assertEqual(q1, q2)
        self.assertEqual(sum(q1.values()), 3)

    def test_sliding_window_prevents_aspect_clustering(self) -> None:
        mixer = AspectDivMixerService(
            AspectMixConfig(
                max_consecutive_aspect=1,
                sliding_window_size=4,
                diversity_penalty=0.5,
                category_weights={"ridge_soaring": 0.5, "thermal_bowl": 0.5},
                category_min_quotas={"ridge_soaring": 1, "thermal_bowl": 1},
            )
        )
        pool = [
            _cand("S1", "ridge_soaring", "E", 6.0),
            _cand("S2", "ridge_soaring", "E", 5.9),
            _cand("S3", "thermal_bowl", "SE", 5.5),
            _cand("S4", "thermal_bowl", "W", 5.4),
        ]
        res = mixer.mix(pool, top_k=4)
        aspects = [c.aspect_bucket for c in res.selected]
        self.assertEqual(compute_max_consecutive_run(aspects), 1)

    def test_fallback_when_only_one_aspect_available(self) -> None:
        mixer = AspectDivMixerService(AspectMixConfig(max_consecutive_aspect=1))
        pool = [
            _cand("S1", "ridge_soaring", "E", 4.0),
            _cand("S2", "thermal_bowl", "E", 3.5),
        ]
        res = mixer.mix(pool, top_k=2)
        self.assertEqual(res.allocated_slots, 2)
        self.assertEqual(res.max_consecutive_aspect_run, 2)
        self.assertIn("ASPECT_FALLBACK_ONLY_SAME", res.selected[1].reason_codes)

    def test_zero_top_k_or_empty_pool_safe(self) -> None:
        mixer = AspectDivMixerService()
        res_empty = mixer.mix([], top_k=5)
        self.assertEqual(res_empty.allocated_slots, 0)
        res_zero = mixer.mix([_cand("S1", "ridge_soaring", "E", 4.0)], top_k=0)
        self.assertEqual(res_zero.allocated_slots, 0)

    def test_min_quota_clamped_by_availability(self) -> None:
        quotas = allocate_hamilton_quotas(
            total_slots=3,
            category_weights={"ridge_soaring": 0.6, "thermal_bowl": 0.4},
            available_counts={"ridge_soaring": 1, "thermal_bowl": 5},
            min_quotas={"ridge_soaring": 3, "thermal_bowl": 1},
        )
        self.assertEqual(quotas["ridge_soaring"], 1)
        self.assertEqual(quotas["thermal_bowl"], 2)
        self.assertEqual(sum(quotas.values()), 3)


if __name__ == "__main__":
    unittest.main()
