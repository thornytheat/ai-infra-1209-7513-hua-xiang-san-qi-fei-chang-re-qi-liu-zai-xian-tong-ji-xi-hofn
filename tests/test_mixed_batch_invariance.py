"""Mixed-batch invariance: shuffled/padded multi-pilot batches must equal standalone ranking."""

import unittest

from paraglider_ridge_rank.launch_safety_ranker import LaunchSafetyRankerService, SafetyRankerConfig
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.thermal_welford_norm import ThermalWelfordNormService


def _site(site_id: str, terrain: str, aspect: str, azimuth: float, wind: float, lift: float, turb: float) -> dict:
    return {
        "site_id": site_id,
        "site_name": site_id,
        "ridge_zone": "zone",
        "terrain_type": terrain,
        "aspect_bucket": aspect,
        "launch_azimuth_deg": azimuth,
        "min_wing_rating": "EN-A",
        "wind_speed_ms": wind,
        "wind_dir_deg": azimuth,
        "thermal_lift_ms": lift,
        "lapse_rate_c_km": 7.0,
        "turbulence_idx": turb,
        "base_pressure_hpa": 100350.0,
        "thermal_peak_utc": "2026-06-15T06:15:00Z",
        "shear_warnings": [],
    }


class TestMixedBatchInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot_svc = PilotContextService()
        self.norm_svc = ThermalWelfordNormService()
        self.ranker = LaunchSafetyRankerService(SafetyRankerConfig())
        self.pilots = [
            self.pilot_svc.prepare(
                {
                    "request_id": "PILOT-A",
                    "wing_rating": "EN-A",
                    "orientation": "E",
                    "wind_speed": 5.0,
                    "launch_time_utc": "2026-06-15T06:30:00Z",
                    "top_k": 4,
                }
            ),
            self.pilot_svc.prepare(
                {
                    "request_id": "PILOT-B",
                    "wing_rating": "EN-C",
                    "orientation": "NW",
                    "wind_speed": 8.0,
                    "launch_time_utc": "2026-06-15T06:30:00Z",
                    "top_k": 4,
                }
            ),
            self.pilot_svc.prepare(
                {
                    "request_id": "PILOT-C",
                    "wing_rating": "EN-D",
                    "orientation": "S",
                    "wind_speed": 10.0,
                    "launch_time_utc": "2026-06-15T06:30:00Z",
                    "top_k": 4,
                }
            ),
        ]
        self.sites = [
            _site("S1", "ridge_soaring", "E", 90.0, 5.0, 3.0, 0.2),
            _site("S2", "thermal_bowl", "NW", 315.0, 6.0, 3.4, 0.3),
            _site("S3", "coastal_cliff", "S", 180.0, 7.0, 2.2, 0.25),
            _site("S4", "alpine_launch", "NE", 45.0, 8.0, 2.8, 0.4),
            _site("S5", "ridge_soaring", "SE", 135.0, 5.5, 3.1, 0.22),
            _site("S6", "thermal_bowl", "W", 270.0, 6.5, 2.6, 0.35),
        ]

    def _standalone(self, pilot, group_sites):
        stats = self.norm_svc.fit_stats(group_sites)
        norm = self.norm_svc.transform_with_stats(group_sites, stats)
        suit = {
            str(s.get("site_id", f"SITE-{i}")): self.pilot_svc.check_site_envelope(pilot, s)
            for i, s in enumerate(group_sites)
        }
        return self.ranker.score_batch(
            pilot=pilot,
            sites=group_sites,
            norm_features=norm.site_features,
            suitability_map=suit,
            config_hash="cfg-mix",
            use_cache=False,
        )

    def test_shuffled_interleaved_batch_matches_standalone(self) -> None:
        # Interleave rows from all three pilots, deliberately out of order.
        groups = {
            0: [self.sites[0], self.sites[4]],
            1: [self.sites[1], self.sites[3], self.sites[5]],
            2: [self.sites[2]],
        }
        flat_sites = [
            self.sites[1],  # pilot B
            self.sites[0],  # pilot A
            self.sites[2],  # pilot C
            self.sites[3],  # pilot B
            self.sites[4],  # pilot A
            self.sites[5],  # pilot B
        ]
        assignments = [1, 0, 2, 1, 0, 1]

        # Per-pilot normalization computed on each pilot's own valid subset.
        norm_by_pilot = {}
        suit_by_pilot = {}
        for owner, group_sites in groups.items():
            pilot = self.pilots[owner]
            stats = self.norm_svc.fit_stats(group_sites)
            norm_by_pilot[pilot.request_id] = self.norm_svc.transform_with_stats(group_sites, stats).site_features
            suit_by_pilot[pilot.request_id] = {
                str(s["site_id"]): self.pilot_svc.check_site_envelope(pilot, s) for s in group_sites
            }

        mixed = self.ranker.score_mixed_batch(
            pilots=self.pilots,
            sites=flat_sites,
            pilot_assignments=assignments,
            norm_features_by_pilot=norm_by_pilot,
            suitability_maps=suit_by_pilot,
            config_hash="cfg-mix",
        )

        self.assertEqual(set(mixed), {"PILOT-A", "PILOT-B", "PILOT-C"})
        for owner, group_sites in groups.items():
            pilot = self.pilots[owner]
            standalone = self._standalone(pilot, group_sites)
            mixed_result = mixed[pilot.request_id]
            self.assertEqual(
                [c.site_id for c in standalone.candidates if c.valid],
                [c.site_id for c in mixed_result.candidates if c.valid],
            )
            for solo_c, mix_c in zip(
                [c for c in standalone.candidates if c.valid],
                [c for c in mixed_result.candidates if c.valid],
            ):
                self.assertEqual(solo_c.site_id, mix_c.site_id)
                self.assertLess(abs(solo_c.raw_logit - mix_c.raw_logit), 1e-9)
                self.assertLess(abs(solo_c.calibrated_prob - mix_c.calibrated_prob), 1e-9)
                self.assertLess(abs(solo_c.helmholtz_energy - mix_c.helmholtz_energy), 1e-9)
            self.assertLess(abs(standalone.batch_logsumexp - mixed_result.batch_logsumexp), 1e-9)

    def test_padded_mixed_batch_keeps_padding_out_of_reduction(self) -> None:
        pad = dict(self.sites[0], site_id="PAD-0", wind_speed_ms=99.0, turbulence_idx=20.0)
        flat = [pad, self.sites[1], self.sites[3], pad]
        assignments = [-1, 0, 0, -1]
        mask = [0, 1, 1, 0]
        group = [self.sites[1], self.sites[3]]
        standalone = self._standalone(self.pilots[1], group)

        norm = self.norm_svc.transform_with_stats(
            group, self.norm_svc.fit_stats(group)
        ).site_features
        mixed = self.ranker.score_mixed_batch(
            pilots=[self.pilots[1]],
            sites=flat,
            pilot_assignments=assignments,
            valid_mask=mask,
            norm_features_by_pilot={"PILOT-B": norm},
            config_hash="cfg-mix",
        )
        mixed_result = mixed["PILOT-B"]
        self.assertEqual(mixed_result.valid_count, 2)
        for solo_c, mix_c in zip(standalone.candidates, mixed_result.candidates):
            self.assertLess(abs(solo_c.calibrated_prob - mix_c.calibrated_prob), 1e-9)

    def test_pipeline_mixed_batch_equals_pipeline_standalone(self) -> None:
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            req_a = {
                "request_id": "MB-A",
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": 5.5,
                "launch_time_utc": "2026-06-15T06:30:00Z",
                "top_k": 4,
            }
            req_b = {
                "request_id": "MB-B",
                "wing_rating": "EN-D",
                "orientation": "NW",
                "wind_speed": 9.5,
                "launch_time_utc": "2026-06-15T06:30:00Z",
                "top_k": 4,
            }
            sites_a = self.sites[:3]
            sites_b = self.sites[3:]
            solo_a = pipe.run_rerank(dict(req_a), sites=list(sites_a), persist_journal=False)
            solo_b = pipe.run_rerank(dict(req_b), sites=list(sites_b), persist_journal=False)

            # Interleave rows while preserving each pilot's within-group
            # ordering; the mixed batch must regroup them identically.
            flat = [self.sites[0], self.sites[3], self.sites[1], self.sites[4], self.sites[2], self.sites[5]]
            assignments = [0, 1, 0, 1, 0, 1]
            mixed = pipe.run_mixed_batch(
                pilot_requests=[req_a, req_b],
                sites=flat,
                pilot_assignments=assignments,
                persist_journal=False,
            )
            self.assertEqual(mixed["stale_requests"], {})
            mix_a = mixed["results"]["MB-A"]
            mix_b = mixed["results"]["MB-B"]

            self.assertEqual(
                [s["site_id"] for s in solo_a["final_dispatch"]["final_slots"]],
                [s["site_id"] for s in mix_a["final_dispatch"]["final_slots"]],
            )
            self.assertEqual(
                [s["site_id"] for s in solo_b["final_dispatch"]["final_slots"]],
                [s["site_id"] for s in mix_b["final_dispatch"]["final_slots"]],
            )
            for solo_res, mix_res in ((solo_a, mix_a), (solo_b, mix_b)):
                solo_scores = [
                    (c["site_id"], c["raw_logit"], c["calibrated_prob"])
                    for c in solo_res["safety_ranking"]["candidates"]
                    if c["valid"]
                ]
                mix_scores = [
                    (c["site_id"], c["raw_logit"], c["calibrated_prob"])
                    for c in mix_res["safety_ranking"]["candidates"]
                    if c["valid"]
                ]
                self.assertEqual(solo_scores, mix_scores)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
