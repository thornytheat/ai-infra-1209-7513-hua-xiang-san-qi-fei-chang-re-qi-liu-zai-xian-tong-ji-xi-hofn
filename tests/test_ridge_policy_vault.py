import tempfile
from pathlib import Path
import unittest

from paraglider_ridge_rank.aspect_div_mixer import DiversifiedCandidate
from paraglider_ridge_rank.glider_rank_journal import GliderRankJournalService
from paraglider_ridge_rank.launch_safety_ranker import LaunchSafetyRankerService
from paraglider_ridge_rank.pilot_ctx_prep import PilotContextService
from paraglider_ridge_rank.ridge_policy_vault import (
    OptimisticLockError,
    PolicyNotFoundError,
    RidgePolicyVaultService,
)
from paraglider_ridge_rank.ridge_wal_db import RidgeWalStore
from paraglider_ridge_rank.shear_win_rerank import ShearWinRerankService


def _seed_payload() -> dict:
    return {
        "policy_id": "ridge-default-policy",
        "version": 1,
        "temperature": 1.25,
        "ood_energy_threshold": -1.2,
        "ood_zscore_cap": 6.5,
        "max_consecutive_aspect": 1,
        "sliding_window_size": 3,
        "diversity_penalty": 0.35,
        "thermal_half_life_min": 90.0,
        "min_thermal_decay_factor": 0.2,
        "category_weights": {
            "ridge_soaring": 0.4,
            "thermal_bowl": 0.3,
            "coastal_cliff": 0.2,
            "alpine_launch": 0.1,
        },
    }


class TestRidgePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="policy_vault_")
        self.db_path = Path(self._tmp.name) / "vault.sqlite"
        self.store = RidgeWalStore(self.db_path)
        self.ranker = LaunchSafetyRankerService()
        self.shear = ShearWinRerankService()
        self.journal = GliderRankJournalService(self.store)
        self.vault = RidgePolicyVaultService(
            store=self.store,
            ranker=self.ranker,
            shear_reranker=self.shear,
            journal=self.journal,
        )
        self.initial = self.vault.bootstrap(_seed_payload())

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_optimistic_lock_and_cache_invalidation(self) -> None:
        pilot = PilotContextService().prepare(
            {
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": 5.0,
                "launch_time_utc": "2026-06-15T06:30:00Z",
            }
        )
        site = {
            "site_id": "S1",
            "terrain_type": "ridge_soaring",
            "aspect_bucket": "E",
            "launch_azimuth_deg": 90.0,
            "wind_speed_ms": 5.0,
            "thermal_lift_ms": 3.0,
            "lapse_rate_c_km": 7.0,
            "turbulence_idx": 0.2,
            "base_pressure_hpa": 100400.0,
        }
        self.ranker.score_batch(pilot, [site], config_hash=self.initial.config_hash)
        self.shear.rerank(
            [
                DiversifiedCandidate(
                    site_id="S1",
                    site_name="S1",
                    ridge_zone="z",
                    terrain_type="ridge_soaring",
                    aspect_bucket="E",
                    launch_azimuth_deg=90.0,
                    base_score=2.0,
                    diversity_adjusted_score=2.0,
                    thermal_lift_ms=3.0,
                    thermal_peak_utc="2026-06-15T06:00:00Z",
                    shear_warnings=(),
                    mix_rank=1,
                )
            ],
            launch_time_utc="2026-06-15T06:30:00Z",
            config_hash=self.initial.config_hash,
        )
        self.journal.get_cached_summary(self.initial.config_hash)

        receipt = self.vault.publish(
            expected_version=1,
            updates={"temperature": 1.6, "thermal_half_life_min": 120.0},
            actor="lead-dispatcher",
            note="raise temp",
        )
        self.assertEqual(receipt.revision.version, 2)
        self.assertNotEqual(receipt.revision.config_hash, self.initial.config_hash)
        self.assertEqual(receipt.invalidated_modules["launch_safety_ranker"], 1)
        self.assertEqual(receipt.invalidated_modules["shear_win_rerank"], 1)
        self.assertEqual(receipt.invalidated_modules["glider_rank_journal"], 1)
        self.assertEqual(self.ranker.active_config_hash, receipt.revision.config_hash)
        self.assertEqual(self.shear.active_config_hash, receipt.revision.config_hash)
        self.assertEqual(self.journal.active_config_hash, receipt.revision.config_hash)

        with self.assertRaises(OptimisticLockError) as lock_err:
            self.vault.publish(expected_version=1, updates={"temperature": 2.0})
        self.assertEqual(lock_err.exception.reason_code, "STALE_POLICY_VERSION")
        self.assertEqual(lock_err.exception.actual_version, 2)

    def test_publish_increments_version_and_changes_hash(self) -> None:
        r2 = self.vault.publish(expected_version=1, updates={"ood_energy_threshold": -0.8})
        r3 = self.vault.publish(expected_version=2, updates={"max_consecutive_aspect": 2})
        self.assertEqual(r2.revision.version, 2)
        self.assertEqual(r3.revision.version, 3)
        self.assertNotEqual(r2.revision.config_hash, r3.revision.config_hash)

    def test_rollback_restores_prior_config_and_invalidates_caches(self) -> None:
        self.vault.publish(expected_version=1, updates={"temperature": 2.1})
        rb = self.vault.rollback(expected_version=2, target_version=1, actor="ops", note="revert temp")
        self.assertEqual(rb.revision.version, 3)
        self.assertEqual(rb.revision.config_hash, self.initial.config_hash)
        self.assertEqual(rb.revision.payload["temperature"], 1.25)
        self.assertEqual(self.ranker.active_config_hash, self.initial.config_hash)

    def test_rollback_missing_version_raises(self) -> None:
        with self.assertRaises(PolicyNotFoundError):
            self.vault.rollback(expected_version=1, target_version=99)

    def test_invalid_policy_bounds_rejected_atomically(self) -> None:
        with self.assertRaises(ValueError):
            self.vault.publish(expected_version=1, updates={"temperature": -0.5})
        self.assertEqual(self.vault.get_active().version, 1)

    def test_history_records_all_revisions(self) -> None:
        self.vault.publish(expected_version=1, updates={"temperature": 1.8})
        self.vault.rollback(expected_version=2, target_version=1)
        history = self.vault.list_history()
        self.assertEqual([h["version"] for h in history], [1, 2, 3])
        self.assertFalse(history[0]["is_active"])
        self.assertFalse(history[1]["is_active"])
        self.assertTrue(history[2]["is_active"])


if __name__ == "__main__":
    unittest.main()
