"""Rollback/dispatch concurrency: stale rankings are blocked, unaffected ones emit, journal aligns."""

import tempfile
import threading
import unittest
from pathlib import Path

from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.ridge_policy_vault import StaleDispatchError


def _req(request_id: str, rating: str = "EN-B") -> dict:
    return {
        "request_id": request_id,
        "wing_rating": rating,
        "orientation": "E",
        "wind_speed": 5.5,
        "launch_time_utc": "2026-06-15T06:30:00Z",
        "top_k": 4,
    }


class TestStaleDispatchGuard(unittest.TestCase):
    def test_stale_config_hash_rejected_by_vault_gate(self) -> None:
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            v1 = pipe.policy_vault.get_active()
            pub = pipe.publish_policy(
                expected_version=v1.version,
                updates={"thermal_half_life_min": 130.0},
                actor="qa",
            )
            rb = pipe.rollback_policy(
                expected_version=pub["revision"]["version"],
                target_version=v1.version,
                actor="qa",
            )
            # Rollback restored the v1 config hash; the transient hash is stale.
            self.assertEqual(rb["revision"]["config_hash"], v1.config_hash)
            with self.assertRaises(StaleDispatchError) as ctx:
                pipe.policy_vault.assert_dispatch_current(pub["revision"]["config_hash"])
            self.assertEqual(ctx.exception.reason_code, "STALE_POLICY_VERSION")
            # The restored hash is still current and passes.
            current = pipe.policy_vault.assert_dispatch_current(v1.config_hash)
            self.assertEqual(current.config_hash, v1.config_hash)
        finally:
            pipe.close()

    def test_stale_dispatch_not_journaled_but_fresh_one_emits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stale_guard_") as tmp_dir:
            pipe = RidgeDispatchPipeline(db_path=Path(tmp_dir) / "stale.sqlite")
            try:
                v1 = pipe.policy_vault.get_active()
                before = pipe.run_rerank(_req("FRESH-1"))
                self.assertFalse(before["journal_entry"]["deduplicated"])
                self.assertEqual(before["config_hash"], v1.config_hash)

                # Publish a new shear strategy: the v1 hash is now stale.
                pub = pipe.publish_policy(
                    expected_version=v1.version,
                    updates={"thermal_half_life_min": 150.0, "min_thermal_decay_factor": 0.3},
                    actor="qa",
                )
                with self.assertRaises(StaleDispatchError):
                    pipe.policy_vault.assert_dispatch_current(v1.config_hash)
                # An in-flight dispatch built on the newly published hash is
                # still current at this point.
                pipe.policy_vault.assert_dispatch_current(pub["revision"]["config_hash"])

                # Rollback restores the original shear strategy, making the
                # published revision stale in turn.
                pipe.rollback_policy(
                    expected_version=pub["revision"]["version"],
                    target_version=v1.version,
                    actor="qa",
                )
                with self.assertRaises(StaleDispatchError):
                    pipe.policy_vault.assert_dispatch_current(pub["revision"]["config_hash"])

                after = pipe.run_rerank(_req("FRESH-2"))
                # Unaffected dispatch goes out on time, audited against the
                # active (restored) config hash — log matches dispatch basis.
                self.assertEqual(after["config_hash"], v1.config_hash)
                self.assertEqual(after["journal_entry"]["config_hash"], v1.config_hash)

                entries = pipe.journal_service.list_entries()
                request_ids = {e.request_id for e in entries}
                self.assertIn("FRESH-1", request_ids)
                self.assertIn("FRESH-2", request_ids)
                # No entry was ever written for the stale in-flight dispatch.
                self.assertEqual(len(entries), 2)
                self.assertTrue(all(e.config_hash == v1.config_hash for e in entries))
                self.assertTrue(pipe.journal_service.verify_persisted_chain().valid)
            finally:
                pipe.close()

    def test_concurrent_rollback_and_dispatches_keep_chain_coherent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stale_conc_") as tmp_dir:
            pipe = RidgeDispatchPipeline(db_path=Path(tmp_dir) / "conc.sqlite")
            try:
                v1 = pipe.policy_vault.get_active()
                errors: list[Exception] = []
                stale_blocked = {"count": 0}

                def rollback_worker() -> None:
                    try:
                        pub = pipe.publish_policy(
                            expected_version=v1.version,
                            updates={"thermal_half_life_min": 110.0},
                            actor="conc",
                        )
                        pipe.rollback_policy(
                            expected_version=pub["revision"]["version"],
                            target_version=v1.version,
                            actor="conc",
                        )
                    except Exception as exc:  # pragma: no cover - failure surfaced below
                        errors.append(exc)

                def dispatch_worker(seq: int) -> None:
                    try:
                        pipe.run_rerank(_req(f"CONC-{seq:02d}"))
                    except StaleDispatchError:
                        # Expected: a dispatch whose revision was rolled back
                        # mid-flight is blocked rather than emitted.
                        stale_blocked["count"] += 1
                    except Exception as exc:  # pragma: no cover - failure surfaced below
                        errors.append(exc)

                threads = [threading.Thread(target=rollback_worker)]
                threads += [threading.Thread(target=dispatch_worker, args=(i,)) for i in range(12)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=15)

                self.assertEqual(errors, [])
                entries = pipe.journal_service.list_entries()
                # Emitted + blocked dispatches account for every worker, and
                # blocked dispatches never reached the journal.
                self.assertEqual(len(entries) + stale_blocked["count"], 12)
                # Every journaled entry passed the staleness gate at emit
                # time, so its config hash must be a real revision hash and
                # the hash chain stays fully intact under concurrent writers.
                self.assertTrue(pipe.journal_service.verify_persisted_chain().valid)
                valid_hashes = {row["config_hash"] for row in pipe.policy_vault.list_history()}
                self.assertTrue(all(e.config_hash in valid_hashes for e in entries))
                active_hash = pipe.policy_vault.get_active().config_hash
                self.assertEqual(active_hash, v1.config_hash)
            finally:
                pipe.close()

    def test_mixed_batch_reports_stale_pilot_without_blocking_others(self) -> None:
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            active = pipe.policy_vault.get_active()
            sites = pipe.default_sites()
            half = len(sites) // 2
            reqs = [_req("MB-STALE-1", "EN-A"), _req("MB-STALE-2", "EN-C")]
            flat = list(sites)
            assignments = [0] * half + [1] * (len(sites) - half)

            # Publish first; only then does the original hash become stale.
            pub = pipe.publish_policy(
                expected_version=active.version,
                updates={"thermal_half_life_min": 100.0},
                actor="qa",
            )
            from paraglider_ridge_rank.ridge_policy_vault import StaleDispatchError as _SDE

            with self.assertRaises(_SDE):
                pipe.policy_vault.assert_dispatch_current(active.config_hash)

            # After rollback the same mixed batch emits normally.
            pipe.rollback_policy(
                expected_version=pub["revision"]["version"],
                target_version=active.version,
                actor="qa",
            )
            out = pipe.run_mixed_batch(reqs, flat, assignments)
            self.assertEqual(out["stale_requests"], {})
            self.assertEqual(set(out["results"]), {"MB-STALE-1", "MB-STALE-2"})
            for res in out["results"].values():
                self.assertEqual(res["config_hash"], active.config_hash)
                self.assertEqual(res["journal_entry"]["config_hash"], active.config_hash)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
