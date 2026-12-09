"""Journal idempotency: retried request_ids never append duplicate audit rows."""

import tempfile
import threading
import unittest
from pathlib import Path

from paraglider_ridge_rank.glider_rank_journal import GliderRankJournalService
from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.ridge_wal_db import RidgeWalStore
from paraglider_ridge_rank.shear_win_rerank import FinalLaunchSlot, ShearRerankResult


def _sample_rerank(site_id: str, cfg_hash: str) -> ShearRerankResult:
    slot = FinalLaunchSlot(
        site_id=site_id,
        site_name=site_id,
        ridge_zone="zone",
        terrain_type="ridge_soaring",
        aspect_bucket="E",
        launch_azimuth_deg=90.0,
        final_rank=1,
        base_score=2.5,
        thermal_decay_factor=0.95,
        final_score=2.6,
        launch_time_utc="2026-06-15T06:30:00Z",
        thermal_peak_utc="2026-06-15T06:15:00Z",
        merged_shear_seconds=0.0,
        reason_codes=("SHEAR_CLEAR",),
    )
    return ShearRerankResult(
        launch_time_utc="2026-06-15T06:30:00Z",
        config_hash=cfg_hash,
        final_slots=(slot,),
        excluded_sites=(),
        cache_hit=False,
    )


class TestJournalIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="journal_idem_")
        self.store = RidgeWalStore(Path(self._tmp.name) / "idem.sqlite")
        self.journal = GliderRankJournalService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_retry_same_request_id_returns_existing_entry(self) -> None:
        first = self.journal.record_rerank("RETRY-1", "hash-a", _sample_rerank("S1", "hash-a"))
        self.assertFalse(first.deduplicated)

        # A second attempt even carries different content; idempotency means
        # the original chain entry wins and no new row is appended.
        second = self.journal.record_rerank("RETRY-1", "hash-a", _sample_rerank("S9", "hash-a"))
        self.assertTrue(second.deduplicated)
        self.assertEqual(second.seq_id, first.seq_id)
        self.assertEqual(second.entry_hash, first.entry_hash)
        self.assertEqual(second.payload["final_site_ids"], ["S1"])

        entries = self.journal.list_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].request_id, "RETRY-1")
        self.assertTrue(self.journal.verify_persisted_chain().valid)

    def test_distinct_request_ids_still_append_and_chain(self) -> None:
        e1 = self.journal.record_rerank("REQ-1", "h", _sample_rerank("S1", "h"))
        e2 = self.journal.record_rerank("REQ-2", "h", _sample_rerank("S2", "h"))
        e1_retry = self.journal.record_rerank("REQ-1", "h", _sample_rerank("S1", "h"))
        self.assertFalse(e1.deduplicated)
        self.assertFalse(e2.deduplicated)
        self.assertTrue(e1_retry.deduplicated)
        self.assertEqual(len(self.journal.list_entries()), 2)
        self.assertEqual(self.journal.list_entries()[1].prev_hash, e1.entry_hash)

    def test_pipeline_retry_does_not_duplicate_journal_row(self) -> None:
        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            req = {
                "request_id": "PIPE-RETRY-1",
                "wing_rating": "EN-B",
                "orientation": "E",
                "wind_speed": 5.5,
                "launch_time_utc": "2026-06-15T06:30:00Z",
                "top_k": 4,
            }
            first = pipe.run_rerank(dict(req))
            second = pipe.run_rerank(dict(req))
            third = pipe.run_rerank(dict(req))

            self.assertFalse(first["journal_entry"]["deduplicated"])
            self.assertTrue(second["journal_entry"]["deduplicated"])
            self.assertTrue(third["journal_entry"]["deduplicated"])
            self.assertEqual(
                first["journal_entry"]["entry_hash"],
                second["journal_entry"]["entry_hash"],
            )
            entries = pipe.journal_service.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].request_id, "PIPE-RETRY-1")
            self.assertTrue(pipe.journal_service.verify_persisted_chain().valid)
        finally:
            pipe.close()

    def test_concurrent_same_request_id_inserts_exactly_one_row(self) -> None:
        outcomes: list[tuple] = []

        def worker() -> None:
            entry = self.journal.record_rerank("RACE-IDEM", "hash-a", _sample_rerank("S1", "hash-a"))
            outcomes.append((entry.seq_id, entry.deduplicated, entry.entry_hash))

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(len(outcomes), 12)
        fresh = [o for o in outcomes if not o[1]]
        dedup = [o for o in outcomes if o[1]]
        self.assertEqual(len(fresh), 1)
        self.assertEqual(len(dedup), 11)
        # Every caller received the same single persisted row/hash.
        self.assertEqual({o[0] for o in outcomes}, {fresh[0][0]})
        self.assertEqual({o[2] for o in outcomes}, {fresh[0][2]})
        entries = self.journal.list_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].request_id, "RACE-IDEM")
        self.assertTrue(self.journal.verify_persisted_chain().valid)


if __name__ == "__main__":
    unittest.main()
