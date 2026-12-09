import json
from pathlib import Path
import tempfile
import unittest

from paraglider_ridge_rank.glider_rank_journal import (
    GENESIS_HASH,
    GliderRankJournalService,
    verify_hash_chain,
)
from paraglider_ridge_rank.ridge_wal_db import RidgeWalStore
from paraglider_ridge_rank.shear_win_rerank import FinalLaunchSlot, ShearRerankResult


def _sample_rerank(site_id: str, cfg_hash: str) -> ShearRerankResult:
    slot = FinalLaunchSlot(
        site_id=site_id,
        site_name=site_id,
        ridge_zone="cangshan",
        terrain_type="ridge_soaring",
        aspect_bucket="E",
        launch_azimuth_deg=85.0,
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


class TestGliderRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="journal_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.store = RidgeWalStore(self.tmp_dir / "journal.sqlite")
        self.journal = GliderRankJournalService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_sha256_hash_chain_links_entries(self) -> None:
        e1 = self.journal.record_rerank("REQ-1", "hash-a", _sample_rerank("S1", "hash-a"))
        e2 = self.journal.record_rerank("REQ-2", "hash-a", _sample_rerank("S2", "hash-a"))
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        self.assertNotEqual(e1.entry_hash, e2.entry_hash)

        ver = self.journal.verify_persisted_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.checked_count, 2)
        self.assertEqual(ver.head_hash, e2.entry_hash)

    def test_tampered_payload_or_prev_hash_detected(self) -> None:
        e1 = self.journal.record_rerank("REQ-1", "hash-a", _sample_rerank("S1", "hash-a"))
        e2 = self.journal.record_rerank("REQ-2", "hash-a", _sample_rerank("S2", "hash-a"))
        tampered = e2.to_dict()
        tampered["payload"]["final_site_ids"] = ["FORGED"]
        ver = verify_hash_chain([e1.to_dict(), tampered])
        self.assertFalse(ver.valid)
        self.assertEqual(ver.reason_code, "ENTRY_DIGEST_TAMPERED")
        self.assertEqual(ver.broken_seq_id, e2.seq_id)

        broken_link = e2.to_dict()
        broken_link["prev_hash"] = "f" * 64
        ver_link = verify_hash_chain([e1.to_dict(), broken_link])
        self.assertFalse(ver_link.valid)
        self.assertEqual(ver_link.reason_code, "PREV_HASH_MISMATCH")

    def test_atomic_json_export_via_fsync_and_replace(self) -> None:
        self.journal.record_rerank("REQ-1", "hash-exp", _sample_rerank("S1", "hash-exp"))
        export_path = self.tmp_dir / "exports" / "dispatch_journal.json"
        res = self.journal.export_atomic_json(export_path)
        self.assertTrue(export_path.is_file())
        self.assertTrue(res.chain_valid)
        self.assertEqual(res.entry_count, 1)
        data = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["entries"]), 1)
        self.assertTrue(data["verification"]["valid"])

    def test_cached_summary_invalidated_on_new_config_hash(self) -> None:
        self.journal.record_rerank("REQ-1", "hash-1", _sample_rerank("S1", "hash-1"))
        s1 = self.journal.get_cached_summary("hash-1")
        s2 = self.journal.get_cached_summary("hash-1")
        self.assertFalse(s1["cache_hit"])
        self.assertTrue(s2["cache_hit"])

        cleared = self.journal.invalidate_cache("hash-2")
        self.assertEqual(cleared, 1)
        s3 = self.journal.get_cached_summary("hash-2")
        self.assertFalse(s3["cache_hit"])
        self.assertEqual(s3["config_hash"], "hash-2")

    def test_empty_journal_chain_verification_valid(self) -> None:
        ver = self.journal.verify_persisted_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.checked_count, 0)
        self.assertEqual(ver.reason_code, "EMPTY_CHAIN_VALID")

    def test_export_creates_nested_parent_directories(self) -> None:
        nested = self.tmp_dir / "a" / "b" / "c" / "audit.json"
        res = self.journal.export_atomic_json(nested)
        self.assertTrue(nested.is_file())
        self.assertEqual(res.entry_count, 0)


if __name__ == "__main__":
    unittest.main()
