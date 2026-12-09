import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from paraglider_ridge_rank.cli import main as cli_main
from paraglider_ridge_rank.pipeline import RidgeDispatchPipeline
from paraglider_ridge_rank.server import create_http_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_pipeline_demo_dispatch_and_chain(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e_pipe_") as tmp_dir:
            pipe = RidgeDispatchPipeline(db_path=Path(tmp_dir) / "ridge.sqlite")
            try:
                res = pipe.run_rerank(
                    {
                        "request_id": "E2E-REQ-1",
                        "wing_rating": "EN-B",
                        "orientation": "E",
                        "wind_speed": "21.6 km/h",
                        "launch_time_utc": "2026-06-15T06:30:00Z",
                        "top_k": 5,
                    }
                )
                self.assertEqual(res["policy_version"], 1)
                self.assertFalse(res["db_status"]["degraded"])
                self.assertLessEqual(res["aspect_mixing"]["max_consecutive_aspect_run"], 1)
                slots = res["final_dispatch"]["final_slots"]
                self.assertGreaterEqual(len(slots), 1)
                self.assertTrue(pipe.journal_service.verify_persisted_chain().valid)
            finally:
                pipe.close()

    def test_unwritable_db_blocker_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e_blocker_") as tmp_dir:
            blocker = Path(tmp_dir) / "blocker_file"
            blocker.write_text("file blocking mkdir", encoding="utf-8")
            unwritable_db = blocker / "nested.sqlite"

            pipe = RidgeDispatchPipeline(db_path=unwritable_db)
            try:
                status = pipe.store.status_snapshot()
                self.assertTrue(status["degraded"])
                self.assertEqual(status["reason_code"], "DB_DEGRADED_MEMORY")
                res = pipe.run_rerank(
                    {
                        "request_id": "DEGRADED-E2E",
                        "wing_rating": "EN-B",
                        "orientation": "NE",
                        "wind_speed": "5.5",
                        "launch_time_utc": "2026-06-15T06:30:00Z",
                        "top_k": 4,
                    }
                )
                self.assertGreaterEqual(len(res["final_dispatch"]["final_slots"]), 1)
            finally:
                pipe.close()

    def test_cli_subcommands_return_structured_json(self) -> None:
        for argv in (
            ["demo"],
            ["degraded"],
            ["rerank", "--rating", "EN-C", "--orientation", "SE", "--wind-speed", "14 kt"],
            ["policy", "show"],
            ["eval"],
        ):
            buf = io.StringIO()
            original_stdout = None
            import sys
            original_stdout = sys.stdout
            sys.stdout = buf
            try:
                exit_code = cli_main(argv)
            finally:
                sys.stdout = original_stdout
            self.assertEqual(exit_code, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_http_server_routes_and_bad_request_400(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e_http_") as tmp_dir:
            httpd = create_http_server(host="127.0.0.1", port=0, db_path=str(Path(tmp_dir) / "srv.sqlite"))
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urlopen(f"{base}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["data"]["healthy"])

                with urlopen(f"{base}/routes", timeout=3) as resp:
                    routes_data = json.loads(resp.read().decode("utf-8"))
                    paths = {r["path"] for r in routes_data["data"]["routes"]}
                    self.assertIn("/api/pipeline/rerank", paths)
                    self.assertIn("/api/policy/publish", paths)

                req_ok = Request(
                    f"{base}/api/pipeline/rerank",
                    data=json.dumps(
                        {
                            "pilot": {
                                "request_id": "HTTP-1",
                                "wing_rating": "EN-B",
                                "orientation": "E",
                                "wind_speed": "5.5",
                                "launch_time_utc": "2026-06-15T06:30:00Z",
                                "top_k": 4,
                            }
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_ok, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["data"]["request_id"], "HTTP-1")

                bad_req = Request(
                    f"{base}/api/pilot/normalize",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as http_err:
                    urlopen(bad_req, timeout=3)
                self.assertEqual(http_err.exception.code, 400)
            finally:
                httpd.shutdown()
                httpd.pipeline.close()
                httpd.server_close()
                thread.join(timeout=2)

    def test_policy_publish_rollback_propagates_across_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e_prop_") as tmp_dir:
            pipe = RidgeDispatchPipeline(db_path=Path(tmp_dir) / "prop.sqlite")
            try:
                r1 = pipe.run_rerank(
                    {
                        "request_id": "PROP-1",
                        "wing_rating": "EN-B",
                        "orientation": "E",
                        "wind_speed": 5.5,
                        "launch_time_utc": "2026-06-15T06:30:00Z",
                    }
                )
                pub = pipe.publish_policy(
                    expected_version=1,
                    updates={"temperature": 1.85, "thermal_half_life_min": 140.0},
                    actor="qa-test",
                )
                self.assertNotEqual(pub["revision"]["config_hash"], r1["config_hash"])
                self.assertEqual(pipe.ranker_service.active_config_hash, pub["revision"]["config_hash"])
                self.assertEqual(pipe.shear_reranker.active_config_hash, pub["revision"]["config_hash"])

                rb = pipe.rollback_policy(expected_version=2, target_version=1, actor="qa-test")
                self.assertEqual(rb["revision"]["config_hash"], r1["config_hash"])
            finally:
                pipe.close()

    def test_dirty_sample_data_end_to_end(self) -> None:
        root = _project_root()
        dirty_sites = json.loads((root / "sample_data" / "dirty_ridge_telemetry.json").read_text(encoding="utf-8"))["sites"]
        dirty_reqs = json.loads((root / "sample_data" / "dirty_pilot_requests.json").read_text(encoding="utf-8"))
        eval_cases = json.loads((root / "sample_data" / "ridge_eval_cases.json").read_text(encoding="utf-8"))

        pipe = RidgeDispatchPipeline(db_path=":memory:")
        try:
            for req in dirty_reqs:
                out = pipe.run_rerank(req, sites=dirty_sites)
                self.assertIn("SITE-OOD-99", out["safety_ranking"]["ood_rejected_ids"])
                excluded_ids = {e["site_id"] for e in out["final_dispatch"]["excluded_sites"]}
                final_ids = {s["site_id"] for s in out["final_dispatch"]["final_slots"]}
                self.assertNotIn("SITE-OOD-99", final_ids)
                self.assertTrue(len(final_ids) >= 1 or len(excluded_ids) >= 1)
            eval_summary = pipe.evaluate_benchmarks(eval_cases)
            self.assertEqual(eval_summary["total_queries"], 4)
            self.assertEqual(eval_summary["empty_prediction_count"], 1)
            self.assertEqual(eval_summary["empty_relevant_count"], 1)
            self.assertEqual(eval_summary["zero_hit_count"], 1)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
