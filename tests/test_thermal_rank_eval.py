import unittest

from paraglider_ridge_rank.thermal_rank_eval import (
    EvalQueryInput,
    ThermalRankEvalService,
    compute_intra_list_diversity,
)


class TestThermalRankEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ThermalRankEvalService()

    def test_ndcg_mrr_and_ild_exact_values(self) -> None:
        query = EvalQueryInput(
            query_id="Q1",
            k=3,
            predicted=(
                {"site_id": "S1", "aspect_bucket": "E", "terrain_type": "ridge_soaring"},
                {"site_id": "S2", "aspect_bucket": "SE", "terrain_type": "thermal_bowl"},
                {"site_id": "S3", "aspect_bucket": "W", "terrain_type": "coastal_cliff"},
            ),
            relevance={"S1": 3.0, "S2": 2.0, "S3": 1.0},
        )
        rep = self.service.evaluate_query(query)
        self.assertEqual(rep.status_code, "OK")
        self.assertAlmostEqual(rep.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(rep.mrr, 1.0, places=6)
        self.assertAlmostEqual(rep.intra_list_diversity, 1.0, places=6)
        self.assertEqual(rep.max_aspect_run, 1)

    def test_empty_predictions_safe_bucket(self) -> None:
        rep = self.service.evaluate_query(
            {"query_id": "Q-EMPTY-P", "k": 4, "predicted": [], "relevance": {"S1": 2.0}}
        )
        self.assertEqual(rep.status_code, "EMPTY_PREDICTIONS")
        self.assertEqual(rep.ndcg_at_k, 0.0)
        self.assertEqual(rep.mrr, 0.0)

    def test_empty_relevant_set_safe_bucket(self) -> None:
        rep = self.service.evaluate_query(
            {
                "query_id": "Q-EMPTY-R",
                "k": 4,
                "predicted": [{"site_id": "S1", "aspect_bucket": "E", "terrain_type": "ridge_soaring"}],
                "relevance": {},
            }
        )
        self.assertEqual(rep.status_code, "EMPTY_RELEVANT_SET")
        self.assertEqual(rep.ndcg_at_k, 0.0)
        self.assertEqual(rep.mrr, 0.0)

    def test_zero_hit_bucket_no_division_by_zero(self) -> None:
        rep = self.service.evaluate_query(
            {
                "query_id": "Q-ZERO",
                "k": 3,
                "predicted": [
                    {"site_id": "S9", "aspect_bucket": "N", "terrain_type": "coastal_cliff"},
                    {"site_id": "S8", "aspect_bucket": "N", "terrain_type": "coastal_cliff"},
                ],
                "relevance": {"S1": 3.0},
            }
        )
        self.assertEqual(rep.status_code, "ZERO_HIT_BUCKET")
        self.assertEqual(rep.hit_count, 0)
        self.assertEqual(rep.ndcg_at_k, 0.0)
        self.assertEqual(rep.mrr, 0.0)
        self.assertEqual(rep.max_aspect_run, 2)

    def test_batch_aggregation_separates_edge_buckets(self) -> None:
        summary = self.service.evaluate_batch(
            [
                {
                    "query_id": "Q1",
                    "k": 2,
                    "predicted": [
                        {"site_id": "S2", "aspect_bucket": "E", "terrain_type": "ridge_soaring"},
                        {"site_id": "S1", "aspect_bucket": "SE", "terrain_type": "thermal_bowl"},
                    ],
                    "relevance": {"S1": 3.0, "S2": 1.0},
                },
                {"query_id": "Q2", "k": 2, "predicted": [], "relevance": {"S1": 2.0}},
                {
                    "query_id": "Q3",
                    "k": 2,
                    "predicted": [{"site_id": "S1", "aspect_bucket": "E", "terrain_type": "ridge_soaring"}],
                    "relevance": {},
                },
                {
                    "query_id": "Q4",
                    "k": 2,
                    "predicted": [{"site_id": "S9", "aspect_bucket": "W", "terrain_type": "alpine_launch"}],
                    "relevance": {"S1": 3.0},
                },
            ]
        )
        self.assertEqual(summary.total_queries, 4)
        self.assertEqual(summary.scored_queries, 2)
        self.assertEqual(summary.empty_prediction_count, 1)
        self.assertEqual(summary.empty_relevant_count, 1)
        self.assertEqual(summary.zero_hit_count, 1)
        self.assertGreater(summary.mean_ndcg_at_k, 0.0)

    def test_invalid_k_returns_explicit_status(self) -> None:
        rep = self.service.evaluate_query({"query_id": "Q-BAD-K", "k": 0, "predicted": [], "relevance": {}})
        self.assertEqual(rep.status_code, "INVALID_K")
        ild, run = compute_intra_list_diversity([])
        self.assertEqual(ild, 0.0)
        self.assertEqual(run, 0)


if __name__ == "__main__":
    unittest.main()
