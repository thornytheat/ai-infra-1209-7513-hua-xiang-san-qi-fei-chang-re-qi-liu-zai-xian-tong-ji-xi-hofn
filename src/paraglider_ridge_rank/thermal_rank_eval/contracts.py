from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalQueryInput:
    """Single query benchmark entry for offline ranking and diversity evaluation."""

    query_id: str
    k: int
    predicted: tuple[dict[str, Any], ...]
    relevance: dict[str, float]


@dataclass(frozen=True)
class QueryEvalReport:
    """Per-query offline NDCG@k, MRR, ILD, and empty-set status report."""

    query_id: str
    k: int
    ndcg_at_k: float
    mrr: float
    intra_list_diversity: float
    max_aspect_run: int
    hit_count: int
    status_code: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "k": self.k,
            "ndcg_at_k": self.ndcg_at_k,
            "mrr": self.mrr,
            "intra_list_diversity": self.intra_list_diversity,
            "max_aspect_run": self.max_aspect_run,
            "hit_count": self.hit_count,
            "status_code": self.status_code,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class BatchEvalSummary:
    """Aggregated evaluation summary with explicit edge-bucket counts."""

    total_queries: int
    scored_queries: int
    empty_prediction_count: int
    empty_relevant_count: int
    zero_hit_count: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_ild: float
    worst_aspect_run: int
    query_reports: tuple[QueryEvalReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "scored_queries": self.scored_queries,
            "empty_prediction_count": self.empty_prediction_count,
            "empty_relevant_count": self.empty_relevant_count,
            "zero_hit_count": self.zero_hit_count,
            "mean_ndcg_at_k": self.mean_ndcg_at_k,
            "mean_mrr": self.mean_mrr,
            "mean_ild": self.mean_ild,
            "worst_aspect_run": self.worst_aspect_run,
            "query_reports": [r.to_dict() for r in self.query_reports],
        }
