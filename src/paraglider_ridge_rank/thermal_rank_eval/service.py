from __future__ import annotations

import math
from typing import Any, Sequence

from .contracts import BatchEvalSummary, EvalQueryInput, QueryEvalReport


def compute_dcg(relevances: Sequence[float]) -> float:
    """Discounted Cumulative Gain using base-2 logarithmic discount."""
    total = 0.0
    for idx, rel in enumerate(relevances, 1):
        gain = (2.0 ** max(0.0, float(rel))) - 1.0
        total += gain / math.log2(idx + 1.0)
    return total


def compute_intra_list_diversity(items: Sequence[dict[str, Any]]) -> tuple[float, int]:
    """Compute pairwise aspect+terrain dissimilarity [0, 1] and max consecutive aspect run."""
    n = len(items)
    if n == 0:
        return 0.0, 0
    aspects = [str(item.get("aspect_bucket", "UNK")) for item in items]
    max_run = 1
    cur_run = 1
    for prev, nxt in zip(aspects, aspects[1:]):
        if nxt == prev:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1

    if n == 1:
        return 0.0, max_run

    pair_dissim_sum = 0.0
    pair_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_i = str(items[i].get("aspect_bucket", ""))
            a_j = str(items[j].get("aspect_bucket", ""))
            t_i = str(items[i].get("terrain_type", ""))
            t_j = str(items[j].get("terrain_type", ""))
            aspect_diff = 1.0 if a_i != a_j else 0.0
            terrain_diff = 1.0 if t_i != t_j else 0.0
            pair_dissim_sum += 0.6 * aspect_diff + 0.4 * terrain_diff
            pair_count += 1
    ild = pair_dissim_sum / pair_count if pair_count > 0 else 0.0
    return round(ild, 8), max_run


class ThermalRankEvalService:
    """Offline NDCG@k, MRR, and intra-list diversity evaluator with empty-set guards."""

    def evaluate_query(self, item: EvalQueryInput | dict[str, Any]) -> QueryEvalReport:
        if isinstance(item, dict):
            query_id = str(item.get("query_id", "Q-UNKNOWN"))
            k = int(item.get("k", 5))
            predicted = tuple(item.get("predicted", ()))
            relevance = {str(key): float(val) for key, val in dict(item.get("relevance", {})).items()}
        else:
            query_id = item.query_id
            k = item.k
            predicted = item.predicted
            relevance = item.relevance

        if k <= 0:
            return QueryEvalReport(
                query_id=query_id,
                k=k,
                ndcg_at_k=0.0,
                mrr=0.0,
                intra_list_diversity=0.0,
                max_aspect_run=0,
                hit_count=0,
                status_code="INVALID_K",
                reason_codes=("INVALID_K",),
            )

        top_pred = list(predicted[:k])
        positive_rel = {sid: score for sid, score in relevance.items() if score > 0.0}

        if not top_pred and not positive_rel:
            return QueryEvalReport(
                query_id=query_id,
                k=k,
                ndcg_at_k=0.0,
                mrr=0.0,
                intra_list_diversity=0.0,
                max_aspect_run=0,
                hit_count=0,
                status_code="EMPTY_PREDICTIONS_AND_RELEVANT",
                reason_codes=("EMPTY_PREDICTIONS", "EMPTY_RELEVANT_SET"),
            )
        if not top_pred:
            return QueryEvalReport(
                query_id=query_id,
                k=k,
                ndcg_at_k=0.0,
                mrr=0.0,
                intra_list_diversity=0.0,
                max_aspect_run=0,
                hit_count=0,
                status_code="EMPTY_PREDICTIONS",
                reason_codes=("EMPTY_PREDICTIONS",),
            )

        ild, max_run = compute_intra_list_diversity(top_pred)
        if not positive_rel:
            return QueryEvalReport(
                query_id=query_id,
                k=k,
                ndcg_at_k=0.0,
                mrr=0.0,
                intra_list_diversity=ild,
                max_aspect_run=max_run,
                hit_count=0,
                status_code="EMPTY_RELEVANT_SET",
                reason_codes=("EMPTY_RELEVANT_SET",),
            )

        pred_rels = [positive_rel.get(str(entry.get("site_id", "")), 0.0) for entry in top_pred]
        ideal_rels = sorted(positive_rel.values(), reverse=True)[:k]
        dcg = compute_dcg(pred_rels)
        idcg = compute_dcg(ideal_rels)
        ndcg = round(dcg / idcg, 8) if idcg > 0.0 else 0.0

        mrr = 0.0
        for rank_idx, rel in enumerate(pred_rels, 1):
            if rel > 0.0:
                mrr = round(1.0 / rank_idx, 8)
                break

        hits = sum(1 for rel in pred_rels if rel > 0.0)
        status = "ZERO_HIT_BUCKET" if hits == 0 else "OK"
        reasons = ("ZERO_HIT_BUCKET",) if hits == 0 else ("OK",)

        return QueryEvalReport(
            query_id=query_id,
            k=k,
            ndcg_at_k=ndcg,
            mrr=mrr,
            intra_list_diversity=ild,
            max_aspect_run=max_run,
            hit_count=hits,
            status_code=status,
            reason_codes=reasons,
        )

    def evaluate_batch(self, queries: Sequence[EvalQueryInput | dict[str, Any]]) -> BatchEvalSummary:
        if not queries:
            return BatchEvalSummary(
                total_queries=0,
                scored_queries=0,
                empty_prediction_count=0,
                empty_relevant_count=0,
                zero_hit_count=0,
                mean_ndcg_at_k=0.0,
                mean_mrr=0.0,
                mean_ild=0.0,
                worst_aspect_run=0,
                query_reports=(),
            )

        reports = [self.evaluate_query(q) for q in queries]
        empty_pred = sum(1 for r in reports if "EMPTY_PREDICTIONS" in r.reason_codes)
        empty_rel = sum(1 for r in reports if "EMPTY_RELEVANT_SET" in r.reason_codes)
        zero_hit = sum(1 for r in reports if r.status_code == "ZERO_HIT_BUCKET")
        scored = [r for r in reports if r.status_code in {"OK", "ZERO_HIT_BUCKET"}]

        if scored:
            mean_ndcg = round(sum(r.ndcg_at_k for r in scored) / len(scored), 8)
            mean_mrr = round(sum(r.mrr for r in scored) / len(scored), 8)
            mean_ild = round(sum(r.intra_list_diversity for r in scored) / len(scored), 8)
        else:
            mean_ndcg = 0.0
            mean_mrr = 0.0
            mean_ild = 0.0
        worst_run = max((r.max_aspect_run for r in reports), default=0)

        return BatchEvalSummary(
            total_queries=len(reports),
            scored_queries=len(scored),
            empty_prediction_count=empty_pred,
            empty_relevant_count=empty_rel,
            zero_hit_count=zero_hit,
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_ild=mean_ild,
            worst_aspect_run=worst_run,
            query_reports=tuple(reports),
        )
