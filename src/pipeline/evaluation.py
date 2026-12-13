"""Офлайн-оценка. NDCG@k и Recall@k по определениям задачи и полнота кандидатогенерации."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from data import schema
from data.batch import RequestBatch
from pipeline.inference import top_k


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    return len(set(recommended[:k]) & relevant) / len(relevant) if relevant else 0.0


@dataclass(frozen=True)
class EvaluationReport:
    ndcg: float
    recall: float
    n_scored: int
    n_requests: int

    def __str__(self) -> str:
        return (
            f"NDCG={self.ndcg:.5f} Recall={self.recall:.5f} "
            f"(запросов с метками {self.n_scored} из {self.n_requests})"
        )


def evaluate_ranked(batch: RequestBatch, ranked: pl.DataFrame, k: int) -> EvaluationReport:
    """Среднее по запросам с непустым R_q (для остальных IDCG = 0)."""
    assert batch.labels is not None
    labels = {
        rid: set(items)
        for rid, items in batch.labels.group_by(schema.RID).agg("item_id").iter_rows()
    }
    predictions = top_k(ranked, k)
    rids = batch.anchors.get_column(schema.RID).to_list()
    scored = [rid for rid in rids if labels.get(rid)]
    if not scored:
        return EvaluationReport(0.0, 0.0, 0, len(rids))
    ndcg = sum(ndcg_at_k(predictions.get(rid, []), labels[rid], k) for rid in scored)
    recall = sum(recall_at_k(predictions.get(rid, []), labels[rid], k) for rid in scored)
    return EvaluationReport(ndcg / len(scored), recall / len(scored), len(scored), len(rids))


def source_recall(
    batch: RequestBatch, candidates: pl.DataFrame, sources: Sequence[str]
) -> dict[str, float]:
    """Доля меток, найденных каждым источником и их объединением (среднее по запросам)."""
    assert batch.labels is not None
    found = candidates.select(schema.RID, "item_id", *(f"{s}_rank" for s in sources), union=True)
    per_request = (
        batch.labels.join(found, on=[schema.RID, "item_id"], how="left")
        .group_by(schema.RID)
        .agg(
            pl.len().alias("n_labels"),
            *(pl.col(f"{s}_rank").is_not_null().sum().alias(s) for s in sources),
            pl.col("union").is_not_null().sum(),
        )
    )
    names = [*sources, "union"]
    row = per_request.select((pl.col(n) / pl.col("n_labels")).mean() for n in names).row(0)
    return dict(zip(names, row, strict=True))
