"""Общий интерфейс источника кандидатов и слияние источников в одну таблицу."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence

import polars as pl

from candidates.rules import allowed
from common.frames import top_k_within
from data import schema
from data.batch import RequestBatch
from data.context import DataContext

log = logging.getLogger(__name__)


class CandidateSource(ABC):
    """Источник кандидатов.

    Наследник описывает только скоринг (`rid, item_id, score`), а базовый класс
    применяет бизнес-правила, ранжирует внутри запроса и отсекает top_k. Правила
    применяются до ранжирования, иначе недопустимые пары (якорь, уже написанные) занимали бы
    места в top_k и сдвигали ранги.
    """

    def __init__(self, name: str, top_k: int) -> None:
        self.name = name
        self.top_k = top_k

    @abstractmethod
    def scores(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        """Колонки rid, item_id и score, по одной строке на пару."""

    def generate(self, ctx: DataContext, batch: RequestBatch) -> pl.DataFrame:
        candidates = allowed(self.scores(ctx, batch), ctx, batch)
        return top_k_within(candidates, schema.RID, "score", self.top_k).collect()


def merge_candidates(
    ctx: DataContext, batch: RequestBatch, sources: Sequence[CandidateSource]
) -> pl.DataFrame:
    """Одна строка на пару (rid, item_id) с `<source>_score` и `<source>_rank` каждого
    источника (null, если источник пару не предложил)."""
    parts = []
    for source in sources:
        started = time.perf_counter()
        part = source.generate(ctx, batch)
        log.info(
            "    %-16s %9d пар, %.0f с", source.name, part.height, time.perf_counter() - started
        )
        parts.append(
            part.select(schema.RID, "item_id", "score", "rank", source=pl.lit(source.name))
        )
    aggregations = []
    for source in sources:
        mine = pl.col("source") == source.name
        aggregations += [
            pl.col("score").filter(mine).max().alias(f"{source.name}_score"),
            pl.col("rank").filter(mine).min().alias(f"{source.name}_rank"),
        ]
    return pl.concat(parts).group_by(schema.RID, "item_id").agg(aggregations)
