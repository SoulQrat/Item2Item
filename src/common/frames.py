"""Общие операции над фреймами."""

from __future__ import annotations

import polars as pl

from common.config import EventWeights


def event_weight(weights: EventWeights, column: str = "event_type") -> pl.Expr:
    """Вес события по его типу."""
    expr = pl.lit(0.0)
    for event, weight in weights.as_dict().items():
        expr = pl.when(pl.col(column) == event).then(pl.lit(float(weight))).otherwise(expr)
    return expr


def positive_events(weights: EventWeights) -> list[str]:
    return [event for event, weight in weights.as_dict().items() if weight > 0]


def rank_within(group: str | list[str], score: str, tie: str = "item_id") -> pl.Expr:
    """Место строки в группе по убыванию score (при равенстве по возрастанию tie).

    Ранг считается по значениям, а не по порядку строк, потому что потоковый
    движок Polars порядок не гарантирует. Скор округляется, так как суммы float
    в параллельном group_by складываются в разном порядке и отличаются в последних
    знаках, а это меняло бы порядок «равных» кандидатов от запуска к запуску.
    """
    key = pl.struct(pl.col(score).round(9), (-pl.col(tie).cast(pl.Int64)).alias("_tie"))
    groups = [group] if isinstance(group, str) else group
    return key.rank("ordinal", descending=True).over(groups).cast(pl.UInt32)


def top_k_within(
    frame: pl.LazyFrame, group: str | list[str], score: str, k: int, rank_name: str = "rank"
) -> pl.LazyFrame:
    """Top-k строк внутри группы по убыванию score с колонкой ранга `rank_name`."""
    return frame.with_columns(rank_within(group, score).alias(rank_name)).filter(
        pl.col(rank_name) <= k
    )
