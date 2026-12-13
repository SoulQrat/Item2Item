"""Бизнес-правила выдачи из условия задачи."""

from __future__ import annotations

import polars as pl

from data import schema
from data.batch import RequestBatch
from data.context import DataContext


def allowed(candidates: pl.LazyFrame, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
    """Оставляет только допустимые пары (rid, item_id), остальные колонки не трогает.

    Объявление должно быть активно (есть в каталоге), из той же микрокатегории и того же
    региона, что якорь, не быть самим якорем, и пользователь ещё не писал по нему продавцу.
    """
    columns = candidates.collect_schema().names()
    anchors = batch.anchors.lazy().select(
        schema.RID,
        "user_id",
        "anchor_item_id",
        pl.col("microcat_id").alias("anchor_microcat"),
        pl.col("region_id").alias("anchor_region"),
    )
    catalog = ctx.catalog.lazy().select("item_id", "microcat_id", "region_id")
    return (
        candidates.join(anchors, on=schema.RID, how="inner")
        .join(catalog, on="item_id", how="inner")
        .filter(
            (pl.col("microcat_id") == pl.col("anchor_microcat"))
            & (pl.col("region_id") == pl.col("anchor_region"))
            & (pl.col("item_id") != pl.col("anchor_item_id"))
        )
        .join(batch.contacts.lazy(), on=["user_id", "item_id"], how="anti")
        .select(columns)
    )
