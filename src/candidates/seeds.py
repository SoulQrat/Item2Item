"""Выбор «затравочных» айтемов, от которых ищутся соседи по co-visitation.

У селектора один метод `seeds(ctx, batch)`, он возвращает (rid, seed_item_id, seed_weight).
"""

from __future__ import annotations

import polars as pl

from common.config import RecentSeedsConfig
from common.frames import rank_within
from data import schema
from data.batch import RequestBatch
from data.context import DataContext


class AnchorSeeds:
    """Затравкой служит только якорь запроса (чистый i2i)."""

    def seeds(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        return batch.anchors.lazy().select(
            schema.RID,
            pl.col("anchor_item_id").alias("seed_item_id"),
            pl.lit(1.0).alias("seed_weight"),
        )


class RecentItemSeeds:
    """Последние айтемы пользователя в той же микрокатегории и регионе; вес затухает."""

    def __init__(self, cfg: RecentSeedsConfig) -> None:
        self.cfg = cfg

    def seeds(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        history = ctx.history_since(self.cfg.lookback_us).filter(
            pl.col("user_id").is_in(batch.users.implode())
        )
        return (
            batch.anchors.lazy()
            .select(schema.RID, "user_id", "microcat_id", "region_id")
            .join(history, on=["user_id", "microcat_id", "region_id"], how="inner")
            .group_by(schema.RID, "item_id")
            .agg(pl.col(schema.EVENT_TIME).max().alias("last_ts"))
            .filter(rank_within(schema.RID, "last_ts") <= self.cfg.max_seeds)
            .select(
                schema.RID,
                pl.col("item_id").alias("seed_item_id"),
                ((pl.col("last_ts") - ctx.cutoff_us) / self.cfg.decay_us)
                .exp()
                .alias("seed_weight"),
            )
        )
