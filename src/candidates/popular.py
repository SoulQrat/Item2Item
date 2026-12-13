"""Кандидаты из популярного и свежего в той же микрокатегории и географии."""

from __future__ import annotations

from typing import Literal

import polars as pl

from candidates.base import CandidateSource
from common.config import FreshConfig, PopularConfig
from common.frames import event_weight, top_k_within
from data import schema
from data.batch import RequestBatch
from data.context import DataContext

GeoLevel = Literal["location", "region"]


class PopularSource(CandidateSource):
    """Самые «контактные» активные айтемы в (microcat, location|region) якоря.

    Страховка для холодных якорей и пользователей без истории. В группе берётся
    top_k + 1, потому что якорь может оказаться в топе и уйти по бизнес-правилам.
    """

    def __init__(self, cfg: PopularConfig, level: GeoLevel, prefix: str = "popular") -> None:
        super().__init__(name=f"{prefix}_{level}", top_k=cfg.top_k)
        self.cfg = cfg
        self.geo = f"{level}_id"

    def item_scores(self, ctx: DataContext) -> pl.LazyFrame:
        """Глобальный скор айтема (item_id, score), дальше он режется по группе якоря."""
        return (
            ctx.history_since(self.cfg.lookback_us)
            .group_by("item_id")
            .agg(event_weight(self.cfg.weights).sum().alias("score"))
        )

    def scores(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        group = ["microcat_id", self.geo]
        item_scores = self.item_scores(ctx)
        wanted = batch.anchors.lazy().select(group).unique()
        top_per_group = top_k_within(
            item_scores.join(ctx.catalog.lazy().select("item_id", *group), on="item_id").join(
                wanted, on=group, how="semi"
            ),
            group,
            "score",
            self.top_k + 1,
        )
        return (
            batch.anchors.lazy()
            .select(schema.RID, *group)
            .join(top_per_group, on=group, how="inner")
            .select(schema.RID, "item_id", "score")
        )


class FreshSource(PopularSource):
    """Новые объявления в (microcat, location|region) якоря, по скорости набора трафика.

    Находит то, чего не видят co-visitation и популярное. Заметная доля
    меток приходится на объявления, появившиеся за последние сутки-двое и с малым числом событий.
    Скор равен взвешенной сумме событий, делённой на сглаженный возраст объявления.
    """

    def __init__(self, cfg: FreshConfig, level: GeoLevel) -> None:
        super().__init__(cfg.popular, level, prefix="fresh")
        self.fresh = cfg

    def item_scores(self, ctx: DataContext) -> pl.LazyFrame:
        born_before = ctx.cutoff_us - self.fresh.max_age_us
        old_items = (
            ctx.history.filter(pl.col(schema.EVENT_TIME) < born_before).select("item_id").unique()
        )
        age = ctx.cutoff_us - pl.col(schema.EVENT_TIME).min()
        return (
            ctx.history_since(self.fresh.max_age_us)
            .group_by("item_id")
            .agg(
                (
                    event_weight(self.fresh.weights).sum()
                    / ((age + self.fresh.smoothing_us) / self.fresh.smoothing_us)
                ).alias("score")
            )
            .join(old_items, on="item_id", how="anti")
        )
