"""Кандидаты по совместным взаимодействиям (co-visitation)."""

from __future__ import annotations

import polars as pl

from candidates.base import CandidateSource
from candidates.seeds import AnchorSeeds, RecentItemSeeds
from common.config import CovisitationConfig
from common.frames import event_weight, positive_events, top_k_within
from data import schema
from data.batch import RequestBatch
from data.context import DataContext

_POOL = ["user_id", "microcat_id", "region_id"]


class CovisitationSource(CandidateSource):
    """Соседи затравочных айтемов по действиям тех же пользователей рядом по времени.

    Для пары (seed, target) суммируем по пользователям вес события над target,
    затухающий с разницей во времени. Считаем только для нужных затравок, только по
    пользователям, которые эти затравки трогали, и только внутри одной микрокатегории
    и региона, потому что пары из чужих пулов в выдачу всё равно не попадут. Скор
    кандидата равен сумме по затравкам произведения seed_weight на сходство.

    Разные `target_weights` дают разные источники, например «смотрели вместе» и
    «посмотрел seed, потом написал по target».
    """

    def __init__(
        self, name: str, cfg: CovisitationConfig, seeds: AnchorSeeds | RecentItemSeeds
    ) -> None:
        super().__init__(name=name, top_k=cfg.top_k)
        self.cfg = cfg
        self.seeds = seeds

    def scores(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        cfg = self.cfg
        seeds = self.seeds.seeds(ctx, batch).collect()
        seed_items = seeds.get_column("seed_item_id").unique().implode()
        history = ctx.history_since(cfg.lookback_us)
        seed_users = history.filter(pl.col("item_id").is_in(seed_items)).select("user_id").unique()
        events = (
            history.join(seed_users, on="user_id", how="semi")
            .group_by(*_POOL, "item_id", "event_type")
            .agg(pl.col(schema.EVENT_TIME).max().alias("ts"))
            .collect()
            .lazy()
        )
        source = (
            events.filter(pl.col("item_id").is_in(seed_items))
            .select(*_POOL, pl.col("item_id").alias("seed_item_id"), pl.col("ts").alias("seed_ts"))
            .unique()
        )
        targets = events.filter(pl.col("event_type").is_in(positive_events(cfg.target_weights)))
        dt = (pl.col("ts") - pl.col("seed_ts")).abs()
        neighbours = top_k_within(
            source.join(targets, on=_POOL, how="inner")
            .filter((pl.col("item_id") != pl.col("seed_item_id")) & (dt <= cfg.pair_window_us))
            .group_by("seed_item_id", "item_id")
            .agg(
                (event_weight(cfg.target_weights) * (-dt / cfg.pair_decay_us).exp())
                .sum()
                .alias("similarity")
            ),
            "seed_item_id",
            "similarity",
            cfg.neighbours_per_seed,
        )
        return (
            seeds.lazy()
            .join(neighbours, on="seed_item_id", how="inner")
            .group_by(schema.RID, "item_id")
            .agg((pl.col("seed_weight") * pl.col("similarity")).sum().alias("score"))
        )
