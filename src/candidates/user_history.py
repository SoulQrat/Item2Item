"""Кандидаты из собственной истории пользователя."""

from __future__ import annotations

import polars as pl

from candidates.base import CandidateSource
from common.config import AnchorSessionConfig, UserHistoryConfig
from common.frames import event_weight
from data import schema
from data.batch import RequestBatch
from data.context import DataContext

_POOL = ["user_id", "microcat_id", "region_id"]


def _user_events_in_pool(ctx: DataContext, batch: RequestBatch, lookback_us: int) -> pl.LazyFrame:
    """События пользователей запросов в той же (microcat, region), что и якорь."""
    history = ctx.history_since(lookback_us).filter(pl.col("user_id").is_in(batch.users.implode()))
    return (
        batch.anchors.lazy()
        .select(schema.RID, "anchor_ts", *_POOL)
        .join(history, on=_POOL, how="inner")
    )


class UserHistorySource(CandidateSource):
    """Айтемы, с которыми пользователь уже взаимодействовал в той же микрокатегории и регионе.

    Условие разрешает рекомендовать просмотренное, если по нему ещё не писали
    (отсечение написанных делают бизнес-правила). Скор равен взвешенной по типу
    события сумме с экспоненциальным затуханием по давности.
    """

    def __init__(self, cfg: UserHistoryConfig) -> None:
        super().__init__("user_history", cfg.top_k)
        self.cfg = cfg

    def scores(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        decay = ((pl.col(schema.EVENT_TIME) - ctx.cutoff_us) / self.cfg.decay_us).exp()
        return (
            _user_events_in_pool(ctx, batch, self.cfg.lookback_us)
            .group_by(schema.RID, "item_id")
            .agg((event_weight(self.cfg.weights) * decay).sum().alias("score"))
        )


class AnchorSessionSource(CandidateSource):
    """Айтемы, которые пользователь трогал в пределах window до или после якоря.

    Гипотеза в том, что в одной «сессии поиска» пользователь сравнивает несколько объявлений и
    пишет по одному из них. Затухание считается по расстоянию до якоря, а не до cutoff, поэтому
    источник ранжирует иначе, чем UserHistorySource. История читается с момента
    «самый ранний якорь минус window», чтобы окно каждого якоря попало целиком.
    """

    def __init__(self, cfg: AnchorSessionConfig) -> None:
        super().__init__("anchor_session", cfg.top_k)
        self.cfg = cfg

    def scores(self, ctx: DataContext, batch: RequestBatch) -> pl.LazyFrame:
        distance = (pl.col(schema.EVENT_TIME) - pl.col("anchor_ts")).abs()
        lookback = ctx.cutoff_us - int(batch.anchors.get_column("anchor_ts").min() or 0)
        return (
            _user_events_in_pool(ctx, batch, lookback + self.cfg.window_us)
            .filter(distance <= self.cfg.window_us)
            .group_by(schema.RID, "item_id")
            .agg(
                (event_weight(self.cfg.weights) * (-distance / self.cfg.decay_us).exp())
                .sum()
                .alias("score")
            )
        )
