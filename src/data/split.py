"""Валидационный срез той же формы, что и тест.

Сдвигаем момент отсечения назад. Запросами становятся просмотры за `request_window`
до cutoff, метками первые сообщения за `label_window` после cutoff.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl

from candidates.rules import allowed
from common.config import Paths, SplitConfig
from data import schema
from data.batch import RequestBatch, build_batch
from data.context import DataContext

_HASH_BUCKETS = 10_000


def build_validation_requests(ctx: DataContext, cfg: SplitConfig) -> pl.DataFrame:
    """Запросы из просмотров перед cutoff, по одной строке на пару пользователь и айтем."""
    threshold = int(cfg.user_sample_rate * _HASH_BUCKETS)
    views = (
        ctx.history_since(cfg.request_window_us)
        .filter(
            (pl.col("event_type") == schema.VIEW)
            & (pl.col("user_id").hash(seed=0) % _HASH_BUCKETS < threshold)
            & pl.col("item_id").is_in(ctx.catalog.get_column("item_id").implode())
        )
        .group_by("user_id", "item_id")
        .agg(pl.col(schema.EVENT_TIME).max().alias(schema.ANCHOR_TIME))
        .collect()
    )
    return views.select(
        pl.format("r_{}_{}", "user_id", "item_id").alias("request_id"),
        "user_id",
        pl.col("item_id").alias("anchor_item_id"),
        schema.ANCHOR_TIME,
    )


def build_labels(ctx: DataContext, batch: RequestBatch, cfg: SplitConfig) -> pl.DataFrame:
    """Множество R_q из пар (rid, item_id). Единственное место, где читается история после cutoff.

    Метки проходят те же бизнес-правила, что и выдача. Кроме того, у айтема должны быть
    события до cutoff. Каталог один (на момент T), и в валидации содержит объявления,
    созданные уже после T'. В тесте таких быть не может, без фильтра около 38% меток недостижимы.
    """
    future = (
        ctx.history_all.filter(
            (pl.col("event_type") == schema.CONTACT)
            & pl.col(schema.EVENT_TIME).is_between(
                ctx.cutoff_us, ctx.cutoff_us + cfg.label_window_us, closed="left"
            )
            & pl.col("user_id").is_in(batch.users.implode())
        )
        .select("user_id", "item_id")
        .unique()
        .join(ctx.history.select("item_id").unique(), on="item_id", how="semi")
    )
    pairs = (
        batch.anchors.lazy()
        .select(schema.RID, "user_id")
        .join(future, on="user_id")
        .drop("user_id")
    )
    return allowed(pairs, ctx, batch).collect()


def validation_batch(
    paths: Paths, cfg: SplitConfig, cutoff_us: int
) -> tuple[DataContext, RequestBatch]:
    """Контекст со сдвинутым cutoff и пачка псевдо-запросов с метками.

    С only_labelled_requests остаются только запросы с метками, остальные ранкер ничему не учат.
    """
    ctx = DataContext(paths, cutoff_us)
    batch = build_batch(ctx, build_validation_requests(ctx, cfg))
    labels = build_labels(ctx, batch, cfg)
    if not cfg.only_labelled_requests:
        return ctx, replace(batch, labels=labels)
    anchors = batch.anchors.filter(
        pl.col(schema.RID).is_in(labels.get_column(schema.RID).implode())
    )
    requests = batch.requests.filter(
        pl.col("request_id").is_in(anchors.get_column("request_id").implode())
    )
    return ctx, RequestBatch(requests, anchors, batch.contacts, labels)
