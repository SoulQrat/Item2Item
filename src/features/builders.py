"""Признаки ранкера, все считаются только по истории до cutoff."""

from __future__ import annotations

import polars as pl

from common.config import DAY_US, HOUR_US
from data import schema
from data.batch import RequestBatch
from data.context import DataContext

_EVENTS = (schema.VIEW, schema.FAVORITE, schema.CONTACT)


def _window_counts(prefix: str, windows: dict[str, int], cutoff_us: int) -> list[pl.Expr]:
    """Число событий каждого типа в каждом окне."""
    return [
        ((pl.col("event_type") == event) & (pl.col(schema.EVENT_TIME) >= cutoff_us - span))
        .sum()
        .alias(f"{prefix}_{event}_{label}")
        for label, span in windows.items()
        for event in _EVENTS
    ]


def item_features(ctx: DataContext, batch: RequestBatch, candidates: pl.DataFrame):
    """По item_id. Популярность кандидата, события за 1 ч, 24 ч и 7 д и конверсия."""
    windows = {"1h": HOUR_US, "24h": DAY_US, "7d": 7 * DAY_US}
    contacts = (pl.col("event_type") == schema.CONTACT).sum()
    views = (pl.col("event_type") == schema.VIEW).sum()
    return (
        ctx.history_since(7 * DAY_US)
        .filter(pl.col("item_id").is_in(candidates.get_column("item_id").unique().implode()))
        .group_by("item_id")
        .agg(
            *_window_counts("item", windows, ctx.cutoff_us),
            pl.col("user_id").n_unique().alias("item_users_7d"),
            ((contacts + 1.0) / (views + 20.0)).alias("item_contact_rate_7d"),
            (ctx.cutoff_us - pl.col(schema.EVENT_TIME).min()).alias("item_age_us"),
        )
    )


def pair_features(ctx: DataContext, batch: RequestBatch, candidates: pl.DataFrame):
    """По (rid, item_id). Отношение пользователя и якоря к кандидату."""
    user_item = (
        ctx.history.filter(pl.col("user_id").is_in(batch.users.implode()))
        .group_by("user_id", "item_id")
        .agg(
            (pl.col("event_type") == schema.VIEW).sum().alias("user_item_views"),
            (pl.col("event_type") == schema.FAVORITE).sum().alias("user_item_favorites"),
            (ctx.cutoff_us - pl.col(schema.EVENT_TIME).max()).alias("user_item_last_seen_us"),
        )
    )
    anchors = batch.anchors.lazy().select(
        schema.RID, "user_id", "anchor_ts", pl.col("location_id").alias("anchor_location")
    )
    return (
        candidates.lazy()
        .select(schema.RID, "item_id")
        .join(anchors, on=schema.RID)
        .join(ctx.catalog.lazy().select("item_id", "location_id"), on="item_id")
        .join(user_item, on=["user_id", "item_id"], how="left")
        .select(
            schema.RID,
            "item_id",
            pl.col("user_item_views").fill_null(0),
            pl.col("user_item_favorites").fill_null(0),
            "user_item_last_seen_us",
            (pl.col("location_id") == pl.col("anchor_location"))
            .cast(pl.Int8)
            .alias("same_location"),
            (pl.col("user_item_last_seen_us") - (ctx.cutoff_us - pl.col("anchor_ts"))).alias(
                "seen_relative_to_anchor_us"
            ),
        )
    )


def request_features(ctx: DataContext, batch: RequestBatch, candidates: pl.DataFrame):
    """По rid. Активность пользователя и свойства якоря."""
    windows = {"24h": DAY_US, "7d": 7 * DAY_US, "28d": 28 * DAY_US}
    users = batch.users.implode()
    user_stats = (
        ctx.history.filter(pl.col("user_id").is_in(users))
        .group_by("user_id")
        .agg(_window_counts("user", windows, ctx.cutoff_us))
    )
    pool = ["user_id", "microcat_id", "region_id"]
    user_pool = (
        batch.anchors.lazy()
        .select(schema.RID, *pool)
        .join(ctx.history_since(7 * DAY_US).filter(pl.col("user_id").is_in(users)), on=pool)
        .group_by(schema.RID)
        .agg(
            pl.len().alias("user_pool_events_7d"),
            pl.col("item_id").n_unique().alias("user_pool_items_7d"),
        )
    )
    return (
        batch.anchors.lazy()
        .select(
            schema.RID,
            "user_id",
            pl.col("microcat_id").alias("anchor_microcat"),
            (ctx.cutoff_us - pl.col("anchor_ts")).alias("anchor_age_us"),
        )
        .join(user_stats, on="user_id", how="left")
        .join(user_pool, on=schema.RID, how="left")
        .drop("user_id")
    )


BUILDERS = [
    (item_features, ["item_id"]),
    (pair_features, [schema.RID, "item_id"]),
    (request_features, [schema.RID]),
]


def build_feature_table(
    ctx: DataContext, batch: RequestBatch, candidates: pl.DataFrame
) -> pl.DataFrame:
    """Кандидаты с присоединёнными через LEFT JOIN построителями из BUILDERS.

    Таблица отсортирована по rid, потому что CatBoost требует, чтобы группы шли подряд.
    """
    table = candidates.lazy()
    for build, key in BUILDERS:
        table = table.join(build(ctx, batch, candidates).collect().lazy(), on=key, how="left")
    return table.collect().sort(schema.RID)
