"""Пачка запросов для стадий пайплайна."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from data import schema
from data.context import DataContext


@dataclass(frozen=True)
class RequestBatch:
    """Всё, что о запросах нужно стадиям.

    В requests лежат исходные запросы (request_id, user_id, anchor_item_id,
    anchor_view_offset_us), в anchors те же запросы с атрибутами якоря из каталога и
    внутренним rid. В contacts хранятся пары (user_id, item_id), по которым пользователь
    уже писал до cutoff, а в labels пары (rid, item_id) для валидационных срезов, иначе None.
    """

    requests: pl.DataFrame
    anchors: pl.DataFrame
    contacts: pl.DataFrame
    labels: pl.DataFrame | None = None

    @property
    def users(self) -> pl.Series:
        return self.anchors.get_column("user_id").unique()


def build_batch(ctx: DataContext, requests: pl.DataFrame) -> RequestBatch:
    anchors = (
        requests.join(
            ctx.catalog.select("item_id", "microcat_id", "region_id", "location_id"),
            left_on="anchor_item_id",
            right_on="item_id",
        )
        .rename({schema.ANCHOR_TIME: "anchor_ts"})
        .sort("request_id")
        .with_row_index(schema.RID)
    )
    contacts = (
        ctx.history.filter(
            (pl.col("event_type") == schema.CONTACT)
            & pl.col("user_id").is_in(anchors.get_column("user_id").unique().implode())
        )
        .select("user_id", "item_id")
        .unique()
        .collect()
    )
    return RequestBatch(requests, anchors, contacts)
