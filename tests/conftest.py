"""Крошечный синтетический мир, в котором ответ известен заранее.

В пуле (microcat=1, region=1) айтемы с 1 по 4 активны, 7 неактивен.
Айтем 5 из другой микрокатегории, 6 из другого региона.

События EVENTS заданы кортежами (user, item, event, time_us). У пользователя 10 якорь 1, он
раньше смотрел 2, когда-то писал по 3, смотрел неактивный 7. Пользователь 20 после
просмотра 1 написал по 4, это сигнал co-visitation от 1 к 4.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from common.config import HOUR_US, Paths

DAY = 24 * HOUR_US

CATALOG = pd.DataFrame(
    {
        "item_id": [1, 2, 3, 4, 5, 6],
        "microcat_id": [1, 1, 1, 1, 2, 1],
        "location_id": [11, 11, 12, 11, 11, 21],
        "region_id": [1, 1, 1, 1, 1, 2],
    }
)

EVENTS = [
    (10, 1, "view", -2 * HOUR_US),
    (10, 2, "view", -3 * HOUR_US),
    (10, 3, "first_text_message", -5 * DAY),
    (10, 7, "view", -4 * HOUR_US),
    (10, 5, "view", -4 * HOUR_US),
    (20, 1, "view", -10 * HOUR_US),
    (20, 4, "view", -10 * HOUR_US + 600_000_000),
    (20, 4, "first_text_message", -9 * HOUR_US),
    (20, 6, "view", -10 * HOUR_US),
]
ATTRS = {
    1: (1, 11, 1),
    2: (1, 11, 1),
    3: (1, 12, 1),
    4: (1, 11, 1),
    5: (2, 11, 1),
    6: (1, 21, 2),
    7: (1, 11, 1),
}


def history_frame(events: list[tuple[int, int, str, int]]) -> pd.DataFrame:
    rows = [(u, i, e, t, *ATTRS[i]) for u, i, e, t in events]
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
            "microcat_id",
            "location_id",
            "region_id",
        ],
    )


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    pl.from_pandas(frame).with_columns(
        pl.col(pl.Int64).exclude("event_time_offset_us", "anchor_view_offset_us").cast(pl.Int32)
    ).write_parquet(path)


@pytest.fixture
def make_paths(tmp_path: Path):
    def _make(events: list[tuple[int, int, str, int]] = EVENTS) -> Paths:
        data = tmp_path / "data"
        data.mkdir(exist_ok=True)
        write_parquet(CATALOG, data / "catalog.parquet")
        write_parquet(history_frame(events), data / "history.parquet")
        requests = pd.DataFrame(
            {
                "request_id": ["r_10_1"],
                "user_id": [10],
                "anchor_item_id": [1],
                "anchor_view_offset_us": [-2 * HOUR_US],
            }
        )
        write_parquet(requests, data / "requests.parquet")
        return Paths(data_dir=data, models_dir=tmp_path / "models")

    return _make
