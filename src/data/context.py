"""Доступ к данным через Polars с жёстким срезом истории по cutoff."""

from __future__ import annotations

from functools import cached_property

import polars as pl

from common.config import Paths
from data import schema


class DataContext:
    """Ленивые источники данных и момент отсечения.

    Все стадии читают историю только через `history`, отрезанную по `cutoff_us`.
    Поэтому утечка невозможна конструктивно, фичи для теста и для валидации
    считаются одним кодом, отличается только cutoff. `history_all` читает только
    data/split.py для меток.
    """

    def __init__(self, paths: Paths, cutoff_us: int) -> None:
        self.paths = paths
        self.cutoff_us = int(cutoff_us)

    @property
    def history_all(self) -> pl.LazyFrame:
        return pl.scan_parquet(self.paths.history).with_columns(
            pl.col("event_type").cast(schema.EVENT_TYPE)
        )

    @property
    def history(self) -> pl.LazyFrame:
        return self.history_all.filter(pl.col(schema.EVENT_TIME) < self.cutoff_us)

    def history_since(self, lookback_us: int) -> pl.LazyFrame:
        return self.history.filter(pl.col(schema.EVENT_TIME) >= self.cutoff_us - lookback_us)

    @cached_property
    def catalog(self) -> pl.DataFrame:
        """Каталог активных объявлений целиком в памяти, около 19 млн строк и 300 МБ."""
        return pl.read_parquet(self.paths.catalog)
