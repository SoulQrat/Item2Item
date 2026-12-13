"""CatBoost (YetiRank) переранжирует top-N кандидатов RRF."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl
from catboost import CatBoostRanker, Pool

from data import schema
from data.batch import RequestBatch

KEY_COLUMNS = [schema.RID, "item_id"]
LABEL = "label"
CATEGORICAL = ["anchor_microcat"]
RRF_ONLY_FEATURES = ("fresh_location_score", "fresh_location_rank")

PARAMS: dict[str, Any] = {
    "loss_function": "YetiRank",
    "eval_metric": "NDCG:top=10",
    "iterations": 3000,
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 10,
    "early_stopping_rounds": 200,
    "metric_period": 50,
    "verbose": 50,
}


def add_labels(frame: pl.DataFrame, batch: RequestBatch) -> pl.DataFrame:
    """Бинарная метка из `batch.labels`; запросы без единого позитива выкидываются."""
    assert batch.labels is not None
    positives = batch.labels.select(KEY_COLUMNS).with_columns(pl.lit(1, pl.Int8).alias(LABEL))
    return (
        frame.join(positives, on=KEY_COLUMNS, how="left")
        .with_columns(pl.col(LABEL).fill_null(0))
        .filter(pl.col(LABEL).max().over(schema.RID) > 0)
    )


def make_pool(frame: pl.DataFrame, columns: Sequence[str]) -> Pool:
    """Pool CatBoost с признаками во float32 (вдвое меньше памяти) и группами по rid."""
    numeric = [c for c in columns if c not in CATEGORICAL]
    data = frame.select(columns).with_columns(pl.col(numeric).cast(pl.Float32)).to_pandas()
    for column in CATEGORICAL:
        data[column] = data[column].astype("int64")
    return Pool(
        data=data,
        label=frame.get_column(LABEL).to_numpy() if LABEL in frame.columns else None,
        group_id=frame.get_column(schema.RID).to_numpy(),
        cat_features=CATEGORICAL,
    )


def train_ranker(
    train: pl.DataFrame, valid: pl.DataFrame, params: dict[str, Any] | None = None
) -> CatBoostRanker:
    """Обучение с ранней остановкой по NDCG@10 на `valid`.

    Признаки источника fresh_location в модель не идут, он участвует только в RRF, как в
    сданной ranker.cbm с 46 признаками.
    """
    excluded = (*KEY_COLUMNS, LABEL, *RRF_ONLY_FEATURES)
    columns = [c for c in train.columns if c not in excluded]
    model = CatBoostRanker(**{**PARAMS, **(params or {})})
    model.fit(make_pool(train, columns), eval_set=make_pool(valid, columns))
    return model


def load_ranker(path) -> CatBoostRanker:
    model = CatBoostRanker()
    model.load_model(str(path))
    return model


def predict(model: CatBoostRanker, features: pl.DataFrame) -> pl.DataFrame:
    """(rid, item_id, score); из таблицы фич берутся только признаки модели."""
    scores = model.predict(make_pool(features, model.feature_names_))
    return features.select(KEY_COLUMNS).with_columns(pl.Series("score", scores))
