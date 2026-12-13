"""Обучающие срезы ранкера. Кандидаты, затем top-N по RRF, затем фичи и метки.

Срез это валидационная пачка с cutoff, сдвинутым на shift часов назад от T. Сдвиги кратны
суткам, чтобы время суток совпадало с тестом. Каждый срез сохраняется в parquet, готовые
срезы при повторном запуске читаются с диска. Обучение идёт на четырёх срезах
(TRAIN_SHIFTS), ранняя остановка на срезе за 48 ч до T, а оценка на срезе за 24 ч в обучении
не участвует.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import polars as pl

from common.config import HOUR_US, TEST_CUTOFF_US, Config
from data import schema
from data.split import validation_batch
from features.builders import build_feature_table
from model.catboost_ranker import add_labels
from model.rrf import keep_top_candidates
from pipeline.inference import RecommendationPipeline

log = logging.getLogger(__name__)

TRAIN_SHIFTS = (72, 96, 120, 144)
EARLY_STOP_SHIFT = 48


def training_config(cfg: Config) -> Config:
    """Для обучения берутся все пользователи и только запросы с метками."""
    return replace(cfg, split=replace(cfg.split, user_sample_rate=1.0, only_labelled_requests=True))


def build_slice(cfg: Config, shift_hours: int, weights: Path) -> pl.DataFrame:
    """Фичи и метки top-N кандидатов одного среза с cutoff за shift_hours часов до T."""
    log.info("срез за %d ч до T", shift_hours)
    ctx, batch = validation_batch(cfg.paths, cfg.split, TEST_CUTOFF_US - shift_hours * HOUR_US)
    pipeline = RecommendationPipeline(cfg, weights)
    candidates = pipeline.build_candidates(ctx, batch)
    top = keep_top_candidates(candidates, pipeline.rrf.score(candidates), cfg.ranking.rerank_pool_k)
    frame = add_labels(build_feature_table(ctx, batch, top), batch)
    log.info(
        "  групп %d, строк %d, позитивов %d",
        frame.get_column(schema.RID).n_unique(),
        frame.height,
        frame.get_column("label").sum(),
    )
    return frame


def load_or_build_slice(
    cfg: Config, shift_hours: int, weights: Path, frames_dir: Path
) -> pl.DataFrame:
    path = frames_dir / f"shift{shift_hours}.parquet"
    if path.exists():
        log.info("срез за %d ч до T уже готов, %s", shift_hours, path)
        return pl.read_parquet(path)
    frame = build_slice(cfg, shift_hours, weights)
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return frame


def load_training_data(
    cfg: Config, weights: Path, frames_dir: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Таблицы для обучения и ранней остановки. rid уникален только внутри среза, поэтому к нему
    прибавляется номер среза, умноженный на миллиард, чтобы группы срезов не слиплись."""
    frames = [
        load_or_build_slice(cfg, shift, weights, frames_dir).with_columns(
            pl.col(schema.RID).cast(pl.Int64) + no * 10**9
        )
        for no, shift in enumerate((*TRAIN_SHIFTS, EARLY_STOP_SHIFT))
    ]
    return pl.concat(frames[:-1], how="diagonal_relaxed"), frames[-1]
