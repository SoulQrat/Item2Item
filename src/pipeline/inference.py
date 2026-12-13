"""Инференс. Кандидаты, затем RRF, затем CatBoost по top-N, затем top-k и answer.csv."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import polars as pl
from catboost import CatBoostRanker
from tqdm import tqdm

from candidates.base import CandidateSource, merge_candidates
from candidates.covisitation import CovisitationSource
from candidates.popular import FreshSource, PopularSource
from candidates.rules import allowed
from candidates.seeds import AnchorSeeds, RecentItemSeeds
from candidates.user_history import AnchorSessionSource, UserHistorySource
from common.config import DAY_US, Config
from common.frames import rank_within
from data import schema
from data.batch import RequestBatch, build_batch
from data.context import DataContext
from features.builders import build_feature_table
from model.catboost_ranker import load_ranker, predict
from model.rrf import ReciprocalRankFusion, keep_top_candidates, load_weights


def default_sources(cfg: Config) -> list[CandidateSource]:
    return [
        UserHistorySource(cfg.user_history),
        AnchorSessionSource(cfg.anchor_session),
        CovisitationSource("covisit_anchor", cfg.covisitation, AnchorSeeds()),
        CovisitationSource("covisit_recent", cfg.covisitation, RecentItemSeeds(cfg.recent_seeds)),
        CovisitationSource("contact_anchor", cfg.contact_covisitation, AnchorSeeds()),
        PopularSource(cfg.popular, level="location"),
        PopularSource(cfg.popular, level="region"),
        FreshSource(cfg.fresh, level="location"),
    ]


class RecommendationPipeline:
    """RRF с весами из файла. С моделью RRF отбирает top-N, а CatBoost их переранжирует."""

    def __init__(
        self, cfg: Config, weights_path: Path | None = None, model_path: Path | None = None
    ) -> None:
        self.sources = default_sources(cfg)
        self.rrf = ReciprocalRankFusion(load_weights(weights_path) if weights_path else None)
        self.model: CatBoostRanker | None = load_ranker(model_path) if model_path else None
        self.pool_k = cfg.ranking.rerank_pool_k

    @property
    def source_names(self) -> list[str]:
        return [source.name for source in self.sources]

    def build_candidates(self, ctx: DataContext, batch: RequestBatch) -> pl.DataFrame:
        return merge_candidates(ctx, batch, self.sources)

    def rank(
        self,
        ctx: DataContext,
        batch: RequestBatch,
        candidates: pl.DataFrame,
        rrf: ReciprocalRankFusion | None = None,
    ) -> pl.DataFrame:
        """(rid, item_id, score, position); `rrf` подменяет штатный (для подбора весов)."""
        scores = (rrf or self.rrf).score(candidates)
        if self.model is not None:
            top = keep_top_candidates(candidates, scores, self.pool_k)
            scores = predict(self.model, build_feature_table(ctx, batch, top))
        return scores.with_columns(rank_within(schema.RID, "score").alias("position"))

    def run(self, ctx: DataContext, batch: RequestBatch) -> tuple[pl.DataFrame, pl.DataFrame]:
        candidates = self.build_candidates(ctx, batch)
        return candidates, self.rank(ctx, batch, candidates)


def top_k(ranked: pl.DataFrame, k: int) -> dict[int, list[int]]:
    """Списки top-k айтемов по rid, в порядке убывания релевантности."""
    lists = (
        ranked.filter(pl.col("position") <= k)
        .sort(schema.RID, "position")
        .group_by(schema.RID, maintain_order=True)
        .agg("item_id")
    )
    return dict(lists.iter_rows())


def fill_to_k(ctx: DataContext, batch: RequestBatch, ranked: pl.DataFrame, k: int) -> pl.DataFrame:
    """Добивает короткие выдачи до k допустимыми объявлениями пула якоря.

    Источники видят только объявления с недавними событиями, поэтому в маленьких пулах выдача
    бывает короче k. Недостающие места занимают остальные допустимые объявления того же пула по
    убыванию числа событий за 7 дней. Полные выдачи не меняются.
    """
    counts = ranked.group_by(schema.RID).agg(pl.len().alias("filled"))
    short = batch.anchors.join(counts, on=schema.RID, how="left").with_columns(
        pl.col("filled").fill_null(0)
    )
    short = short.filter(pl.col("filled") < k)
    if short.is_empty():
        return ranked
    pool = (
        short.lazy()
        .select(schema.RID, "filled", "microcat_id", "region_id")
        .join(
            ctx.catalog.lazy().select("item_id", "microcat_id", "region_id"),
            on=["microcat_id", "region_id"],
        )
    )
    popularity = ctx.history_since(7 * DAY_US).group_by("item_id").agg(pl.len().alias("events"))
    fill = (
        allowed(pool.select(schema.RID, "filled", "item_id"), ctx, batch)
        .join(ranked.lazy().select(schema.RID, "item_id"), on=[schema.RID, "item_id"], how="anti")
        .join(popularity, on="item_id", how="left")
        .with_columns(pl.col("events").fill_null(0).cast(pl.Float64).alias("score"))
        .with_columns((pl.col("filled") + rank_within(schema.RID, "score")).alias("position"))
        .filter(pl.col("position") <= k)
        .select(ranked.columns)
        .collect()
    )
    return pl.concat([ranked, fill.cast(ranked.schema)])


def recommend(
    pipeline: RecommendationPipeline,
    ctx: DataContext,
    requests: pl.DataFrame,
    k: int,
    chunk_size: int = 50_000,
) -> dict[str, list[int]]:
    """Top-k для каждого request_id, запросы обрабатываются пачками по chunk_size.

    Выдача запроса не зависит от соседей по пачке, поэтому пачки дают тот же ответ, что и один
    проход, но большой файл запросов помещается в память. Запрос, якоря которого нет в каталоге,
    получает пустой список. Прогресс по пачкам показывает tqdm, построчный лог источников на
    это время приглушается.
    """
    answers: dict[str, list[int]] = {
        request_id: [] for request_id in requests.get_column("request_id")
    }
    source_log = logging.getLogger("candidates.base")
    level = source_log.level
    source_log.setLevel(logging.WARNING)
    try:
        for start in tqdm(range(0, requests.height, chunk_size), desc="пачки запросов"):
            batch = build_batch(ctx, requests.slice(start, chunk_size))
            _, ranked = pipeline.run(ctx, batch)
            by_rid = top_k(fill_to_k(ctx, batch, ranked, k), k)
            for request_id, rid in batch.anchors.select("request_id", schema.RID).iter_rows():
                answers[request_id] = by_rid.get(rid, [])
    finally:
        source_log.setLevel(level)
    return answers


def write_answer(path: Path, answers: dict[str, list[int]], k: int) -> int:
    """Строка на каждый запрос в порядке request_id; возвращает число выдач короче k."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "item_ids"])
        for request_id in sorted(answers):
            writer.writerow([request_id, " ".join(map(str, answers[request_id]))])
    return sum(len(items) < k for items in answers.values())
