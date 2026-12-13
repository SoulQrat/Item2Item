"""Взвешенное слияние рангов источников (RRF) и подбор весов."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import polars as pl

from common.frames import top_k_within
from data import schema

log = logging.getLogger(__name__)

WEIGHT_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


class ReciprocalRankFusion:
    """Скор пары равен сумме по источникам веса источника, делённого на (c + ранг пары в нём).

    Источник, не предложивший пару, даёт 0.

    Ранги, а не сырые скоры, потому что шкалы источников несравнимы. Без весов все
    источники равны (1.0); с весами источник, которого в них нет, получает 0.
    """

    def __init__(self, weights: Mapping[str, float] | None = None, c: float = 10.0) -> None:
        self.weights = dict(weights or {})
        self.default_weight = 1.0 if weights is None else 0.0
        self.c = c

    def score(self, candidates: pl.DataFrame) -> pl.DataFrame:
        """(rid, item_id, score) по колонкам `<source>_rank` таблицы кандидатов."""
        sources = [c.removesuffix("_rank") for c in candidates.columns if c.endswith("_rank")]
        terms = [
            (self.weights.get(s, self.default_weight) / (self.c + pl.col(f"{s}_rank"))).fill_null(
                0.0
            )
            for s in sources
        ]
        return candidates.select(schema.RID, "item_id", pl.sum_horizontal(terms).alias("score"))


def keep_top_candidates(candidates: pl.DataFrame, scores: pl.DataFrame, n: int) -> pl.DataFrame:
    """Top-n пар по скору RRF с колонками `prefilter_score` и `prefilter_rank` (фичи модели)."""
    top = top_k_within(scores.lazy(), schema.RID, "score", n, rank_name="prefilter_rank")
    return (
        candidates.lazy()
        .join(top.rename({"score": "prefilter_score"}), on=[schema.RID, "item_id"])
        .collect()
    )


def coordinate_ascent(
    objective: Callable[[Mapping[str, float]], float],
    sources: Sequence[str],
    grid: Sequence[float] = WEIGHT_GRID,
    passes: int = 2,
) -> tuple[dict[str, float], float]:
    """По очереди для каждого источника берёт лучший вес из сетки при прочих фиксированных."""
    weights = dict.fromkeys(sources, 1.0)
    best = objective(weights)
    for pass_no in range(passes):
        improved = False
        for name in sources:
            for value in grid:
                trial = {**weights, name: value}
                if value != weights[name] and (score := objective(trial)) > best:
                    best, weights, improved = score, trial, True
            log.info("проход %d, %s = %.2f, лучший NDCG %.5f", pass_no, name, weights[name], best)
        if not improved:
            break
    return weights, best


def save_weights(path: Path, weights: Mapping[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(weights), indent=2), encoding="utf-8")


def load_weights(path: Path) -> dict[str, float]:
    return {k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
