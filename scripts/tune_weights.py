"""Подбор весов RRF на срезе за 48 ч до T с проверкой на срезе за 24 ч до T.

Кандидаты строятся один раз на каждый срез, перебирается только ранжирование.
Пример запуска
    python scripts/tune_weights.py --output models/rrf_weights.json
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from common.config import HOUR_US, TEST_CUTOFF_US, Config, Paths
from data.split import validation_batch
from model.rrf import ReciprocalRankFusion, coordinate_ascent, save_weights
from pipeline.evaluation import evaluate_ranked
from pipeline.inference import RecommendationPipeline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--tune-shift-hours", type=int, default=48)
parser.add_argument("--check-shift-hours", type=int, default=24)
parser.add_argument("--sample-rate", type=float, default=0.1)
parser.add_argument("--output", type=Path, default=Path("models/rrf_weights.json"))
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("tune")

cfg = Config(paths=Paths(data_dir=args.data_dir))
split = replace(cfg.split, user_sample_rate=args.sample_rate)
pipeline = RecommendationPipeline(cfg)
k = cfg.ranking.final_k


def ndcg_function(shift_hours: int):
    """NDCG@k как функция весов на срезе с заранее построенными кандидатами."""
    ctx, batch = validation_batch(cfg.paths, split, TEST_CUTOFF_US - shift_hours * HOUR_US)
    candidates = pipeline.build_candidates(ctx, batch)

    def ndcg(weights) -> float:
        ranked = pipeline.rank(ctx, batch, candidates, ReciprocalRankFusion(weights))
        return evaluate_ranked(batch, ranked, k).ndcg

    return ndcg


tune = ndcg_function(args.tune_shift_hours)
weights, tuned = coordinate_ascent(tune, pipeline.source_names)
log.info(
    "подбор (срез за %d ч до T), NDCG@%d = %.5f, веса %s", args.tune_shift_hours, k, tuned, weights
)

check = ndcg_function(args.check_shift_hours)
log.info(
    "проверка (срез за %d ч до T), NDCG@%d равные веса %.5f, подобранные %.5f",
    args.check_shift_hours,
    k,
    check(None),
    check(weights),
)
save_weights(args.output, weights)
log.info("веса сохранены: %s", args.output)
