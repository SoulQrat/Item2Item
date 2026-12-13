"""Офлайн-оценка. Cutoff сдвигается назад, выдача сравнивается с реальными контактами.

Пример запуска
    python scripts/evaluate.py --weights models/rrf_weights.json \
            --model models/ranker.cbm
Без --model оценивается только RRF.
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from common.config import HOUR_US, TEST_CUTOFF_US, Config, Paths
from data.split import validation_batch
from pipeline.evaluation import evaluate_ranked, source_recall
from pipeline.inference import RecommendationPipeline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--shift-hours", type=int, default=24)
parser.add_argument("--sample-rate", type=float, default=0.1)
parser.add_argument("--weights", type=Path, help="JSON с весами RRF")
parser.add_argument("--model", type=Path, help="CatBoost-модель ранкера")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("evaluate")

cfg = Config(paths=Paths(data_dir=args.data_dir))
split = replace(cfg.split, user_sample_rate=args.sample_rate)
ctx, batch = validation_batch(cfg.paths, split, TEST_CUTOFF_US - args.shift_hours * HOUR_US)
log.info("запросов: %d, меток: %d", batch.anchors.height, batch.labels.height)

pipeline = RecommendationPipeline(cfg, args.weights, args.model)
candidates, ranked = pipeline.run(ctx, batch)
log.info("кандидатов после правил: %d", candidates.height)
for name, value in source_recall(batch, candidates, pipeline.source_names).items():
    log.info("полнота источника %-16s %.4f", name, value)

pool_k, final_k = cfg.ranking.rerank_pool_k, cfg.ranking.final_k
recall = evaluate_ranked(batch, ranked, pool_k).recall
log.info("Recall@%d кандидатогенерации: %.4f", pool_k, recall)
log.info("@%d: %s", final_k, evaluate_ranked(batch, ranked, final_k))
