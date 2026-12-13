"""Ответ в формате задачи для заданного файла запросов.

Файл запросов должен иметь колонки request_id, user_id, anchor_item_id и anchor_view_offset_us.

Пример запуска
    python scripts/predict.py --weights models/rrf_weights.json \
            --model models/ranker.cbm --requests data/requests_extra.parquet \
            --output answer_extra.csv
Без --model выдача строится одним RRF.
"""

import argparse
import logging
from pathlib import Path

import polars as pl

from common.config import TEST_CUTOFF_US, Config, Paths
from data.context import DataContext
from pipeline.inference import RecommendationPipeline, recommend, write_answer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--weights", type=Path, help="JSON с весами RRF")
parser.add_argument("--model", type=Path, help="CatBoost-модель ранкера")
parser.add_argument("--requests", type=Path, default=Path("data/requests.parquet"))
parser.add_argument("--output", type=Path, default=Path("answer.csv"))
parser.add_argument("--chunk-size", type=int, default=50_000, help="запросов в одной пачке")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

cfg = Config(paths=Paths(data_dir=args.data_dir))
ctx = DataContext(cfg.paths, TEST_CUTOFF_US)
pipeline = RecommendationPipeline(cfg, args.weights, args.model)
k = cfg.ranking.final_k
answers = recommend(pipeline, ctx, pl.read_parquet(args.requests), k, args.chunk_size)
short = write_answer(args.output, answers, k)
logging.info("записано %d запросов в %s, неполных выдач: %d", len(answers), args.output, short)
