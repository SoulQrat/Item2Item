"""Строит обучающие срезы ранкера в parquet.

Срезы берутся за 72, 96, 120 и 144 ч до T, для ранней остановки за 48 ч.

Срезы можно собрать на одной машине, а обучить на другой
(например, с GPU), передав папку в train.py --frames-dir.
Пример запуска
    python scripts/build_frames.py --weights models/rrf_weights.json
"""

import argparse
import logging
from pathlib import Path

from common.config import Config, Paths
from pipeline.training import EARLY_STOP_SHIFT, TRAIN_SHIFTS, load_or_build_slice, training_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--weights", type=Path, default=Path("models/rrf_weights.json"))
parser.add_argument("--frames-dir", type=Path, default=Path("data/train_frames"))
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

cfg = training_config(Config(paths=Paths(data_dir=args.data_dir)))
for shift in (*TRAIN_SHIFTS, EARLY_STOP_SHIFT):
    load_or_build_slice(cfg, shift, args.weights, args.frames_dir)
logging.info("срезы в %s", args.frames_dir)
