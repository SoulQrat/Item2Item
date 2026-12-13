"""Обучение CatBoost-ранкера на срезах (готовых из --frames-dir или построенных заново).

Примеры запуска
    python scripts/train.py                  (CPU)
    python scripts/train.py --task-type GPU  (CUDA)
"""

import argparse
import logging
from pathlib import Path

from common.config import Config, Paths
from model.catboost_ranker import train_ranker
from pipeline.training import load_training_data, training_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--weights", type=Path, default=Path("models/rrf_weights.json"))
parser.add_argument("--frames-dir", type=Path, default=Path("data/train_frames"))
parser.add_argument("--output", type=Path, default=Path("models/ranker.cbm"))
parser.add_argument("--task-type", choices=["CPU", "GPU"], default="CPU")
parser.add_argument("--devices", default="0:1", help="GPU для CatBoost")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("train")

cfg = training_config(Config(paths=Paths(data_dir=args.data_dir)))
train, early_stop = load_training_data(cfg, args.weights, args.frames_dir)
log.info("обучение: %d строк, ранняя остановка: %d строк", train.height, early_stop.height)

gpu = {"task_type": "GPU", "devices": args.devices} if args.task_type == "GPU" else {}
model = train_ranker(train, early_stop, gpu)
args.output.parent.mkdir(parents=True, exist_ok=True)
model.save_model(str(args.output))
log.info("модель сохранена: %s", args.output)
importance = model.get_feature_importance(type="PredictionValuesChange", prettified=True)
log.info("важность фич:\n%s", importance.head(15).to_string(index=False))
