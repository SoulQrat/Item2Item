import polars as pl
import pytest
from polars.testing import assert_frame_equal

from common.config import TEST_CUTOFF_US, Config
from data.batch import build_batch
from data.context import DataContext
from model.rrf import ReciprocalRankFusion, coordinate_ascent, load_weights, save_weights
from pipeline.inference import RecommendationPipeline


def test_coordinate_ascent_finds_separable_optimum():
    target = {"a": 4.0, "b": 0.0}

    def objective(weights):
        return -sum((weights[name] - value) ** 2 for name, value in target.items())

    weights, best = coordinate_ascent(objective, ["a", "b"])
    assert weights == target
    assert best == pytest.approx(0.0)


def test_weights_roundtrip(tmp_path):
    path = tmp_path / "w.json"
    save_weights(path, {"user_history": 2.0})
    assert load_weights(path) == {"user_history": 2.0}


def test_rrf_ignores_sources_missing_from_tuned_weights(make_paths):
    """Источник, добавленный после подбора весов (нет в весах), не влияет на скор."""
    paths = make_paths()
    ctx = DataContext(paths, TEST_CUTOFF_US)
    batch = build_batch(ctx, pl.read_parquet(paths.requests))
    pipeline = RecommendationPipeline(Config(paths=paths))
    candidates = pipeline.build_candidates(ctx, batch)
    sources = pipeline.source_names
    tuned = dict.fromkeys(sources[:-1], 1.0)
    with_new = ReciprocalRankFusion(tuned).score(candidates)
    without = ReciprocalRankFusion(tuned).score(candidates.drop(f"{sources[-1]}_rank"))
    assert_frame_equal(with_new.sort("item_id"), without.sort("item_id"))
