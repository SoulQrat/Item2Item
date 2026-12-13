import polars as pl

from common.config import TEST_CUTOFF_US, Config
from data.batch import build_batch
from data.context import DataContext
from pipeline.inference import RecommendationPipeline, top_k


def _prepared(make_paths, events=None):
    paths = make_paths() if events is None else make_paths(events)
    ctx = DataContext(paths, TEST_CUTOFF_US)
    batch = build_batch(ctx, pl.read_parquet(paths.requests))
    return ctx, batch, RecommendationPipeline(Config(paths=paths))


def _rank_of(candidates: pl.DataFrame, item: int, column: str):
    return candidates.filter(pl.col("item_id") == item).get_column(column).to_list()


def test_business_rules_keep_only_allowed_items(make_paths):
    """1 это якорь, по 3 уже писал, 5 и 6 из чужого пула, 7 неактивен, поэтому остаются 2 и 4."""
    ctx, batch, pipeline = _prepared(make_paths)
    candidates, ranked = pipeline.run(ctx, batch)

    assert set(candidates.get_column("item_id")) == {2, 4}
    assert set(top_k(ranked, 10)[0]) == {2, 4}


def test_covisitation_finds_contact_after_anchor(make_paths):
    ctx, batch, pipeline = _prepared(make_paths)
    candidates = pipeline.build_candidates(ctx, batch)
    assert _rank_of(candidates, 4, "contact_anchor_rank") == [1]


def test_anchor_session_ranks_items_near_anchor(make_paths):
    """Айтем 2 просмотрен за час до якоря и попадает в окно сессии."""
    ctx, batch, pipeline = _prepared(make_paths)
    candidates = pipeline.build_candidates(ctx, batch)
    assert _rank_of(candidates, 2, "anchor_session_rank") == [1]


def test_fresh_source_skips_items_seen_long_ago(make_paths):
    """Айтем 2 был в истории неделю назад, поэтому он не свежий, а 4 свежий."""
    from tests.conftest import DAY, EVENTS

    ctx, batch, pipeline = _prepared(make_paths, [*EVENTS, (30, 2, "view", -7 * DAY)])
    candidates = pipeline.build_candidates(ctx, batch)
    assert _rank_of(candidates, 4, "fresh_location_rank") == [1]
    assert _rank_of(candidates, 2, "fresh_location_rank") == [None]


def test_feature_table_has_one_row_per_candidate(make_paths):
    from features.builders import build_feature_table

    ctx, batch, pipeline = _prepared(make_paths)
    candidates = pipeline.build_candidates(ctx, batch)
    features = build_feature_table(ctx, batch, candidates)
    assert features.height == candidates.height
    assert _rank_of(features, 2, "user_item_views") == [1]


def test_keep_top_candidates_truncates_per_request(make_paths):
    from model.rrf import ReciprocalRankFusion, keep_top_candidates

    ctx, batch, pipeline = _prepared(make_paths)
    candidates = pipeline.build_candidates(ctx, batch)
    scores = ReciprocalRankFusion().score(candidates)
    top = keep_top_candidates(candidates, scores, n=1)
    assert top.get_column("prefilter_rank").to_list() == [1]


def test_answer_file_format(make_paths, tmp_path):
    """Допустимых айтемов всего два, поэтому выдача неполная."""
    from pipeline.inference import recommend, write_answer

    ctx, batch, pipeline = _prepared(make_paths)
    answers = recommend(pipeline, ctx, batch.requests, k=10)
    path = tmp_path / "answer.csv"
    assert write_answer(path, answers, k=10) == 1
    header, row = path.read_text(encoding="utf-8").splitlines()
    request_id, items = row.split(",")
    assert (header, request_id) == ("request_id,item_ids", "r_10_1")
    assert sorted(map(int, items.split())) == [2, 4]


def test_slice_cache_is_reused(make_paths, tmp_path, monkeypatch):
    import pipeline.training as slices

    calls = []
    frame = pl.DataFrame({"rid": [0], "item_id": [1], "label": [1]})
    monkeypatch.setattr(slices, "build_slice", lambda *a: calls.append(a) or frame)
    cfg = Config(paths=make_paths())
    first = slices.load_or_build_slice(cfg, 72, tmp_path / "w.json", tmp_path / "c")
    second = slices.load_or_build_slice(cfg, 72, tmp_path / "w.json", tmp_path / "c")
    assert len(calls) == 1
    assert first.equals(second)


def test_short_answer_is_filled_from_anchor_pool(make_paths):
    """Айтем 8 активен в пуле якоря, но без событий, источники его не видят, а добивка ставит его
    после найденных 2 и 4. Чужие пулы, якорь и уже написанные в добивку не попадают."""
    import pandas as pd

    from pipeline.inference import recommend
    from tests.conftest import CATALOG, write_parquet

    paths = make_paths()
    new_item = pd.DataFrame(
        {"item_id": [8], "microcat_id": [1], "location_id": [11], "region_id": [1]}
    )
    write_parquet(pd.concat([CATALOG, new_item]), paths.catalog)
    ctx = DataContext(paths, TEST_CUTOFF_US)
    answers = recommend(
        RecommendationPipeline(Config(paths=paths)), ctx, pl.read_parquet(paths.requests), k=10
    )
    assert answers["r_10_1"][-1] == 8
    assert sorted(answers["r_10_1"]) == [2, 4, 8]
