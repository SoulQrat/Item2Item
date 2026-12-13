import math

import polars as pl
import pytest

from data.batch import RequestBatch
from pipeline.evaluation import evaluate_ranked, ndcg_at_k, recall_at_k


def test_perfect_ranking_has_ndcg_one():
    assert ndcg_at_k([1, 2, 3], {1, 2}, k=10) == pytest.approx(1.0)


def test_ndcg_matches_formula():
    """Один релевантный на позиции 2 из двух релевантных, DCG делится на идеальный DCG."""
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([9, 1, 8], {1, 2}, k=10) == pytest.approx(expected)


def test_short_list_and_cutoff():
    assert ndcg_at_k([], {1}, k=10) == 0.0
    assert ndcg_at_k([9, 1], {1}, k=1) == 0.0


def test_recall_uses_all_relevant_in_denominator():
    assert recall_at_k([1, 9], {1, 2, 3, 4}, k=2) == pytest.approx(0.25)


def test_evaluate_skips_requests_without_labels():
    empty = pl.DataFrame()
    anchors = pl.DataFrame({"rid": [0, 1]})
    labels = pl.DataFrame({"rid": [0], "item_id": [1]})
    ranked = pl.DataFrame({"rid": [0, 1], "item_id": [1, 5], "position": [1, 1]})
    report = evaluate_ranked(RequestBatch(empty, anchors, empty, labels), ranked, k=10)
    assert report.ndcg == pytest.approx(1.0)
    assert (report.n_scored, report.n_requests) == (1, 2)
