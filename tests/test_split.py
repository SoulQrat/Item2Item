from dataclasses import replace

import polars as pl

from common.config import HOUR_US, SplitConfig
from data import schema
from data.context import DataContext
from data.split import validation_batch
from tests.conftest import DAY, EVENTS

CUTOFF = -DAY
SPLIT = SplitConfig(user_sample_rate=1.0)


def _shifted(events):
    """Сдвигаем базовый мир на сутки назад и добавляем «будущие» контакты. По 4 будет валидная
    метка, по 3 уже писал раньше, 6 из другого региона, по 2 контакт после окна меток."""
    past = [(u, i, e, t - DAY) for u, i, e, t in events]
    future = [
        (10, 4, "first_text_message", CUTOFF + 2 * HOUR_US),
        (10, 3, "first_text_message", CUTOFF + 3 * HOUR_US),
        (10, 6, "first_text_message", CUTOFF + 3 * HOUR_US),
        (10, 2, "first_text_message", CUTOFF + 30 * HOUR_US),
    ]
    return past + future


def _labels(batch) -> set[tuple[str, int]]:
    named = batch.labels.join(batch.anchors.select(schema.RID, "request_id"), on=schema.RID)
    return set(named.select("request_id", "item_id").iter_rows())


def test_history_is_cut_at_cutoff(make_paths):
    ctx = DataContext(make_paths(_shifted(EVENTS)), CUTOFF)
    latest = ctx.history.select(pl.col(schema.EVENT_TIME).max()).collect().item()
    assert latest < CUTOFF


def test_labels_follow_task_rules(make_paths):
    _, batch = validation_batch(make_paths(_shifted(EVENTS)), SPLIT, CUTOFF)
    assert {item for rid, item in _labels(batch) if rid == "r_10_1"} == {4}


def test_labels_require_item_seen_before_cutoff(make_paths):
    """Айтем 4 впервые появляется в истории только после cutoff, поэтому метка недостижима."""
    events = [e for e in _shifted(EVENTS) if not (e[1] == 4 and e[3] < CUTOFF)]
    _, batch = validation_batch(make_paths(events), SPLIT, CUTOFF)
    assert batch.labels.height == 0


def test_keep_labelled_requests(make_paths):
    cfg = replace(SPLIT, only_labelled_requests=True)
    _, batch = validation_batch(make_paths(_shifted(EVENTS)), cfg, CUTOFF)
    labelled = set(batch.labels.get_column(schema.RID))
    assert set(batch.anchors.get_column(schema.RID)) == labelled
    assert "r_10_1" in set(batch.anchors.get_column("request_id"))
