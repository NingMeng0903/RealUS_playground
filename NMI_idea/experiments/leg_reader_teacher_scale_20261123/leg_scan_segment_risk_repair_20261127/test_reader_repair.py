"""Fast tests for the opt-in v15 reader repair primitives."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

V15 = Path(__file__).resolve().parents[1] / "leg_scan_shared_belief_20261126_v15"
sys.path.insert(0, str(V15))

import identity_v15 as ident
import reader_fit_v15 as fit


def _graph():
    return SimpleNamespace(
        rows=np.arange(3), view_rows=np.arange(3), view_weight=np.ones(3, np.float32),
        object_of_row=np.array([0, 0, 1]), object_count=2,
        group_of_row=np.array([0, 0, 1]), group_region=np.array([0, 1]),
    )


def _model():
    return {"weights": {
        "unknown1.weight": np.zeros((20, 26), np.float32),
        "unknown1.bias": np.zeros(20, np.float32),
        "unknown2.weight": np.zeros((1, 20), np.float32),
        "unknown2.bias": np.zeros(1, np.float32),
    }}


def test_revised_pool_deduplicates_and_bounds_scores():
    graph = _graph()
    logits = np.array([1., 20., 2.], np.float32)
    model = _model()
    old, _ = ident.numpy_pool(model, graph, logits, np.zeros(20, np.float32))
    revised, _ = ident.numpy_pool_revised(model, graph, logits, np.zeros(20, np.float32))
    assert np.array_equal(old, np.array([20., 2.], np.float32))
    assert revised[0] < old[0]
    assert np.all(np.abs(revised) <= 10.)


def test_revised_pool_uses_view_rows_only():
    graph = _graph()
    # The non-view row has an extreme artifact score; it must not enter the
    # revised pool, whereas the frozen max pool still sees it.
    graph.view_rows = np.array([0, 2])
    graph.view_weight = np.ones(2, np.float32)
    logits = np.array([1., 100., 2.], np.float32)
    revised, _ = ident.numpy_pool_revised(_model(), graph, logits, np.zeros(20, np.float32))
    assert revised[0] < 4.


def _snap(frames, slots, stations, sectors, tracks, labels, instances):
    n = len(frames)
    return {
        "frame": np.asarray(frames, np.int32), "slot": np.asarray(slots, np.int8),
        "station": np.asarray(stations, np.float32), "sector": np.asarray(sectors, np.float32),
        "track": np.asarray(tracks, np.int32), "label": np.asarray(labels, np.int8),
        "instance": np.asarray(instances, np.int32),
        "region": np.full(n, 3, np.int8), "quality": np.ones(n, np.float32),
    }


def _supervised(snapshot, rows):
    graph = SimpleNamespace(rows=np.asarray(rows), prior=np.zeros(len(rows), np.float32),
                            object_of_row=np.arange(len(rows)))
    region = np.zeros(len(rows), np.int64)
    labels = np.zeros(len(rows), np.int64)
    instance = snapshot["instance"][rows]
    weight = np.ones(len(rows), np.float32)
    return fit.Supervised(graph, region, labels, instance, weight)


def test_revised_match_accepts_track_split_fresh_view():
    before = _snap([0, 0], [0, 1], [1, 2], [0, 0], [4, 4], [0, 0], [7, 7])
    after = _snap([0, 0, 2], [0, 1, 0], [1, 2, 3], [0, 0, 1], [4, 4, 8], [0, 0, 0], [7, 7, 7])
    bg = _supervised(before, [0, 1])
    ag = _supervised(after, [0, 1, 2])
    pair = {"region": 3, "before": before, "after": after,
            "start_tick": 1, "keys": []}
    matched = fit._match_revised(pair, bg, ag)
    assert matched is not None
    assert matched.evidence.all()
    assert np.all(matched.evidence_kind == 2)


def test_revised_match_keeps_no_new_evidence_distinct():
    before = _snap([0], [0], [1], [0], [4], [0], [7])
    after = _snap([0, 1], [0, 0], [1, 1], [0, 0], [4, 4], [0, 0], [7, 7])
    bg = _supervised(before, [0])
    ag = _supervised(after, [0, 1])
    pair = {"region": 3, "before": before, "after": after,
            "start_tick": 1, "keys": []}
    matched = fit._match_revised(pair, bg, ag)
    assert matched is not None
    assert not matched.evidence.any()
    assert np.all(matched.evidence_kind == 0)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("reader repair tests passed")
def test_old_pool_reranking_cannot_submit_a_new_address():
    from reader_fit_v15 import _read_old_pool

    before = {"frame": np.array([1, 2]), "slot": np.array([0, 0]), "region": np.array([3, 3])}
    after = {"frame": np.array([1, 2, 3]), "slot": np.array([0, 0, 0]), "quality": np.array([.8, .8, .8])}
    output = {"object_id": np.arange(3), "candidate_probability": np.array([.08, .35, .52]),
              "unknown_probability": np.array([0., 0., 0., .05]), "identity_score": np.array([0., 1., 2.]),
              "role_posterior": np.eye(8)[[0, 1, 0]]}
    assert _read_old_pool(before, after, output, 3, {"threshold": .2}, revised=True) == 1
    output["role_posterior"][1] = np.eye(8)[-1]
    assert _read_old_pool(before, after, output, 3, {"threshold": .2}, revised=True) == -1
