import numpy as np
import pytest

from benchmark.cross_session import evaluate, load_session, rank
from benchmark.report import compare, descriptors, openloris
from visual_map.imaging import ThumbnailEncoder


def test_thumbnail_normalization_and_constant_input():
    image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3) // 2
    vectors = ThumbnailEncoder()([image, image + 5])
    assert vectors.shape == (2, 576)
    assert np.allclose(vectors.mean(axis=1), 0)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.allclose(vectors[0], vectors[1])
    with pytest.raises(ValueError, match="constant"):
        ThumbnailEncoder()([np.zeros_like(image)])


def test_office_rank_is_stable_and_spatially_distinct():
    xy = np.array([[0, 0], [0.49, 0], [0.5, 0], [1, 0], [2, 0], [3, 0], [4, 0]])
    assert rank(np.ones(len(xy)), xy) == [0, 2, 3, 4, 5]


def test_office_hits_include_boundary_and_keep_uncovered_queries(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 256, (2, 24, 32, 3), dtype=np.uint8)
    path = tmp_path / "session.npz"
    np.savez(path, xy=[[0, 0], [2, 0]], rgb=rgb)
    db = load_session(path, {"rgb": ThumbnailEncoder()})["rgb"]
    queries = (np.array([[0.5, 0], [2, 0], [8, 0]]), db[1][[0, 0, 0]])
    assert evaluate(db, queries) == (1, 2, 3)
    with pytest.raises(ValueError, match="aligned"):
        evaluate(db, (queries[0][1:], queries[1]))


def test_paired_results_and_office_counts():
    paired = descriptors()
    original = compare()["1.5"]
    assert paired["queries"] == original["queries"] == 322
    for stage, count in zip(("hit", "regional", "global"), (166, 181, 125)):
        assert paired["dinov2_" + stage] == original["rear_first_" + stage]
        assert paired["rgb_" + stage] == count
    assert [paired[k] for k in ("both", "dinov2_only", "rgb_only", "neither")] == [
        103, 69, 22, 128
    ]
    assert {key: (v["top1"], v["top5"], v["queries"]) for key, v in openloris().items()} == {
        ("office1-4", "dinov2"): (11, 37, 58),
        ("office1-4", "rgb"): (8, 45, 58),
        ("office1-6", "dinov2"): (64, 72, 72),
        ("office1-6", "rgb"): (53, 65, 72),
    }
