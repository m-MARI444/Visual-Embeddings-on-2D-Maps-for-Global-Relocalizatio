import numpy as np
import pytest

from examples.demo import scene
from visual_map import VisualIndex
from visual_map.evaluation import crop, exclude_nearby
from visual_map.imaging import masked_rgb


def test_index_roundtrip_and_ordering(tmp_path):
    index, _, q, *_ = scene()
    path = tmp_path / "index.npz"
    index.save(path)
    restored = VisualIndex.load(path)
    for policy, node in [("front", 1), ("rear", 0), ("front_first", 1), ("rear_first", 0)]:
        regions = restored.search(q, "synthetic", policy)
        assert len({r.node for r in regions}) == len(regions) == 5
        assert regions[0].node == node
    with pytest.raises(ValueError):
        restored.search(q, "other")
    with pytest.raises(ValueError):
        restored.search(q * np.nan, "synthetic")
    assert not restored.search(q, "synthetic", valid=np.zeros(5, bool))


def test_dense_views_do_not_fill_the_shortlist():
    groups = np.array([[0, 0], [1, 1], [2, 2], [0, 0]])
    xy = [[0, 0], [0.25, 0], [4, 0]]
    vectors = np.repeat(np.eye(4)[:, None, :], 2, axis=1)
    index = VisualIndex(vectors, xy, groups, "test")
    results = index.search(vectors[3], "test", "rear")
    assert [r.node for r in results] == [0, 2]
    assert results[0].frame == 3


def test_holdout_removes_nearby_pairs():
    bank, _, q, *_ = scene()
    base = np.repeat(bank.nodes[:, None, :], 2, axis=1)
    valid = exclude_nearby(bank, base, np.arange(5), 0, 1.5)
    assert valid.tolist() == [False, True, True, True, True]
    assert all(r.node != 0 for r in bank.search(q, bank.signature, valid=valid))


@pytest.mark.parametrize(
    "side,axis,edge,sign",
    [("east", 0, 5, 1), ("west", 0, 5, -1), ("north", 1, 4, 1), ("south", 1, 4, -1)],
)
def test_crop_preserves_coordinates_and_excludes_either_camera(side, axis, edge, sign):
    bank, grid, *_ = scene()
    base = np.repeat(bank.nodes[:, None, :], 2, axis=1)
    cameras = base.copy()
    cameras[3, 1, axis] = edge
    cut, valid, actual = crop(grid, bank, base, cameras, np.arange(5), side, edge)
    expected = (bank.nodes[:, axis] - edge) * sign < 0
    expected[3] = False
    assert np.array_equal(valid, expected)
    assert actual == edge
    assert not np.shares_memory(grid.grid, cut.grid)
    for x, y in bank.nodes[valid]:
        assert cut.is_free(x, y) == grid.is_free(x, y)


def test_mask_does_not_modify_input():
    rgb = np.zeros((200, 320, 3), np.uint8)
    out = masked_rgb(rgb, [[2, 3, 4, 5, 0.9]])
    assert list(out[3, 2]) == [124, 116, 104]
    assert not rgb.any()
    assert not out[5, 2].any()
