"""Deterministic integration check using a synthetic room and unit vectors."""

import numpy as np

from visual_map import Localizer, Map2D, VisualIndex


def scene():
    room = Map2D.create_synthetic_room(10.0, 8.0, wall_thickness_m=0.15)
    cells = room.grid.copy()
    for y, x, h, w in [
        (19, 23, 26, 13),
        (83, 38, 8, 38),
        (90, 147, 30, 20),
        (10, 119, 29, 21),
        (132, 66, 25, 12),
    ]:
        cells[y : y + h, x : x + w] = 0
    grid = Map2D(cells)
    nodes = np.array([[1.5, 1.5], [5.0, 4.0], [8.0, 6.0], [1.5, 6.0], [8.5, 1.2]])
    # The two image lists disagree on the first region. The true pose is off node.
    vectors = np.stack([np.eye(len(nodes)), np.eye(len(nodes))], axis=1)
    groups = np.repeat(np.arange(len(nodes))[:, None], 2, axis=1)
    bank = VisualIndex(vectors, nodes, groups, "synthetic")
    query = np.stack([vectors[1, 0], vectors[0, 1]])
    pose = (5.325, 4.225, 0.35)
    angles = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    ranges, _ = grid.raycast(*pose, angles=angles, max_range=15.0, step_m=0.01)
    return bank, grid, query, ranges, angles, pose


if __name__ == "__main__":
    bank, grid, query, ranges, angles, reference = scene()
    estimator = Localizer(bank, grid, laser_offset=(0.0, 0.0, 0.0))
    result = estimator.locate(query, bank.signature, ranges, angles)
    print("Retrieved node IDs", [c.node for c in result.regions])
    print("Verification", result.status, result.reason)
    print("Estimated pose", result.pose)
    print("Synthetic reference", reference)
    if (
        result.pose is None
        or np.linalg.norm(np.subtract(result.pose[:2], reference[:2])) > 0.15
        or abs(result.pose[2] - reference[2]) > 0.05
    ):
        raise SystemExit("Synthetic recovery failed")
