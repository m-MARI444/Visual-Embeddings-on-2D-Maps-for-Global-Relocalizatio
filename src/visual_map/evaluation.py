"""Spatial splits for controlled evaluation. References never seed localization."""

import numpy as np

from .grid import Map2D


def exclude_nearby(index, base_xy, anchors, frame, gap):
    """Exclude pairs near either query exposure, plus their graph groups."""
    xy = np.asarray(base_xy, dtype=float)
    anchors = np.asarray(anchors)
    if (
        xy.shape != (*index.groups.shape, 2)
        or not np.isfinite(xy).all()
        or anchors.shape != (len(index.nodes),)
        or anchors.dtype.kind not in "iu"
        or anchors.min() < 0
        or anchors.max() >= len(xy)
        or not 0 <= frame < len(xy)
        or not np.isfinite(gap)
        or gap < 0
    ):
        raise ValueError("Invalid mapping positions, anchors or exclusion")
    ref = xy[frame]
    valid = np.all(np.linalg.norm(xy[:, :, None] - ref, axis=-1) > gap, axis=(1, 2))
    keep = valid[anchors] & np.all(
        np.linalg.norm(index.nodes[:, None] - ref, axis=-1) > gap, axis=1
    )
    valid &= keep[index.groups].all(axis=1)
    if valid[frame] or not valid[anchors[keep]].all():
        raise ValueError("Inconsistent anchor assignment")
    return valid


def crop(grid, index, base_xy, camera_xy, anchors, side, edge):
    """Remove a sector of the grid and return the corresponding pair mask and cut coordinate."""
    axis, sign = {"east": (0, 1), "west": (0, -1), "north": (1, 1), "south": (1, -1)}[side]
    origin = [grid.x0, grid.y0, grid.yaw0]
    cut = round((edge - origin[axis]) / grid.resolution)
    if grid.yaw0 != 0 or not 0 < cut < (grid.width, grid.height)[axis]:
        raise ValueError("Cut must intersect an axis-aligned grid")
    edge = origin[axis] + cut * grid.resolution
    view = grid.grid[::-1]
    if axis == 0:
        view = view[:, :cut] if sign > 0 else view[:, cut:]
    else:
        view = view[:cut] if sign > 0 else view[cut:]
    if sign < 0:
        origin[axis] = edge
    reduced = Map2D(view[::-1], grid.resolution, origin, grid.occupied_thresh, grid.free_thresh)

    def kept(xy):
        return sign * (np.asarray(xy)[..., axis] - edge) < 0

    anchors = np.asarray(anchors)
    if (
        np.shape(camera_xy) != (*index.groups.shape, 2)
        or np.shape(base_xy) != np.shape(camera_xy)
        or anchors.shape != (len(index.nodes),)
        or anchors.dtype.kind not in "iu"
        or anchors.min() < 0
        or anchors.max() >= len(index.groups)
    ):
        raise ValueError("Invalid exposures or anchors")
    eligible = kept(base_xy).all(1) & kept(camera_xy).all(1)
    nodes = kept(index.nodes) & eligible[anchors]
    while True:
        valid = eligible & nodes[index.groups].all(1)
        updated = nodes & valid[anchors]
        if np.array_equal(updated, nodes):
            return reduced, valid, edge
        nodes = updated
