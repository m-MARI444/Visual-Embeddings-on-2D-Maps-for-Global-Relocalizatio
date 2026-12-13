"""Exact per-camera retrieval on a sparse visual index of a 2D map."""

from dataclasses import dataclass

import numpy as np

POLICIES = {"front": (0,), "rear": (1,), "front_first": (0, 1), "rear_first": (1, 0)}
CAMERAS = ("front", "rear")


@dataclass(frozen=True)
class Region:
    node: int
    xy: tuple[float, float]
    camera: str
    frame: int
    cosine: float


def alternate(first, second, k=5, radius=2.0):
    """Interleave camera ranks while suppressing spatial duplicates."""
    selected = []
    for rank in range(max(len(first), len(second))):
        for batch in (first, second):
            if rank >= len(batch):
                continue
            item = batch[rank]
            if all(np.linalg.norm(np.subtract(item.xy, p.xy)) >= radius for p in selected):
                selected.append(item)
                if len(selected) == k:
                    return selected
    return selected


class VisualIndex:
    """Each camera exposure belongs to one row of the node coordinate table."""

    def __init__(self, vectors, nodes, groups, signature):
        vectors = np.asarray(vectors, dtype=np.float32)
        nodes = np.asarray(nodes, dtype=float)
        groups = np.asarray(groups)
        if vectors.ndim != 3 or vectors.shape[1] != 2 or min(vectors.shape) == 0:
            raise ValueError("Expected paired descriptors with shape (N,2,D)")
        if nodes.ndim != 2 or nodes.shape[1] != 2 or not np.isfinite(nodes).all():
            raise ValueError("Expected finite node coordinates with shape (M,2)")
        if (
            groups.shape != vectors.shape[:2]
            or groups.dtype.kind not in "iu"
            or groups.min() < 0
            or groups.max() >= len(nodes)
        ):
            raise ValueError("Camera group outside the node table")
        if not np.allclose(np.linalg.norm(vectors, axis=2), 1.0, atol=1e-4):
            raise ValueError("Expected finite unit descriptors")
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("Provide an encoder signature")
        self.signature = signature
        self.nodes = nodes.copy()
        self.groups = groups.astype(np.int64)
        self.matrix = np.ascontiguousarray(vectors.transpose(1, 0, 2))

    def save(self, path):
        np.savez(
            path,
            vectors=self.matrix.transpose(1, 0, 2),
            nodes=self.nodes,
            groups=self.groups,
            signature=self.signature,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["vectors"], data["nodes"], data["groups"], str(data["signature"]))

    def _rank(self, q, side, k, valid):
        scores = self.matrix[side] @ q
        groups = self.groups[:, side]
        peaks = np.full(len(self.nodes), -np.inf)
        np.maximum.at(peaks, groups[valid], scores[valid])
        frames = np.flatnonzero(valid & (scores == peaks[groups]))
        best = np.full(len(peaks), len(scores))
        np.minimum.at(best, groups[frames], frames)
        used = np.zeros(len(peaks), bool)
        selected = []
        for j in np.argsort(-peaks, kind="stable"):
            if not np.isfinite(peaks[j]):
                break
            if used[j]:
                continue
            xy = self.nodes[j]
            selected.append(
                Region(int(j), tuple(map(float, xy)), CAMERAS[side], int(best[j]), float(peaks[j]))
            )
            if len(selected) == k:
                break
            used |= np.linalg.norm(self.nodes - xy, axis=1) < 2.0
        return selected

    def search(self, query, signature, policy="rear_first", k=5, valid=None):
        """Return up to k distinct regions. valid is an optional pair-level evaluation mask."""
        if signature != self.signature:
            raise ValueError("Encoder signature mismatch")
        if policy not in POLICIES or not isinstance(k, int) or k < 1:
            raise ValueError("Invalid retrieval policy or list length")
        q = np.asarray(query, dtype=np.float32)
        if q.shape != (2, self.matrix.shape[-1]) or not np.allclose(
            np.linalg.norm(q, axis=1), 1.0, atol=1e-4
        ):
            raise ValueError("Expected two normalized descriptors from the same encoder")
        if valid is None:
            valid = np.ones(len(self.groups), bool)
        valid = np.asarray(valid)
        if valid.dtype != bool or valid.shape != (len(self.groups),):
            raise ValueError("Expected a boolean mask per image pair")
        banks = [self._rank(q[s], s, k, valid) for s in POLICIES[policy]]
        return banks[0] if len(banks) == 1 else alternate(*banks, k=k)
