"""Evaluate single-camera retrieval on sampled RGB sessions in a common frame."""

import argparse
from pathlib import Path

import numpy as np

from visual_map.imaging import Encoder, ThumbnailEncoder


def rank(scores, reference_xy):
    """Suppress references strictly closer than 0.5 m to a higher-ranked choice."""
    chosen = []
    for index in np.argsort(-scores, kind="stable"):
        if all(np.linalg.norm(reference_xy[index] - reference_xy[j]) >= 0.5 for j in chosen):
            chosen.append(index)
            if len(chosen) == 5:
                break
    return chosen


def evaluate(reference, query):
    """Count hits at 0.5 m. Query coordinates are used only after ranking."""
    db_xy, db = reference
    query_xy, vectors = query
    for xy, matrix in (reference, query):
        if (matrix.ndim != 2 or not matrix.size or xy.shape != (len(matrix), 2)
                or not np.isfinite(xy).all()
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)):
            raise ValueError("Expected unit descriptors with aligned, finite XY coordinates")
    top1 = top5 = 0
    for target, scores in zip(query_xy, vectors @ db.T):
        indices = rank(scores, db_xy)
        distances = np.linalg.norm(db_xy[indices] - target, axis=1)
        top1 += int(distances[0] <= 0.5)
        top5 += int(distances.min() <= 0.5)
    return top1, top5, len(vectors)


def load_session(path, encoders):
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
        xy = np.asarray(data["xy"], dtype=float)
    if rgb.ndim != 4 or len(rgb) == 0 or xy.shape != (len(rgb), 2):
        raise ValueError("Expected one XY position per RGB frame")
    return {
        name: (xy, np.concatenate([encode(rgb[i:i + 12]) for i in range(0, len(rgb), 12)]))
        for name, encode in encoders.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("queries", nargs="+", type=Path)
    parser.add_argument("--checkout", type=Path, help="Local DINOv2 source directory")
    parser.add_argument("--weights", type=Path, help="Local ViT-S/14 weights")
    args = parser.parse_args()
    if bool(args.checkout) != bool(args.weights):
        parser.error("Pass both --checkout and --weights to include DINOv2")
    encoders = {"rgb": ThumbnailEncoder()}
    if args.checkout:
        encoders["dinov2"] = Encoder(args.checkout, args.weights)
    reference = load_session(args.reference, encoders)
    print("sequence method top1 top5 queries")
    for path in args.queries:
        query = load_session(path, encoders)
        for method, db in reference.items():
            print(path.stem, method, *evaluate(db, query[method]))


if __name__ == "__main__":
    main()
