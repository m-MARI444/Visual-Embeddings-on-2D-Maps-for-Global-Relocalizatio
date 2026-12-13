"""Encode paired RGB images from a registered mapping session using a local model or RGB thumbnails."""

import argparse
from pathlib import Path

import numpy as np

from visual_map import VisualIndex
from visual_map.imaging import Encoder, People, ThumbnailEncoder, masked_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--thumbnail", action="store_true", help="Use the 16 x 12 RGB baseline")
    parser.add_argument("--detector", type=Path)
    args = parser.parse_args()
    if args.thumbnail:
        if args.checkout or args.weights:
            parser.error("--thumbnail cannot be combined with model options")
        encoder = ThumbnailEncoder()
    else:
        if not (args.checkout and args.weights):
            parser.error("Provide --checkout and --weights or use --thumbnail")
        encoder = Encoder(args.checkout, args.weights)
    detector = People(args.detector) if args.detector else None
    rgb = np.load(args.mapping / "pairs.npy", mmap_mode="r", allow_pickle=False)
    if rgb.ndim != 5 or rgb.shape[1:] != (2, 200, 320, 3) or rgb.dtype != np.uint8 or len(rgb) == 0:
        raise ValueError("Expected uint8 front/rear RGB pairs with shape (N,2,200,320,3)")
    matrix = []
    for start in range(0, len(rgb), 8):
        frames = rgb[start : start + 8].reshape(-1, 200, 320, 3)
        if detector:
            frames = [masked_rgb(image, detector(image)) for image in frames]
        matrix.append(encoder(frames).reshape(len(frames) // 2, 2, -1))
    index = VisualIndex(
        np.concatenate(matrix),
        np.load(args.mapping / "nodes.npy", allow_pickle=False),
        np.load(args.mapping / "groups.npy", allow_pickle=False),
        encoder.signature,
    )
    index.save(args.output)
    print("Saved", len(rgb), "pairs at", len(index.nodes), "nodes")
    print("Encoder", index.signature)


if __name__ == "__main__":
    main()
