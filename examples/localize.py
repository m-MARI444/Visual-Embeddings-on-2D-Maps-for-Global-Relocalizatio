"""Run a single offline query from user-supplied map, index and scan files."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from visual_map import Localizer, Map2D, VisualIndex
from visual_map.retrieval import POLICIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_yaml")
    parser.add_argument("index_npz")
    parser.add_argument("query_npz")
    parser.add_argument("--policy", choices=POLICIES, default="rear_first")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    grid = Map2D.from_yaml(args.map_yaml)
    bank = VisualIndex.load(args.index_npz)
    with np.load(args.query_npz, allow_pickle=False) as q:
        estimator = Localizer(bank, grid, q["laser_offset"])
        result = estimator.locate(
            q["vectors"],
            str(q["signature"]),
            q["ranges"],
            q["angles"],
            policy=args.policy,
            retry=args.retry,
        )
    print(json.dumps(asdict(result), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
