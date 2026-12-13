import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmark.report import compare, coverage, cuts
from examples.demo import scene
from visual_map import Localizer, Map2D
from visual_map.verification import decide_region


def test_offline_cli(tmp_path):
    bank, grid, q, r, a, truth = scene()
    Image.fromarray(grid.grid).save(tmp_path / "grid.pgm")
    (tmp_path / "grid.yaml").write_text("image: grid.pgm\nresolution: 0.05\norigin: [0,0,0]\n")
    np.savez(
        tmp_path / "query.npz",
        vectors=q,
        signature=bank.signature,
        ranges=r,
        angles=a,
        laser_offset=np.zeros(3),
    )
    bank.save(tmp_path / "map.npz")
    cli = Path(__file__).resolve().parents[1] / "examples/localize.py"
    output = subprocess.check_output(
        [sys.executable, str(cli), "grid.yaml", "map.npz", "query.npz"], cwd=tmp_path
    )
    result = json.loads(output)
    assert result["status"] == "UNIQUE"
    assert np.linalg.norm(np.subtract(result["pose"][:2], truth[:2])) < 0.15
    assert abs(result["pose"][2] - truth[2]) < 0.05


def test_no_estimate_when_evidence_is_missing_or_incomplete():
    bank, grid, q, r, a, _ = scene()
    estimator = Localizer(bank, grid, (0, 0, 0))
    for result in [
        estimator.locate(q, bank.signature, r, a, limit=1),
        estimator.locate(q, bank.signature, r * np.nan, a),
        estimator.locate(q, bank.signature, r, a, valid=np.zeros(5, bool), retry=True),
    ]:
        assert result.pose is None
        assert result.status != "UNIQUE"
    with pytest.raises(ValueError):
        estimator.locate(q, bank.signature, r, a[:-1])


def test_ambiguous_square():
    bank, _, q, _, a, _ = scene()
    grid = Map2D.create_synthetic_room(10, 10)
    ranges, _ = grid.raycast(3, 4, 0, angles=a)
    result = Localizer(bank, grid, (0, 0, 0)).locate(q, bank.signature, ranges, a)
    assert result.pose is None


def test_regional_rivals():
    assert decide_region([(0.6, [0, 0, 0]), (0.58, [4, 0, 0])])["status"] == "competing"
    assert decide_region([(0.43, [0, 0, 0])])["status"] == "low_support"


def test_public_totals():
    results = compare()
    assert [(v["queries"], v["gain"], v["loss"]) for v in results.values()] == [
        (322, 3, 1),
        (322, 8, 3),
        (322, 23, 14),
    ]
    assert coverage()["recorded_pass"] == 220
    assert cuts()["route"]["crop_accepted"] == 0
    assert cuts()["trial"]["baseline"] == 17
