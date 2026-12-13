"""Single-scan relocalization. Return a pose only after the global check succeeds."""

from dataclasses import dataclass

from .laser import LidarScanMatcher
from .retrieval import Region
from .verification import GlobalCheck, RegionalSearch, decide_region


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    pose: tuple[float, float, float] | None
    regions: tuple[Region, ...]
    score: float
    evaluations: int


class Localizer:
    def __init__(self, index, grid, laser_offset):
        self.index = index
        if max(grid.width, grid.height) > 2048:
            raise ValueError("The verifier supports maps up to 2048 cells per side")
        self.laser = LidarScanMatcher(grid, laser_offset=laser_offset, use_free_space=True)
        self.regional = RegionalSearch(self.laser)
        self.verifier = GlobalCheck(self.laser)

    def locate(
        self,
        query,
        signature,
        ranges,
        angles,
        *,
        policy="rear_first",
        retry=False,
        valid=None,
        limit=2_000_000,
    ):
        """Angles are in radians. Only empty or weak searches may retry."""
        pts = self.laser.prepare_scan_points(ranges, angles)
        if not 30 <= len(pts) <= 10000:
            return Result("WITHHELD", "scan_size", None, (), 0.0, 0)
        cache = {}
        for k in [5, 20] if retry else [5]:
            regions = self.index.search(query, signature, policy, k, valid)
            proposals = []
            for r in regions:
                if r.node not in cache:
                    cache[r.node] = self.regional.proposals(r.xy, pts)
                proposals.extend(cache[r.node])
            decision = decide_region(proposals)
            if decision["status"] not in ("low_support", "empty"):
                break
        if decision["status"] != "proposal":
            return Result(
                "WITHHELD", decision["status"], None, tuple(regions), decision.get("score", 0.0), 0
            )
        check = self.verifier.verify(decision["pose"], pts, limit)
        pose = tuple(map(float, decision["pose"])) if check["status"] == "UNIQUE" else None
        return Result(
            check["status"],
            check["reason"],
            pose,
            tuple(regions),
            decision["score"],
            check.get("evaluations", 0),
        )
