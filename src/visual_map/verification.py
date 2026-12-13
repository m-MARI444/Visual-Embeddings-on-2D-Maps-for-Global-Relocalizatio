"""Rank local scan alignments and look for global competitors."""

import ctypes as ct
from pathlib import Path
from sysconfig import get_config_var
from time import perf_counter

import cv2
import numpy as np

from .consensus import wrap_angle


def library(name):
    return Path(__file__).with_name("_" + name + get_config_var("EXT_SUFFIX"))


def window_table(scores, free, spans, pad):
    """Bottom-up, forward-looking square maxima shared by every scan.

    Round endpoint scores upward in float64 before quantizing. The free bit
    needs a separate maximum because its witness can be a different cell.
    Windows beyond the padded area are handled by plane zero in C++.
    """
    h, w = scores.shape
    table = np.empty((len(spans) + 1, h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    table[0].fill(255)
    endpoint = np.pad(np.ceil(scores[::-1].astype(np.float64) * 127).astype(np.uint8), pad)
    interior = np.pad(free[::-1].astype(np.uint8) * 128, pad)
    for plane, span in zip(table[1:], spans):
        kernel = np.ones((span, span), dtype=np.uint8)
        cv2.dilate(
            endpoint,
            kernel,
            dst=plane,
            anchor=(0, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        plane |= cv2.dilate(
            interior, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
    table.setflags(write=False)
    return table


class GlobalCheck:
    library_path = library("bound")

    def __init__(self, matcher, use_grid=True):
        self.matcher = matcher
        m = matcher.map2d
        self.side = 1 << (max(m.width, m.height) - 1).bit_length()
        if (
            not np.isfinite([m.x0, m.y0, m.resolution, matcher.two_sigma_sq]).all()
            or matcher.two_sigma_sq <= 0
            or m.yaw0 != 0
            or not matcher.use_free_space
            or self.side > 2048
            or not 0.01 <= m.resolution <= 1
            or max(abs(m.x0), abs(m.y0), m.width_m, m.height_m) > 1000
        ):
            raise ValueError("Unsupported geometry for native global search")
        self.lib = ct.CDLL(str(self.library_path))
        I, D, P = ct.c_int, ct.c_double, ct.c_void_p
        self.lib.exclude_v2.argtypes = [I, I, I, D, D, D, P, P, P, I, P, D, I, P, P, P, I, I]
        self.lib.exclude_v2.restype = I
        field = np.zeros((self.side, self.side), dtype=np.float32)
        field[: m.height, : m.width] = np.exp(-(m.edt_meters**2) / matcher.two_sigma_sq)
        self.levels = [np.ascontiguousarray(a) for a in matcher._max_pyramid(field)]
        self.ptrs = np.array([a.ctypes.data for a in self.levels], dtype=np.uintp)
        self.integral = np.ascontiguousarray(matcher._free_integral, dtype=np.int64)

        # Spans cover arbitrary rotations by rounding each window up. Larger
        # offsets or spans fall back to a score of one in the native code.
        self.spans = np.array(
            [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 32, 48], np.int32
        )
        self.spans.setflags(write=False)
        self.pad = min(576, max(m.width, m.height) + 50)
        self.table = (
            window_table(field[: m.height, : m.width], m.free_mask, self.spans, self.pad)
            if use_grid
            else None
        )

    def verify(self, pose, pts, limit=2000000):
        m = self.matcher.map2d
        pose = np.ascontiguousarray(pose, dtype=np.float64)
        pts = np.asarray(pts, dtype=np.float64)
        if (
            pose.shape != (3,)
            or pts.ndim != 2
            or pts.shape[1] != 2
            or len(pts) < 1
            or len(pts) > 1_000_000
            or not np.isfinite(pose).all()
            or not np.isfinite(pts).all()
            or not 1 <= limit <= 2**31 - 1
        ):
            return {"status": "INCOMPLETE", "reason": "invalid_input"}
        score = self.matcher.score_pose(*pose, pts)
        # Evaluate a spread of bearings first for faster rejection of poor boxes.
        pts = pts[np.random.default_rng(0).permutation(len(pts))]
        samples = np.ascontiguousarray(np.vstack([pts, *self.matcher._beam_samples(pts)]))
        if (
            not np.isfinite(score)
            or score < 0.15
            or np.max(np.abs(samples)) > 100
            or not np.isfinite(samples).all()
            or abs(pose[2]) > 10
        ):
            return {"status": "INCOMPLETE", "reason": "invalid_score_or_range"}
        result = np.zeros(4)
        start = perf_counter()
        flag = self.lib.exclude_v2(
            m.width,
            m.height,
            self.side,
            m.resolution,
            m.x0,
            m.y0,
            self.ptrs.ctypes.data,
            self.integral.ctypes.data,
            samples.ctypes.data,
            len(pts),
            pose.ctypes.data,
            score * 2 / 3,
            limit,
            result.ctypes.data,
            None if self.table is None else self.table.ctypes.data,
            self.spans.ctypes.data,
            len(self.spans),
            self.pad,
        )
        info = {
            "status": "INCOMPLETE",
            "evaluations": int(result[0]),
            "seconds": perf_counter() - start,
            "score": score,
            "reason": "budget",
        }
        if flag == 1:
            info.update(status="UNIQUE", reason="search_complete")
        elif flag == -1:
            alternative = result[1:]
            alt_score = self.matcher.score_pose(*alternative, pts)
            delta = alternative - pose
            distinct = np.hypot(*delta[:2]) > 0.40 or abs(wrap_angle(delta[2])) > np.radians(12.0)
            info.update(
                reason="unresolved_box",
                alternative=alternative.tolist(),
                alternative_score=alt_score,
            )
            if distinct and alt_score >= score * 2 / 3:
                info.update(status="AMBIGUOUS", reason="competitor")
        return info


def consistent(a, b):
    x, y, yaw = np.subtract(a, b)
    return np.hypot(x, y) <= 0.4 and abs(wrap_angle(yaw)) <= np.radians(12)


class RegionalSearch:
    def __init__(self, laser):
        self.laser = laser
        m = laser.map2d
        if m.yaw0 != 0 or not np.isclose(m.resolution, 0.05) or max(m.width, m.height) > 4096:
            raise ValueError("Expected axis-aligned 5 cm map")
        self.free = np.ascontiguousarray(m.free_mask[::-1], np.uint8)
        self.maps = np.stack(
            [
                np.rint(255 * np.exp(-0.5 * (m.edt_meters[::-1] / s) ** 2))
                for s in (0.24, 0.125, 0.08)
            ]
        ).astype(np.uint8, order="C")
        self.native = ct.CDLL(str(library("regions"))).region_seeds_v2
        P, I, D = ct.c_void_p, ct.c_int, ct.c_double
        self.native.argtypes = [P, P, I, I, P, I, D, I, I, D, D, P]
        self.native.restype = I

    def proposals(self, center, pts):
        m = self.laser.map2d
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or not 30 <= len(pts) <= 10000
            or not np.isfinite(pts).all()
            or np.max(abs(pts)) > 100
            or not np.isfinite(center).all()
        ):
            return []
        x, y = np.floor((np.asarray(center) - [m.x0, m.y0]) / m.resolution).astype(int)
        if not (0 <= x < m.width and 0 <= y < m.height):
            return []
        out = np.empty((3, 3), np.float64)
        count = self.native(
            self.free.ctypes.data,
            self.maps.ctypes.data,
            m.width,
            m.height,
            pts.ctypes.data,
            len(pts),
            m.resolution,
            int(x),
            int(y),
            *self.laser.laser_offset[:2],
            out.ctypes.data,
        )
        candidates = []
        for u, v, a in out[:count]:
            pose = [m.x0 + (u + 0.5) * m.resolution, m.y0 + (v + 0.5) * m.resolution, wrap_angle(a)]
            candidates.append((self.laser.score_pose(*pose, pts), pose))
        return candidates


def decide_region(candidates):
    if not candidates:
        return {"status": "empty", "pose": None}
    ranked = sorted(candidates, key=lambda v: -v[0])
    score, pose = ranked[0]
    competitor = max((s for s, p in ranked if not consistent(p, pose)), default=0.0)
    status = (
        "low_support" if score < 0.45 else ("competing" if score < 1.5 * competitor else "proposal")
    )
    return {"status": status, "score": score, "runner": competitor, "pose": pose}
