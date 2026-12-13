"""Scan preprocessing and free-space likelihood scoring."""

import numpy as np

from .grid import Map2D


class LidarScanMatcher:
    def __init__(
        self,
        map2d: Map2D,
        sigma_m: float = 0.08,
        min_range_m: float = 0.15,
        max_range_m: float = 25.0,
        laser_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        use_free_space: bool = True,
    ):
        """Initializes LidarScanMatcher.

        Args:
            map2d: Precomputed Map2D instance with metric distance transform.
            sigma_m: Gaussian likelihood standard deviation (matching tolerance in meters).
            min_range_m: Discard laser readings closer than this (sensor self-hits).
            max_range_m: Discard laser readings beyond this.
            laser_offset: (dx, dy, dyaw) extrinsic calibration from base_link to laser frame.
            use_free_space: Require five interior samples of each ray to lie in
                known free cells.
        """
        self.map2d = map2d
        self.sigma = float(sigma_m)
        self.two_sigma_sq = 2.0 * (self.sigma**2)
        self.min_range = float(min_range_m)
        self.max_range = float(max_range_m)
        self.laser_offset = [float(v) for v in laser_offset]
        self.use_free_space = bool(use_free_space)
        if (
            len(self.laser_offset) != 3
            or not np.isfinite(self.laser_offset).all()
            or np.max(np.abs(self.laser_offset)) > 100
        ):
            raise ValueError("Invalid laser offset")
        free = np.flipud(self.map2d.free_mask).astype(np.int64)
        self._free_integral = np.pad(free.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def prepare_scan_points(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        downsample_stride: int = 2,
        laser_offset: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Converts raw range and angle arrays into filtered 2D points (x, y) in the robot base frame.

        Args:
            ranges: (N,) metric range array.
            angles: (N,) beam angles in radians.
            downsample_stride: Subsample ratio to accelerate CPU processing.
            laser_offset: Optional (dx, dy, dyaw) extrinsic transform from base_link to laser.

        Returns:
            points_local: (M, 2) Cartesian points in robot base_link coordinates.
        """
        if np.ndim(ranges) != 1 or np.shape(ranges) != np.shape(angles) or downsample_stride < 1:
            raise ValueError("Expected matching one-dimensional scan arrays and a positive stride")
        r = np.asarray(ranges, dtype=np.float32)[::downsample_stride]
        a = np.asarray(angles, dtype=np.float32)[::downsample_stride]

        valid = np.isfinite(r) & np.isfinite(a) & (r >= self.min_range) & (r <= self.max_range)
        r_valid = r[valid]
        a_valid = a[valid]

        if len(r_valid) == 0:
            return np.empty((0, 2), dtype=np.float32)

        # 2D points in laser frame
        x_laser = r_valid * np.cos(a_valid)
        y_laser = r_valid * np.sin(a_valid)

        # Transform points from laser frame into robot base_link frame
        off = laser_offset if laser_offset is not None else self.laser_offset
        dx_l, dy_l, dyaw_l = off

        if dyaw_l != 0.0:
            c = np.cos(dyaw_l)
            s = np.sin(dyaw_l)
            x_base = dx_l + (x_laser * c - y_laser * s)
            y_base = dy_l + (x_laser * s + y_laser * c)
        else:
            x_base = dx_l + x_laser
            y_base = dy_l + y_laser

        return np.stack([x_base, y_base], axis=-1).astype(np.float32)

    def score_pose(self, x: float, y: float, yaw: float, points_local: np.ndarray) -> float:
        """Computes the correlative likelihood score of a single pose (x, y, yaw).

        Returns:
            score: Metric between 0.0 (total mismatch) and 1.0 (perfect wall alignment).
        """
        if len(points_local) == 0:
            return 0.0
        if self.use_free_space:
            # Use the same arithmetic as global-search witnesses before the
            # map's final float32 cell conversion.
            points_local = np.asarray(points_local, dtype=np.float64)

        # Robot origin must be in free space; if inside a solid wall, score is 0
        if not bool(self.map2d.is_free(x, y)):
            return 0.0

        # Transform local points to global map frame
        c = np.cos(yaw)
        s = np.sin(yaw)
        gx = x + (points_local[:, 0] * c - points_local[:, 1] * s)
        gy = y + (points_local[:, 0] * s + points_local[:, 1] * c)

        # Lookup distances to nearest permanent wall
        distances = self.map2d.lookup_distance(gx, gy)

        # Likelihood per beam: exp(-d^2 / (2 * sigma^2))
        likelihoods = np.exp(-(distances**2) / self.two_sigma_sq)
        if self.use_free_space:
            samples = self._beam_samples(points_local)
            sample_x = x + c * samples[:, :, 0] - s * samples[:, :, 1]
            sample_y = y + s * samples[:, :, 0] + c * samples[:, :, 1]
            likelihoods *= np.all(self.map2d.is_free(sample_x, sample_y), axis=0)
        return float(np.mean(likelihoods))

    def _beam_samples(self, points_local):
        """Five samples along physical laser rays, expressed in the base frame."""
        origin = np.asarray(self.laser_offset[:2], dtype=np.float64)
        fractions = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
        return origin + fractions[:, None, None] * (np.asarray(points_local)[None, :, :] - origin)

    @staticmethod
    def _max_pyramid(field):
        """Exact maxima over power-of-two squares, with arbitrary starting cells."""
        side = field.shape[0]
        pyramid = [field]
        half = 1
        while 2 * half <= side:
            previous = pyramid[-1]
            size = side - 2 * half + 1
            pyramid.append(
                np.maximum.reduce(
                    [
                        previous[:size, :size],
                        previous[half : half + size, :size],
                        previous[:size, half : half + size],
                        previous[half : half + size, half : half + size],
                    ]
                )
            )
            half *= 2
        return pyramid
