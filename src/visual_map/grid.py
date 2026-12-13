"""ROS-format occupancy maps, distance fields and synthetic ray casting."""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage


class Map2D:
    def __init__(
        self,
        grid: np.ndarray,
        resolution: float = 0.05,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        occupied_thresh: int = 50,
        free_thresh: int = 250,
    ):
        """Initializes Map2D.

        Args:
            grid: 2D uint8 numpy array (height, width).
                  Convention: 0 = occupied (wall), 254/255 = free space, 205 = unknown.
            resolution: Map resolution in meters per pixel.
            origin: (x0, y0, yaw0) world coordinates of the grid's bottom-left corner.
            occupied_thresh: Pixel values <= this are treated as occupied walls.
            free_thresh: Pixel values >= this are treated as free space.
        """
        self.grid = np.array(grid, dtype=np.uint8, copy=True)
        if (
            self.grid.ndim != 2
            or min(self.grid.shape) < 1
            or not np.isfinite(resolution)
            or resolution <= 0
            or not np.isfinite(origin).all()
        ):
            raise ValueError("Invalid grid dimensions, resolution or origin")
        if not 0 <= occupied_thresh < free_thresh <= 255:
            raise ValueError("Occupancy thresholds must be ordered")
        self.height, self.width = self.grid.shape
        self.resolution = float(resolution)
        self.x0, self.y0, self.yaw0 = [float(v) for v in origin]
        self.origin_x = self.x0
        self.origin_y = self.y0
        self.width_m = self.width * self.resolution
        self.height_m = self.height * self.resolution
        self.occupied_thresh = occupied_thresh
        self.free_thresh = free_thresh

        # Occupancy masks (205 is explicitly unknown in standard ROS maps, never free)
        self.wall_mask = self.grid <= occupied_thresh
        self.free_mask = (self.grid >= free_thresh) & (self.grid != 205)

        # Precompute Euclidean Distance Transform (metric distance in meters to nearest wall)
        # distance_transform_edt computes distance on zeros, so invert wall_mask (~wall_mask)
        edt_pixels = ndimage.distance_transform_edt(~self.wall_mask)
        self.edt_meters = (edt_pixels * self.resolution).astype(np.float32)

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "Map2D":
        """Loads a 2D map from a ROS map_server yaml specification."""
        yaml_p = Path(yaml_path).resolve()
        with open(yaml_p, "r") as f:
            meta = yaml.safe_load(f)

        res = float(meta["resolution"])
        orig = tuple(meta["origin"])

        img_file = meta["image"]
        img_p = yaml_p.parent / img_file if not Path(img_file).is_absolute() else Path(img_file)

        img = Image.open(img_p).convert("L")
        grid = np.array(img, dtype=np.uint8)

        # Mode handling: trinary or default
        # Standard ROS: occupied = 0 (dark), free = 254 (light)
        negate = int(meta.get("negate", 0))
        if negate:
            grid = 255 - grid

        occ_th = int(meta.get("occupied_thresh", 0.65) * 255)
        free_th = int(meta.get("free_thresh", 0.196) * 255)

        return cls(
            grid=grid,
            resolution=res,
            origin=orig,
            occupied_thresh=255 - occ_th,
            free_thresh=255 - free_th,
        )

    @classmethod
    def create_synthetic_room(
        cls,
        width_m: float = 10.0,
        height_m: float = 10.0,
        resolution: float = 0.05,
        wall_thickness_m: float = 0.2,
    ) -> "Map2D":
        """Generates a synthetic rectangular room with perimeter walls."""
        w_px = int(np.round(width_m / resolution))
        h_px = int(np.round(height_m / resolution))
        t_px = max(1, int(np.round(wall_thickness_m / resolution)))

        # 254 = free space
        grid = np.full((h_px, w_px), 254, dtype=np.uint8)

        # Perimeter walls (0 = occupied)
        grid[:t_px, :] = 0
        grid[-t_px:, :] = 0
        grid[:, :t_px] = 0
        grid[:, -t_px:] = 0

        # Origin placed at center
        x0 = -width_m / 2.0
        y0 = -height_m / 2.0
        return cls(grid=grid, resolution=resolution, origin=(x0, y0, 0.0))

    def world_to_grid(
        self, x: float | np.ndarray, y: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transforms world (x, y) meters to grid (col, row) pixel indices.

        ROS convention:
        - Origin (x0, y0, yaw0) specifies pose of map lower-left corner (col 0, row height-1).
        """
        x_arr = np.asarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        dx = x_arr - self.x0
        dy = y_arr - self.y0

        if self.yaw0 != 0.0:
            c = np.cos(self.yaw0)
            s = np.sin(self.yaw0)
            x_map = dx * c + dy * s
            y_map = -dx * s + dy * c
        else:
            x_map = dx
            y_map = dy

        col = np.floor(x_map / self.resolution).astype(np.int32)
        v = np.floor(y_map / self.resolution).astype(np.int32)
        row = (self.height - 1) - v

        return col, row

    def grid_to_world(
        self, col: int | np.ndarray, row: int | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transforms grid (col, row) pixel indices to world (x, y) meters."""
        c_arr = np.asarray(col, dtype=np.float32)
        r_arr = np.asarray(row, dtype=np.float32)

        v = (self.height - 1) - r_arr
        x_map = (c_arr + 0.5) * self.resolution
        y_map = (v + 0.5) * self.resolution

        if self.yaw0 != 0.0:
            c = np.cos(self.yaw0)
            s = np.sin(self.yaw0)
            x = self.x0 + x_map * c - y_map * s
            y = self.y0 + x_map * s + y_map * c
        else:
            x = self.x0 + x_map
            y = self.y0 + y_map

        return x, y

    def in_bounds(self, col: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Returns boolean mask of grid coordinates within map limits."""
        return (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)

    def lookup_distance(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Returns metric distance in meters to the nearest wall for given world coordinates.
        Points outside map bounds return 999.0m.
        """
        col, row = self.world_to_grid(x, y)
        valid = self.in_bounds(col, row)

        c_safe = np.clip(col, 0, self.width - 1)
        r_safe = np.clip(row, 0, self.height - 1)

        distances = self.edt_meters[r_safe, c_safe]
        return np.where(valid, distances, 999.0).astype(np.float32)

    def is_free(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Returns boolean mask of whether world (x, y) points lie in free floor space."""
        col, row = self.world_to_grid(x, y)
        valid = self.in_bounds(col, row)

        c_safe = np.clip(col, 0, self.width - 1)
        r_safe = np.clip(row, 0, self.height - 1)

        is_free_grid = self.free_mask[r_safe, c_safe]
        return valid & is_free_grid

    def is_wall_or_near_wall(
        self, x: float | np.ndarray, y: float | np.ndarray, buffer_m: float = 0.15
    ) -> np.ndarray:
        """Returns True if world (x, y) is on or within buffer_m of a permanent wall."""
        dist = self.lookup_distance(x, y)
        return dist <= buffer_m

    def raycast(
        self,
        x: float,
        y: float,
        yaw: float,
        angles: np.ndarray | None = None,
        max_range: float = 20.0,
        step_m: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulates 2D LiDAR raycast from robot pose (x, y, yaw).

        Args:
            x, y, yaw: Robot 2D pose in global world coordinates (yaw in radians).
            angles: Array of laser beam angles relative to robot heading in radians.
                    Default: 360 rays from -pi to +pi (1 deg resolution).
            max_range: Maximum laser range in meters.
            step_m: Ray marching step in meters (defaults to 0.5 * resolution).

        Returns:
            ranges: 1D array of metric range measurements per angle.
            endpoints: (N, 2) array of hit points in world coordinates (x, y).
        """
        if angles is None:
            angles = np.linspace(-np.pi, np.pi, 360, endpoint=False, dtype=np.float32)
        else:
            angles = np.asarray(angles, dtype=np.float32)

        if step_m is None:
            step_m = self.resolution * 0.5

        len(angles)
        beam_headings = yaw + angles

        # Precompute ray unit vectors
        cos_b = np.cos(beam_headings)
        sin_b = np.sin(beam_headings)

        # Distance steps along rays
        steps = np.arange(step_m, max_range + step_m, step_m, dtype=np.float32)
        len(steps)

        # Compute (n_rays, n_steps) query points
        # X: (n_rays, n_steps)
        qx = x + np.outer(cos_b, steps)
        qy = y + np.outer(sin_b, steps)

        # Lookup distances to wall for all query points
        cols, rows = self.world_to_grid(qx, qy)
        inb = self.in_bounds(cols, rows)

        cols_safe = np.clip(cols, 0, self.width - 1)
        rows_safe = np.clip(rows, 0, self.height - 1)

        # A ray hits when it encounters a wall cell or leaves map bounds
        is_hit = (~inb) | (self.wall_mask[rows_safe, cols_safe])

        # Find first hit index for each ray
        # np.argmax on boolean returns index of first True
        any_hit = np.any(is_hit, axis=1)
        first_hit_idx = np.argmax(is_hit, axis=1)

        ranges = np.where(any_hit, steps[first_hit_idx], max_range).astype(np.float32)

        # Compute endpoints
        endpoints = np.stack([x + ranges * cos_b, y + ranges * sin_b], axis=-1)

        return ranges, endpoints
