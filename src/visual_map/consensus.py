"""Estimate a common starting pose from multiple observation headings."""

import numpy as np


def wrap_angle(angle_rad: float) -> float:
    """Wraps an angle to [-pi, +pi]."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


class HypothesisCluster:
    def __init__(self, x: float, y: float, yaw: float, weight: float, source_angle: float):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.total_weight = weight
        # Set of discrete rotation angles that contributed to this cluster
        self.contributing_angles: list[float] = [source_angle]

    def distance_to(self, x: float, y: float, yaw: float) -> tuple[float, float]:
        """Returns (translation_distance_m, heading_difference_deg)."""
        dist_m = float(np.sqrt((self.x - x) ** 2 + (self.y - y) ** 2))
        yaw_diff_deg = float(np.degrees(abs(wrap_angle(self.yaw - yaw))))
        return dist_m, yaw_diff_deg

    def add_hypothesis(self, x: float, y: float, yaw: float, weight: float, source_angle: float):
        """Updates cluster centroid with inlier-weighted average."""
        w_new = self.total_weight + weight
        self.x = (self.x * self.total_weight + x * weight) / w_new
        self.y = (self.y * self.total_weight + y * weight) / w_new

        # Circular mean for yaw
        sin_avg = self.total_weight * np.sin(self.yaw) + weight * np.sin(yaw)
        cos_avg = self.total_weight * np.cos(self.yaw) + weight * np.cos(yaw)
        self.yaw = float(np.arctan2(sin_avg, cos_avg))

        self.total_weight = w_new
        self.contributing_angles.append(source_angle)

    @property
    def num_unique_angles(self) -> int:
        """Counts how many distinct rotation viewpoints (>= 25 deg apart) contributed."""
        if not self.contributing_angles:
            return 0
        min_sep = np.radians(25.0)
        representatives: list[float] = []
        for a in self.contributing_angles:
            if all(abs(wrap_angle(a - r)) >= min_sep for r in representatives):
                representatives.append(a)
        return len(representatives)


class RotationConsensusEngine:
    def __init__(
        self,
        cluster_pos_tol_m: float = 0.40,
        cluster_yaw_tol_deg: float = 12.0,
        min_unique_angles: int = 3,
        runner_up_margin: float = 1.50,
    ):
        """Initializes RotationConsensusEngine.

        Args:
            cluster_pos_tol_m: Max translation distance to merge into same cluster.
            cluster_yaw_tol_deg: Max heading distance in degrees to merge into same cluster.
            min_unique_angles: Minimum distinct viewpoints required to lock pose.
            runner_up_margin: Score winner must exceed runner-up by this multiplier.
        """
        self.cluster_pos_tol = cluster_pos_tol_m
        self.cluster_yaw_tol = cluster_yaw_tol_deg
        self.min_unique_angles = min_unique_angles
        self.margin = runner_up_margin

        self.clusters: list[HypothesisCluster] = []

    def reset(self):
        """Resets consensus clusters for a fresh cold-start session."""
        self.clusters.clear()

    def add_step_hypotheses(
        self,
        hypotheses: list[dict],
        delta_theta_rad: float,
        delta_xy_m: tuple[float, float] | None = None,
    ):
        """Ingests hypotheses from a rotation step and projects back to the startup pose.

        Args:
            hypotheses: List of dicts, each containing:
                        {'x': float, 'y': float, 'yaw': float, 'weight': float}
            delta_theta_rad: Robot relative yaw displacement since power-on (from odom/gyro).
            delta_xy_m: Optional (dx_local, dy_local) relative displacement since power-on in startup body frame.
        """
        for hyp in hypotheses:
            x_i = float(hyp["x"])
            y_i = float(hyp["y"])
            yaw_i = float(hyp["yaw"])
            weight = float(hyp.get("weight", 1.0))
            if weight <= 0 or not np.isfinite([x_i, y_i, yaw_i, weight, delta_theta_rad]).all():
                raise ValueError("Expected a finite pose and positive weight")

            # Back-project heading to initial power-on frame
            yaw_start = wrap_angle(yaw_i - delta_theta_rad)

            # Back-project planar translation if odometry displacement is provided
            if delta_xy_m is not None:
                dx_local, dy_local = delta_xy_m
                c_start = np.cos(yaw_start)
                s_start = np.sin(yaw_start)
                # T_start = T_step * inv(T_rel)
                x_start = x_i - (c_start * dx_local - s_start * dy_local)
                y_start = y_i - (s_start * dx_local + c_start * dy_local)
            else:
                x_start = x_i
                y_start = y_i

            # Find matching cluster
            matched = False
            for cl in self.clusters:
                d_m, d_deg = cl.distance_to(x_start, y_start, yaw_start)
                if d_m <= self.cluster_pos_tol and d_deg <= self.cluster_yaw_tol:
                    cl.add_hypothesis(x_start, y_start, yaw_start, weight, delta_theta_rad)
                    matched = True
                    break

            if not matched:
                self.clusters.append(
                    HypothesisCluster(x_start, y_start, yaw_start, weight, delta_theta_rad)
                )

    def evaluate_consensus(self) -> dict:
        """Check the distinct heading count and the margin over rival clusters.

        Returns:
            Dict containing:
              - 'status': 'LOCKED' | 'ROTATING' | 'AMBIGUOUS'
              - 'best_pose': (x, y, yaw) or None
              - 'confidence': float
              - 'details': debug info
        """
        if not self.clusters:
            return {
                "status": "ROTATING",
                "best_pose": None,
                "confidence": 0.0,
                "details": "No hypotheses",
            }

        # Sort clusters by total weight descending
        sorted_clusters = sorted(self.clusters, key=lambda c: c.total_weight, reverse=True)
        winner = sorted_clusters[0]

        # Find best distinct runner-up (any cluster outside merging tolerance is a competitor)
        runner_up: HypothesisCluster | None = None
        for cand in sorted_clusters[1:]:
            d_m, d_deg = winner.distance_to(cand.x, cand.y, cand.yaw)
            if d_m > self.cluster_pos_tol or d_deg > self.cluster_yaw_tol:
                runner_up = cand
                break

        unique_views = winner.num_unique_angles
        score_winner = winner.total_weight
        score_runner = runner_up.total_weight if runner_up is not None else 0.0

        # Check safety margin
        has_safe_margin = runner_up is None or (score_winner >= self.margin * score_runner)
        has_sufficient_views = unique_views >= self.min_unique_angles

        if has_sufficient_views and has_safe_margin:
            # Heuristic confidence is not a calibrated probability.
            # Uncompeted single candidates must not report 1.0 confidence (capped at 0.85).
            # When competitors exist, confidence is bounded by winning margin.
            if score_runner == 0.0:
                confidence = 0.85
            else:
                confidence = float(min(0.95, max(0.50, 1.0 - score_runner / score_winner)))
            return {
                "status": "LOCKED",
                "best_pose": (winner.x, winner.y, winner.yaw),
                "confidence": confidence,
                "winner_weight": score_winner,
                "runner_up_weight": score_runner,
                "unique_viewpoints": unique_views,
            }
        elif has_sufficient_views and not has_safe_margin:
            # Symmetrical environment / Perceptual aliasing detected!
            return {
                "status": "AMBIGUOUS",
                "best_pose": None,
                "confidence": 0.0,
                "winner_weight": score_winner,
                "runner_up_weight": score_runner,
                "unique_viewpoints": unique_views,
                "recommendation": "Additional independent observations required",
            }
        else:
            # Promising, but needs more rotation angles to be certain
            return {
                "status": "ROTATING",
                "best_pose": (winner.x, winner.y, winner.yaw),
                "confidence": float(unique_views / self.min_unique_angles),
                "winner_weight": score_winner,
                "runner_up_weight": score_runner,
                "unique_viewpoints": unique_views,
            }
