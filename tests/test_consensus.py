import numpy as np

from visual_map.consensus import (
    RotationConsensusEngine,
    wrap_angle,
)


class TestRotationConsensus:
    def test_angle_wrapping(self):
        """Verifies angle wrapping to [-pi, +pi]."""
        assert np.isclose(wrap_angle(0.0), 0.0)
        assert np.isclose(wrap_angle(np.pi), -np.pi) or np.isclose(wrap_angle(np.pi), np.pi)
        assert np.isclose(wrap_angle(3 * np.pi), np.pi) or np.isclose(wrap_angle(3 * np.pi), -np.pi)
        assert np.isclose(wrap_angle(-3 * np.pi), -np.pi) or np.isclose(
            wrap_angle(-3 * np.pi), np.pi
        )
        assert np.isclose(wrap_angle(np.radians(370)), np.radians(10))

    def test_multi_step_rotation_consensus_locking(self):
        """Simulates an AMR performing an active 3-step in-place turn:

        At 0 deg, 45 deg, and 90 deg.
        Verifies that after 3 agreeing views, status transitions from ROTATING to LOCKED.
        """
        engine = RotationConsensusEngine(min_unique_angles=3, runner_up_margin=1.5)

        # True startup pose: (x = 2.0m, y = 3.0m, yaw = 10 deg = 0.1745 rad)
        gt_x, gt_y, gt_yaw = 2.0, 3.0, np.radians(10.0)

        # Step 0: Robot is at delta_theta = 0 deg
        # Sensor measures: (2.01, 2.99, 10 deg)
        engine.add_step_hypotheses(
            [{"x": gt_x + 0.01, "y": gt_y - 0.01, "yaw": gt_yaw, "weight": 20.0}],
            delta_theta_rad=0.0,
        )
        res0 = engine.evaluate_consensus()
        assert res0["status"] == "ROTATING"  # Only 1 view, cannot lock yet

        # Step 1: Robot rotated delta_theta = 45 deg
        # Sensor at this angle measures: yaw = gt_yaw + 45 deg
        engine.add_step_hypotheses(
            [
                {
                    "x": gt_x - 0.01,
                    "y": gt_y + 0.02,
                    "yaw": gt_yaw + np.radians(45.0),
                    "weight": 25.0,
                }
            ],
            delta_theta_rad=np.radians(45.0),
        )
        res1 = engine.evaluate_consensus()
        assert res1["status"] == "ROTATING"  # 2 views, still needs 1 more

        # Step 2: Robot rotated delta_theta = 90 deg
        # Sensor measures: yaw = gt_yaw + 90 deg
        engine.add_step_hypotheses(
            [
                {
                    "x": gt_x + 0.00,
                    "y": gt_y + 0.01,
                    "yaw": gt_yaw + np.radians(90.0),
                    "weight": 30.0,
                }
            ],
            delta_theta_rad=np.radians(90.0),
        )
        res2 = engine.evaluate_consensus()

        # Step 3 completes consensus -> LOCKED!
        assert res2["status"] == "LOCKED"
        best_x, best_y, best_yaw = res2["best_pose"]
        assert np.isclose(best_x, gt_x, atol=0.03)
        assert np.isclose(best_y, gt_y, atol=0.03)
        assert np.isclose(best_yaw, gt_yaw, atol=np.radians(1.0))
        assert res2["unique_viewpoints"] == 3

    def test_symmetrical_aliasing_safe_refusal(self):
        """Simulates an ambiguous environment (e.g. 2 identical bays).

        Both produce competing hypotheses across 3 rotation angles.
        Verifies that the engine returns AMBIGUOUS instead of falsely accepting!
        """
        engine = RotationConsensusEngine(min_unique_angles=3, runner_up_margin=1.5)

        # Two competing locations: Bay A (x=1.0, y=0.0) and Bay B (x=10.0, y=0.0)
        # Both receive equal evidence at each turn
        angles = [0.0, np.radians(45.0), np.radians(90.0)]
        for a in angles:
            engine.add_step_hypotheses(
                [
                    {"x": 1.0, "y": 0.0, "yaw": a, "weight": 20.0},  # Bay A
                    {"x": 10.0, "y": 0.0, "yaw": a, "weight": 19.5},  # Bay B (competitor)
                ],
                delta_theta_rad=a,
            )

        res = engine.evaluate_consensus()
        # Because runner-up weight is 19.5 vs winner 20.0 (margin < 1.5), it must NOT lock!
        assert res["status"] == "AMBIGUOUS"
        assert res["best_pose"] is None
        assert "Additional independent observations" in res["recommendation"]
