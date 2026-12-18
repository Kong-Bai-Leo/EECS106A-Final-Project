"""Offline checks for the taught path, robot command loop and simulated pickup sequence."""
import io
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm_path import kinematics  # noqa: E402

kinematics()  # load the robot module path and serial SDK stand-in, without opening hardware
import tag_follow  # noqa: E402
from arm_trajectory import JointTrajectory, parse_path  # noqa: E402
from compare_trajectories import Simulation, motion, wipe_trace  # noqa: E402
from robot_link import Arm, Failed, Stopped  # noqa: E402
from turtlebot_swift import drive  # noqa: E402


class TrajectoryTests(unittest.TestCase):
    def test_bounds_waypoints_and_velocity_at_reversals(self):
        poses = np.array([[0, 0, 0], [23, -2, 5], [25, -11, 4], [10, -24, 4]], float)
        path = JointTrajectory(poses[0], poses[1:], 20)
        for i, dt in enumerate(np.diff(path.times)):
            a, b = poses[i:i + 2]
            samples = np.array([a, *[path.step(dt / 500) for _ in range(500)]])
            np.testing.assert_allclose(samples[-1], b, atol=1e-9)
            self.assertTrue((samples >= np.minimum(a, b) - 1e-9).all())
            self.assertTrue((samples <= np.maximum(a, b) + 1e-9).all())
            speed = np.diff(samples, axis=0) * 500 / dt
            self.assertLessEqual(abs(speed).max(), 20 + 1e-8)
            np.testing.assert_allclose(speed[0], path.v[i], atol=0.001)
            np.testing.assert_allclose(speed[-1], path.v[i + 1], atol=0.001)
        self.assertGreater(path.v[1, 0], 0)
        self.assertEqual(path.v[2, 0], 0)
        np.testing.assert_array_equal(path.step(1), poses[-1])

    def test_path_requires_valid_poses_and_one_gripper_target(self):
        for parts in (["20"], ["25", "0,0,0"], ["nan", "0,0,0,0,0,0"],
                      ["20", "0,nan,0,0,0,0"], ["20", "0,0,0,0,0,-60", "0,0,0,0,0,-15"]):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                parse_path(parts)

    def test_same_cleaning_task_lower_acceleration_and_jerk(self):
        before, after = [Simulation("clear spot", smooth=s).run() for s in (False, True)]
        self.assertTrue(after.pk.state.startswith("DONE"))
        self.assertEqual(after.wipes, 4)
        np.testing.assert_allclose(before.closed, after.closed)
        np.testing.assert_allclose(before.drops, after.drops)
        self.assertEqual([c[1:] for c in before.commands], [c[1:] for c in after.commands])
        for section in (wipe_trace, lambda run: run.trace[:, [0, 4, 5, 6, 7, 8]]):
            old, new = section(before), section(after)
            np.testing.assert_allclose(np.ptp(new[:, 1:], axis=0), np.ptp(old[:, 1:], axis=0), atol=0.01)
            v0, a0, j0, rms0 = motion(old)
            v, a, j, rms = motion(new)
            self.assertAlmostEqual(v, v0)
            self.assertLess(a, a0)
            self.assertLess(j, j0)
            self.assertLess(rms, rms0)


class ArmServerTests(unittest.TestCase):
    # A round trip has the same initial and final command.
    path = "path/25/-18,0,0,0,0,0/18,0,0,0,0,0/0,0,0,0,0,0"

    def setUp(self):
        self.enterContext(patch.object(tag_follow, "log"))
        self.driving = self.enterContext(patch.object(tag_follow, "wheels_moving", return_value=False))
        app = self.app = tag_follow.App.__new__(tag_follow.App)
        vars(app).update(lock=threading.RLock(), mode="hold", torque_on=True, speed=0.2,
                         q_cmd=np.zeros(6), q_now=np.zeros(6), q_target=np.zeros(6), path_id=0,
                         path_goals=None, trajectory=None, lim=np.tile([-2., 2.], (6, 1)),
                         arm=SimpleNamespace(names=[]), cam=SimpleNamespace(reconnects=0),
                         calib=None, samples=[], fps=0, arm_hz=30, health="", tags={},
                         grip_tag=0, target_id=None, standoff=0, goal_text="", message="")

    def test_round_trip_cannot_finish_early(self):
        app = self.app
        self.assertEqual(app.command(self.path), 1)
        self.assertFalse(app.status()["arrived"])
        for _ in range(150):
            prev = app.q_cmd.copy()
            app.advance_command(1 / tag_follow.CONTROL_HZ)
            self.assertLessEqual(np.max(abs(app.q_cmd - prev)), np.radians(25 / tag_follow.CONTROL_HZ) + 1e-9)
            self.assertEqual(app.status()["arrived"], app.trajectory.index == 3)
        self.assertTrue(app.status()["arrived"])
        np.testing.assert_array_equal(app.q_cmd, np.zeros(6))

    def test_wheel_interlock_hold_and_new_pose(self):
        app = self.app
        self.driving.return_value = True
        self.assertIsNone(app.command(self.path))
        self.assertEqual(app.mode, "hold")
        self.driving.return_value = False
        app.command(self.path)
        app.advance_command(0.3)
        stopped = app.q_cmd.copy()
        app.command("hold")
        app.advance_command(1.0)
        np.testing.assert_array_equal(app.q_cmd, stopped)
        self.assertIsNone(app.status()["path_id"])
        app.command(self.path)
        app.command("pose/0,0,0,0,0,0/25")
        app.advance_command(1.0)
        np.testing.assert_array_equal(app.q_cmd, np.zeros(6))

    def test_base_waits_for_a_path_that_ends_folded(self):
        rest = [0, -103, 95, 45, 0, -62]
        status = dict(mode="move", path_id=2, q_deg=rest, target_deg=rest, arrived=False)
        with patch.object(drive.urllib.request, "urlopen", side_effect=lambda *a, **kw:
                          io.BytesIO(json.dumps(status).encode())):
            self.assertFalse(drive.arm_check()[0])
            status["arrived"] = True
            self.assertTrue(drive.arm_check()[0])

    @patch("robot_link.time.sleep")
    @patch("robot_link.get_json")
    def test_late_poll_reports_all_crossed_poses_once(self, request, sleep):
        arm = Arm("http://test", lambda: False, print)
        request.side_effect = [{"path_started": 5}, *[
            dict(mode="move", path_id=5, path_index=i, arrived=i == 4) for i in [1, 1, 3, 4]]]
        reported = []
        arm.move_path([[0] * 6] * 4, 25, [0] * 6, reported.append)
        self.assertEqual(reported, [1, 2, 3, 4])

    @patch("robot_link.time.sleep")
    @patch("robot_link.get_json")
    def test_client_stop_and_refused_path(self, request, sleep):
        stops = iter([False, True])
        arm = Arm("http://test", lambda: next(stops), print)
        request.return_value = {"path_started": 1}
        with self.assertRaises(Stopped):
            arm.move_path([[0] * 6], 25, [0] * 6)
        request.assert_called_with("http://test/cmd/hold")
        arm.stop_requested = lambda: False
        request.return_value = {"message": "moving"}
        with self.assertRaisesRegex(Failed, "moving"):
            arm.move_path([[0] * 6], 25, [0] * 6)
