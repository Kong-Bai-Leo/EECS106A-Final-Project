"""Offline pickup checks. Run with python -m unittest discover -s laptop/tests."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

LAPTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAPTOP))
import picker  # noqa: E402


class PickupTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(robot="", drive="", auto=True, holding=False, spill_at=None,
                               wipe_closer=4, carry_pan=90, grip_fractions=picker.GRIP_FRACTIONS)
        setup = json.loads((LAPTOP / "pick_setup.json").read_text())
        # No network polling or robot commands. Use the real calibration and arm path.
        with patch("picker.threading.Thread"):
            self.pk = picker.Picker(args, setup, None, Mock())
        self.pk.arm = Mock()
        self.pk.wheels = Mock()
        self.pk.record = Mock()
        self.clock = self.enterContext(patch("picker.time"))
        self.enterContext(patch("picker.log"))
        self.near = dict(src="yolo", grasp=self.pk.spot, edge_fwd=0.10, hidden=False)
        self.clear = [None] * 6

    def test_only_distinct_visible_frames_after_settling_count(self):
        image = np.full((32, 32, 3), 140, np.uint8)
        self.pk.camera.latest.return_value = (image, {"seq": 10}, 0, None)
        self.pk.note_rag(9, image, self.near)
        now = 0

        def stream(seconds):
            nonlocal now
            now += seconds
            if self.pk.measuring:
                # Repeated reads of an old image, two good frames and a blocked lens.
                self.pk.note_rag(10, image, self.near)
                self.pk.note_rag(11, image, None)
                self.pk.note_rag(12, None, None)
                self.pk.note_rag(13, np.zeros_like(image), None)
                self.pk.note_rag(14, image, self.near)

        self.clock.monotonic.side_effect = lambda: now
        self.clock.sleep.side_effect = stream
        self.assertEqual(self.pk._rag_frames(), [None, self.near])
        self.assertFalse(self.pk.measuring)

    def test_clear_view_passes_on_first_check(self):
        self.pk._rag_frames = Mock(return_value=self.clear)
        self.assertTrue(self.pk.check_pickup())
        self.pk._rag_frames.assert_called_once()
        self.assertEqual(self.pk.record.call_args.args[:2], ("pick_result", True))

    def test_incomplete_view_recovers_without_moving(self):
        self.pk._rag_frames = Mock(side_effect=[[None] * 5, self.clear])
        self.assertTrue(self.pk.check_pickup())
        self.assertEqual(self.pk._rag_frames.call_count, 2)
        self.assertEqual(self.pk.arm.mock_calls, [])
        self.assertEqual(self.pk.wheels.mock_calls, [])

    def test_frozen_frame_then_live_feed_needs_six_new_frames(self):
        image = np.full((32, 32, 3), 140, np.uint8)
        now, seq = 0.0, 10
        self.pk.camera.latest.side_effect = lambda: (image, {"seq": seq}, 0, None)

        def stream(seconds):
            nonlocal now, seq
            now += seconds
            if self.pk.measuring:
                # One exposure is served repeatedly until the stationary recheck.
                if seq == 10 or self.pk.camera.latest.call_count == 2:
                    seq += 1
                self.pk.note_rag(seq, image, None)

        self.clock.monotonic.side_effect = lambda: now
        self.clock.sleep.side_effect = stream
        self.assertTrue(self.pk.check_pickup())
        self.assertEqual(seq, 17)
        self.assertEqual([c.args[:2] for c in self.pk.record.call_args_list],
                         [("pick_check", None), ("pick_result", True)])

    def test_weak_evidence_then_confirmed_miss(self):
        self.pk._rag_frames = Mock(side_effect=[[self.near] * 2 + [None] * 4,
                                                [self.near] * 3 + [None] * 3])
        self.assertFalse(self.pk.check_pickup())
        self.assertEqual(self.pk._rag_frames.call_count, 2)
        self.assertEqual(self.pk.measured["found"], 3)

    def test_clipped_near_edge_preserves_retry(self):
        clipped = dict(self.near, hidden=True, grasp=self.pk.spot + [0.2, 0])
        self.pk._rag_frames = Mock(return_value=[clipped] * 4 + [None] * 2)
        self.assertFalse(self.pk.check_pickup())

    def test_ambiguous_evidence_neither_passes_nor_triggers_a_grasp(self):
        left = dict(self.near, grasp=self.pk.spot + [0, 0.2])
        right = dict(self.near, grasp=self.pk.spot - [0, 0.2])
        for name, frames in {
            "camera offline": [],
            "only two frames": [self.near] * 2,
            "intermittent detection": [self.near] * 2 + [None] * 4,
            "mask without a floor point": [dict(self.near, grasp=None)] * 6,
            "displaced rag": [left] * 6,
            "split detections": [left, right] * 3,
            "contradictory locations": [self.near, right] * 3,
        }.items():
            with self.subTest(name=name):
                self.pk.record.reset_mock()
                self.pk._rag_frames = Mock(return_value=frames)
                with self.assertRaisesRegex(picker.Failed, "pickup uncertain"):
                    self.pk.check_pickup()
                self.assertEqual(self.pk._rag_frames.call_count, 2)
                self.assertEqual([c.args[:2] for c in self.pk.record.call_args_list], [("pick_check", None)] * 2)

    def test_no_camera_during_approach_cannot_trigger_backup(self):
        distant = dict(self.near, grasp=self.pk.spot + [0.2, 0], edge_fwd=0.30)
        self.pk._rag_frames = Mock(side_effect=[[distant] * 6, [], [], []])
        self.pk.drive_step = Mock()
        with self.assertRaisesRegex(picker.Failed, "usable camera frames"):
            self.pk.approach()
        self.pk.drive_step.assert_called_once()
        self.assertGreater(self.pk.drive_step.call_args.args[1], 0)

    def test_lost_rag_with_a_working_camera_still_triggers_backup(self):
        distant = dict(self.near, grasp=self.pk.spot + [0.2, 0], edge_fwd=0.30)
        self.pk._rag_frames = Mock(side_effect=[[distant] * 6, self.clear, self.clear, self.clear,
                                                [self.near] * 6])
        self.pk.drive_step = Mock()
        self.assertTrue(self.pk.approach()["seen"])
        self.assertEqual(self.pk.drive_step.call_count, 2)
        self.pk.drive_step.assert_called_with("move", -0.10)

    def test_stop_request_cancels_check(self):
        self.pk.stop_requested = True
        self.pk.camera.latest.return_value = (None, {"seq": 10}, 0, None)
        self.clock.monotonic.return_value = 0.0
        with self.assertRaises(picker.Stopped):
            self.pk.check_pickup()
        self.assertFalse(self.pk.measuring)
        self.pk.record.assert_not_called()

    def run_sequence(self, batches):
        pk = self.pk
        pk.results.extend((n, None) for n in range(10))
        pk.arm_status = {"q_deg": [0, -103, 95, 45, 0, -62]}
        pk.drive_status = {"odom_age_s": 0.0}
        pk.arm.lower.return_value = None
        pk.arm.status.return_value = {"cmd_deg": [0, 67, -6, 44, 1, -15], "q_deg": [0, 67, -6, 44, 1, -69]}
        pk.spill_enabled = pk.spill_fixed = True
        pk.spill_odom = np.array([0.35, 0.09])
        pk.approach = Mock(return_value=self.near)
        pk._rag_frames = Mock(side_effect=batches)
        pk.go_to_spill = Mock()
        pk.wipe = Mock()
        pk.run()

    def test_timeout_stops_before_another_pick_or_return_trip(self):
        self.run_sequence([[], []])
        self.assertIn("STOPPED: pickup uncertain", self.pk.state)
        self.pk.approach.assert_called_once()
        self.pk.go_to_spill.assert_not_called()
        self.pk.wipe.assert_not_called()
        self.pk.wheels.stop.assert_called_once()

    def test_miss_then_clear_retries_once_and_continues(self):
        self.run_sequence([[self.near] * 6, self.clear])
        self.assertEqual(self.pk.approach.call_count, 2)
        self.pk.go_to_spill.assert_called_once()
        self.pk.wipe.assert_called_once()
        self.assertEqual(self.pk.phase, "done")

    def test_three_confirmed_misses_still_stop(self):
        self.run_sequence([[self.near] * 6] * 3)
        self.assertEqual(self.pk.approach.call_count, 3)
        self.assertEqual(self.pk.state, "gave up after 3 tries")
        self.pk.go_to_spill.assert_not_called()
        self.pk.wipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
