"""Offline pickup checks. Run with python -m unittest discover -s laptop/tests."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

LAPTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAPTOP))
import picker  # noqa: E402


def batch(detections, contrast=30.0):
    return [picker.RagFrame(i, found, contrast) for i, found in enumerate(detections, 1)]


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
        self.odom = dict(x=0.0, y=0.0, yaw_deg=0.0)
        self.pk.wheels.status.return_value = dict(moving=False, odom_age_s=0.0, odom=self.odom)
        self.pk.record = Mock()
        self.clock = self.enterContext(patch("picker.time"))
        self.enterContext(patch("picker.log"))
        self.near = dict(src="yolo", grasp=self.pk.spot, edge_fwd=0.10, hidden=False)
        self.clear = batch([None] * 6, contrast=4.0)
        self.miss = batch([self.near] * 6)
        self.reference = 30.0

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
        self.assertEqual([(f.seq, f.found) for f in self.pk._rag_frames()], [(11, None), (14, self.near)])
        self.assertFalse(self.pk.measuring)

    def test_clear_view_needs_confirmation(self):
        self.pk._rag_frames = Mock(return_value=self.clear)
        self.assertTrue(self.pk.check_pickup(self.reference))
        self.assertEqual(self.pk._rag_frames.call_count, 2)
        self.assertEqual([c.args[:2] for c in self.pk.record.call_args_list],
                         [("pick_confirm", None), ("pick_result", True)])

    def test_six_false_negatives_cannot_skip_a_retry(self):
        for contrast in (4.0, 30.0):
            with self.subTest(contrast=contrast):
                self.pk._rag_frames = Mock(side_effect=[batch([None] * 6, contrast), self.miss])
                self.assertFalse(self.pk.check_pickup(self.reference))
                self.assertEqual(self.pk._rag_frames.call_count, 2)
                self.assertEqual(self.pk.record.call_args.args[:2], ("pick_result", False))

    def test_uncertain_batch_resets_clear_streak(self):
        self.pk._rag_frames = Mock(side_effect=[self.clear, [], self.clear, self.miss])
        self.assertFalse(self.pk.check_pickup(self.reference))
        self.assertEqual(self.pk._rag_frames.call_count, 4)

    def test_no_clearance_without_a_drop_to_floor_contrast(self):
        for reference, after in [(20, None), (16, 9), (40, 12), (30, 30)]:
            with self.subTest(reference=reference, after=after):
                self.pk._rag_frames = Mock(return_value=batch([None] * 6, after))
                with self.assertRaisesRegex(picker.Failed, "pickup uncertain"):
                    self.pk.check_pickup(reference)
                self.assertEqual(self.pk._rag_frames.call_count, 2)

    def test_contradictory_or_blinded_view_cannot_trigger_another_grasp(self):
        for contrast in (4.0, None):
            with self.subTest(contrast=contrast):
                self.pk._rag_frames = Mock(return_value=batch([self.near] * 6, contrast))
                with self.assertRaisesRegex(picker.Failed, "pickup uncertain"):
                    self.pk.check_pickup(self.reference)

    def test_unusable_exposures_are_not_clear_floor(self):
        for level in (0, 140, 255):
            image = np.full((480, 640, 3), level, np.uint8)
            self.assertIsNone(picker.pickup_contrast(image, (311, 271)))

    def test_recorded_views_with_detector_suppressed(self):
        # Test image evidence on other recordings. Repeat the snapshots to isolate
        # contrast, without claiming these are consecutive real camera exposures.
        for run, before, after, looks_clear in [
            ("2026-12-07_202502", 33, 47, True),  # wood floor
            ("2026-12-09_222907", 20, 37, False),  # rag displaced to one side
            ("2026-12-09_230051", 49, 63, False),  # cloth still obstructs the view
            ("2026-12-09_233255", 29, 44, True),  # white floor
        ]:
            with self.subTest(run=run):
                folder = LAPTOP.parent / "demo_runs" / run
                events = {e["n"]: e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines())}
                contrasts = []
                for index in (before, after):
                    image = cv2.imread(str(folder / events[index]["raw"]))
                    self.assertIsNotNone(image)
                    contrasts.append(picker.pickup_contrast(image, self.pk.setup["spot"]["pixel"]))
                samples = batch([None] * 6, contrasts[1])
                self.pk._rag_frames = Mock(side_effect=[batch([self.near] * 3, contrasts[0]), samples, samples])
                reference = self.pk._pickup_reference()
                if looks_clear:
                    self.assertTrue(self.pk.check_pickup(reference))
                else:
                    with self.assertRaisesRegex(picker.Failed, "pickup uncertain"):
                        self.pk.check_pickup(reference)

    def test_missing_or_flat_reference_stops_before_unfolding(self):
        for frames in ([], self.clear[:3], batch([self.near] * 3, None)):
            with self.subTest(frames=frames):
                self.pk._rag_frames = Mock(return_value=frames)
                self.pk.confirm = Mock()
                with self.assertRaisesRegex(picker.Failed, "unreliable pickup reference"):
                    self.pk.pick(self.near, 1)
                self.assertEqual(self.pk.arm.mock_calls, [])

    def test_incomplete_view_recovers_without_moving(self):
        self.pk._rag_frames = Mock(side_effect=[self.clear[:5], self.clear, self.clear])
        self.assertTrue(self.pk.check_pickup(self.reference))
        self.assertEqual(self.pk._rag_frames.call_count, 3)
        self.assertEqual(self.pk.arm.mock_calls, [])
        self.assertEqual(self.pk.wheels.mock_calls, [])

    def test_frozen_frame_then_live_feed_needs_two_fresh_batches(self):
        image = np.full((480, 640, 3), 140, np.uint8)
        image[:, ::2] += 6
        now, seq = 0.0, 10
        self.pk.camera.latest.side_effect = lambda: (image, {"seq": seq}, 0, None)

        def stream(seconds):
            nonlocal now, seq
            now += seconds
            if self.pk.measuring:
                # One exposure is served repeatedly until the stationary recheck.
                if seq == 10 or self.pk.camera.latest.call_count >= 2:
                    seq += 1
                self.pk.note_rag(seq, image, None)

        self.clock.monotonic.side_effect = lambda: now
        self.clock.sleep.side_effect = stream
        self.assertTrue(self.pk.check_pickup(self.reference))
        self.assertEqual(seq, 23)
        self.assertEqual([c.args[:2] for c in self.pk.record.call_args_list],
                         [("pick_check", None), ("pick_confirm", None), ("pick_result", True)])

    def test_weak_evidence_then_confirmed_miss(self):
        self.pk._rag_frames = Mock(side_effect=[batch([self.near] * 2 + [None] * 4),
                                                batch([self.near] * 3 + [None] * 3)])
        self.assertFalse(self.pk.check_pickup(self.reference))
        self.assertEqual(self.pk._rag_frames.call_count, 2)
        self.assertEqual(self.pk.measured["found"], 3)

    def test_clipped_near_edge_preserves_retry(self):
        clipped = dict(self.near, hidden=True, grasp=self.pk.spot + [0.2, 0])
        self.pk._rag_frames = Mock(return_value=batch([clipped] * 4 + [None] * 2))
        self.assertFalse(self.pk.check_pickup(self.reference))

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
                self.pk._rag_frames = Mock(return_value=batch(frames))
                with self.assertRaisesRegex(picker.Failed, "pickup uncertain"):
                    self.pk.check_pickup(self.reference)
                self.assertEqual(self.pk._rag_frames.call_count, 2)
                self.assertEqual([c.args[:2] for c in self.pk.record.call_args_list], [("pick_check", None)] * 2)

    def test_no_camera_during_approach_cannot_trigger_backup(self):
        distant = dict(self.near, grasp=self.pk.spot + [0.2, 0], edge_fwd=0.30)
        self.pk._rag_frames = Mock(side_effect=[batch([distant] * 6), [], [], []])
        self.pk.drive_step = Mock()
        with self.assertRaisesRegex(picker.Failed, "usable camera frames"):
            self.pk.approach()
        self.pk.drive_step.assert_called_once()
        self.assertGreater(self.pk.drive_step.call_args.args[1], 0)

    def test_lost_rag_with_a_working_camera_still_triggers_backup(self):
        distant = dict(self.near, grasp=self.pk.spot + [0.2, 0], edge_fwd=0.30)
        self.pk._rag_frames = Mock(side_effect=[batch([distant] * 6), self.clear, self.clear, self.clear,
                                                self.miss])
        self.pk.drive_step = Mock()
        self.assertTrue(self.pk.approach()["seen"])
        self.assertEqual(self.pk.drive_step.call_count, 2)
        self.pk.drive_step.assert_called_with("move", -0.10)

    def test_stop_request_cancels_check(self):
        self.pk.stop_requested = True
        self.pk.camera.latest.return_value = (None, {"seq": 10}, 0, None)
        self.clock.monotonic.return_value = 0.0
        with self.assertRaises(picker.Stopped):
            self.pk.check_pickup(self.reference)
        self.assertFalse(self.pk.measuring)
        self.pk.record.assert_not_called()

    def test_origin_uses_pose_before_last_blind_move_and_never_changes(self):
        pk = self.pk
        pk.spill_enabled = True
        self.odom.update(x=0.7, y=-0.4, yaw_deg=90.0)
        grasp = pk.spot + [0.04, 0.0]
        pk._rag_frames = Mock(return_value=batch([dict(self.near, grasp=grasp, edge_fwd=0.14)] * 6))
        pk.drive_step = Mock(side_effect=lambda kind, step: self.odom.update(y=self.odom["y"] + step))
        self.assertIn("blind_m", pk.approach())
        pk.drive_step.assert_called_once()
        expected = [0.7 - grasp[1], -0.4 + picker.CAMERA_AHEAD_M + grasp[0]]
        pk.remember_rag_origin(pk.spot + [0.20, 0.05])
        np.testing.assert_allclose(pk.labels()["rag_origin_odom_m"], expected)

    def test_no_return_without_pickup_and_saved_origin(self):
        with self.assertRaisesRegex(picker.Failed, "checked pickup"):
            self.pk.go_to_rag_origin()
        self.pk.holding = True
        with self.assertRaisesRegex(picker.Failed, "no original"):
            self.pk.go_to_rag_origin()
        self.pk.wheels.step.assert_not_called()

    def test_invalid_odom_blocks_return_before_motion(self):
        pk = self.pk
        pk.holding = True
        pk.rag_origin_odom = np.array([0.6, 0.3])
        for invalid in (dict(moving=True), dict(odom_age_s=0.51), dict(odom_age_s=None),
                        dict(odom=None), dict(odom={}), dict(odom=dict(self.odom, yaw_deg=np.nan))):
            with self.subTest(invalid=invalid):
                status = dict(moving=False, odom_age_s=0.01, odom=self.odom)
                pk.wheels.status.return_value = {**status, **invalid}
                with self.assertRaisesRegex(picker.Failed, "fresh odometry"):
                    pk.go_to_rag_origin()
        pk.wheels.step.assert_not_called()
        pk.arm.move.assert_not_called()

    def test_position_rechecked_before_final_release(self):
        pk = self.pk
        pk.holding = True
        pk.rag_origin_odom = picker.camera_to_odom(self.odom, pk.rag_spot)
        status = pk.wheels.status.return_value
        pk.wheels.status.side_effect = [status, dict(status, odom=dict(self.odom, x=0.08))]
        with self.assertRaisesRegex(picker.Failed, "no longer in reach"):
            pk.place_rag(pk.rag_spot, wipe=False)
        self.assertTrue(pk.holding)
        self.assertTrue(pk.arm.move.called)
        self.assertTrue(all(c.args[0][-1] != pk.setup["gripper_deg"]["open"] for c in pk.arm.move.call_args_list))
        pk.arm.rest.assert_not_called()

    def run_sequence(self, batches, *, spill_enabled=True):
        pk = self.pk
        pk.results.extend(picker.RagFrame(n, None, None) for n in range(10))
        pk.arm_status = {"q_deg": [0, -103, 95, 45, 0, -62]}
        pk.drive_status = {"odom_age_s": 0.0}
        pk.arm.lower.return_value = None
        pk.arm.status.return_value = {"cmd_deg": [0, 67, -6, 44, 1, -15], "q_deg": [0, 67, -6, 44, 1, -69]}
        pk.spill_enabled = pk.spill_fixed = spill_enabled
        pk.spill_odom = np.array([0.35, 0.09])
        pk.measure = Mock(return_value=dict(self.near, seen=True, found=6, frames=6))
        pk.approach = Mock(wraps=pk.approach)
        pk._pickup_reference = Mock(return_value=self.reference)
        pk._rag_frames = Mock(side_effect=batches)
        pk.go_to_spill = Mock(return_value=pk.rag_spot)
        pk.wipe = Mock(wraps=pk.wipe)

        def forward(kind, amount):
            self.assertEqual(kind, "move")
            self.odom["x"] += amount
            return dict(done=amount, result="done")

        pk.wheels.step.side_effect = forward
        pk.run()

    def test_timeout_stops_before_another_pick_or_return_trip(self):
        self.run_sequence([[], []])
        self.assertIn("STOPPED: pickup uncertain", self.pk.state)
        self.pk.approach.assert_called_once()
        self.pk.go_to_spill.assert_not_called()
        self.pk.wipe.assert_not_called()
        self.pk.wheels.stop.assert_called_once()

    def test_miss_then_clear_retries_once_then_wipes_repicks_and_returns(self):
        self.run_sequence([self.miss, self.clear, self.clear, self.clear, self.clear])
        self.assertEqual(self.pk.approach.call_count, 3)
        self.pk.go_to_spill.assert_called_once()
        self.pk.wipe.assert_called_once()
        self.assertEqual(self.pk.phase, "done", self.pk.state)
        self.assertFalse(self.pk.holding)
        events = [c.args[0] for c in self.pk.record.call_args_list]
        self.assertEqual([k for k in events if k in ("rag_origin", "dropped", "rag_returned", "done")],
                         ["rag_origin", "dropped", "rag_returned", "done"])
        self.pk.arm.rest.assert_called_once()

    def test_no_spill_mode_still_ends_holding_the_rag(self):
        self.run_sequence([self.clear, self.clear], spill_enabled=False)
        self.assertTrue(self.pk.state.startswith("DONE: holding"), self.pk.state)
        self.assertTrue(self.pk.holding)
        self.pk.wipe.assert_not_called()
        self.pk.arm.rest.assert_not_called()

    def test_three_confirmed_misses_still_stop(self):
        self.run_sequence([self.miss] * 3)
        self.assertEqual(self.pk.approach.call_count, 3)
        self.assertEqual(self.pk.state, "gave up after 3 tries")
        self.pk.go_to_spill.assert_not_called()
        self.pk.wipe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
