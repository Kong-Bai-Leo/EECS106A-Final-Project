"""Test the cleaning controller offline and optionally replay its motion in Swift.

The test-then-replay workflow follows the EECS 106A HW10 simulator. We model
wheel motion and ideal arm servos, with scripted detector observations and
recorded camera snapshots. These tests check control decisions, not grasp
quality or liquid removal.
All robot communication stays in this process.
"""

import argparse
import importlib.util
import io
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "laptop"), str(ROOT / "laptop/tests")]
import fake_robot  # noqa: E402
import picker  # noqa: E402
import robot_link  # noqa: E402
from floor import CAMERA_AHEAD_M, camera_to_odom, odom_to_camera  # noqa: E402

# Seed the scene from one run. Events 8, 49 and 77 contain the starting
# odometry, a measured towel after the first miss and a view of the spill.
SETUP = json.loads((ROOT / "laptop/pick_setup.json").read_text())
LOG = ROOT / "demo_runs/2026-12-09_215409/events.jsonl"
events = {e["n"]: e for e in map(json.loads, LOG.read_text(encoding="utf-8").splitlines())}
START = events[8]["odom"]
TOWEL = camera_to_odom(events[49]["odom"], events[49]["rag_measured"]["grasp_m"])
SPILL = np.array(events[77]["spill_remembered_odom_m"])
HEIGHT = events[49]["rag_measured"]["top_height_m"]


def recorded_image(n):
    path = LOG.parent / events[n]["raw"]
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


# Real C922 views from before the reach, after the miss, and after the retry.
# The simulator advances the frame number. It does not synthesize fabric or run a detector.
BEFORE, LEFT_BEHIND, CLEAR = (recorded_image(n) for n in (35, 49, 68))
OVEREXPOSED = np.full_like(CLEAR, 255)


def load_drive():
    """Import the original Drive logic with only ROS interfaces replaced."""
    spec = importlib.util.spec_from_file_location("sim_drive", ROOT / "robot/drive_server.py")
    module = importlib.util.module_from_spec(spec)
    substitutes = {
        "rclpy": NS(),
        "rclpy.node": NS(Node=object),
        "rclpy.qos": NS(qos_profile_sensor_data=None),
        "geometry_msgs.msg": NS(Twist=lambda: NS(linear=NS(), angular=NS())),
        "sensor_msgs.msg": NS(BatteryState=object),
        "nav_msgs.msg": NS(Odometry=object),
    }
    with patch.dict(sys.modules, substitutes):
        spec.loader.exec_module(module)
    # Run each drive worker synchronously against the same virtual clock.
    module.threading = NS(Thread=lambda target, args, **kw: NS(start=lambda: target(*args)))
    module.log = lambda *_: None
    return module


drive = load_drive()


class Simulation:
    def __init__(self, case, *, missed_frames=None, smooth=True):
        self.case = case
        self.x, self.y = START["x"], START["y"]
        self.yaw = math.radians(START["yaw_deg"])
        self.v = self.w = self.now = 0.0
        self.seq = self.retry_checks = self.wipes = 0
        self.inspect = False
        self.frozen_seq = None
        self.closed, self.trace, self.commands, self.notices, self.states = [], [], [], [], []
        self.towel = TOWEL.copy()
        self.spill = SPILL + [0.55, -0.49] if case == "long return" else SPILL
        self.drops, self.grasp_errors = [], []
        self.initial_grasps = 0
        self.image = BEFORE
        self.first_views = 0
        self.missed_frames = missed_frames if missed_frames is not None else {
            "six missed detections": 6, "persistent missed detections": math.inf, "false clear then miss": 6,
        }.get(case, 0)
        self.down_since = None
        # Use the repository's simulated servo without starting its HTTP servers.
        a = self.arm = fake_robot.FakeRobot.__new__(fake_robot.FakeRobot)
        a.lock, a.hiccups, a.status_count = threading.Lock(), False, 0
        a.mode, a.torque, a.speed, a.target = "idle", False, 30.0, None
        a.smooth, a.trajectory, a.path_id = smooth, None, 0
        a.t_arm, a.q, a.cmd = self.now, list(fake_robot.REST), list(fake_robot.REST)
        a.note = lambda *a, **k: None
        d = self.base = drive.Drive.__new__(drive.Drive)
        d.lock, d.moving, d.cancel, d.battery = threading.Lock(), False, False, None
        d.message, d.last, d.pub = "ready", None, NS(publish=self.publish)
        self.clock = NS(time=lambda: self.now, monotonic=lambda: self.now, sleep=self.advance)
        args = NS(
            robot="sim://arm",
            drive="sim://base",
            auto=True,
            holding=case == "start holding",
            spill_at=None,
            grip_fractions=picker.GRIP_FRACTIONS,
            carry_pan=90.0,
            wipe_closer=4.0,
        )
        with patch("picker.threading.Thread"):
            self.pk = picker.Picker(args, SETUP, None, self)
        self.pk.arm.log = lambda *_: None
        self.pk.record, self.pk.spill_enabled = self.record, True

    def latest(self):
        return self.image, {"seq": self.seq}, self.seq, None

    def publish(self, twist):
        self.v, self.w = twist.linear.x, twist.angular.z
        if self.v or self.w:
            assert drive.folded(self.arm.q), "base commanded while arm unfolded"
            returning = self.case == "return odometry lost" and self.pk.phase == "return the rag"
            if self.down_since is None and (self.case == "lost odometry" or returning):
                self.down_since = self.now

    def request(self, url, timeout=None):
        u = urlparse(url)
        assert u.scheme == "sim"
        if u.netloc == "arm":
            return self.arm.arm_request(u.path, {})
        assert u.netloc == "base"
        if u.path == "/status":
            return self.base.status()
        if u.path == "/stop":
            self.base.cancel = True
            self.base.halt()
            return {"ok": True}
        q = parse_qs(u.query)
        kind, amount = ("d", float(q["d"][0])) if u.path == "/move" else ("a", math.radians(float(q["deg"][0])))
        self.commands.append((self.now, self.pk.phase, kind, amount))
        ok, msg = self.base.start(kind, amount)
        return {"ok": ok, "message": msg}

    def floor_point(self, *, carrying):
        """Nominal jaw or rag location from the simulated base and pan, independent of the requested target."""
        touch = SETUP["touch_deg"]
        axis = np.array([touch["pan_axis_fwd_m"], 0.0])
        radius = np.array(SETUP["spot"]["ground_m"]) - axis
        if carrying:
            radius[0] -= self.pk.args.wipe_closer / 100
        angle = math.radians(touch["pose"][0] - self.arm.q[0])
        c, s = math.cos(angle), math.sin(angle)
        local = axis + np.array([[c, -s], [s, c]]) @ radius
        return camera_to_odom(dict(x=self.x, y=self.y, yaw_deg=math.degrees(self.yaw)), local)

    def record(self, kind, ok=None, outcome=""):
        self.notices.append((self.now, kind, outcome))
        if kind.endswith("_4_closed"):
            self.closed.append(self.pk.path.tip_height(self.pk.closed_at))
            self.grasp_errors.append(math.dist(self.floor_point(carrying=False), self.towel))
            if not self.drops:
                self.initial_grasps += 1
        if kind in ("dropped", "rag_returned"):
            assert self.arm.q[5] == SETUP["gripper_deg"]["open"]
            self.towel = self.floor_point(carrying=True)
            self.drops.append(self.towel.copy())
            if kind == "dropped":
                if self.case == "rag shifted":
                    self.towel += [0.025, 0.045]
                if self.case == "unrelated rag":
                    self.towel += [0.30, 0.0]
        if kind.endswith("_6_aside"):
            self.inspect = True
        if kind == "pick_check":
            self.retry_checks += 1
        if kind == "pick_result":
            self.inspect = False
        if kind.startswith("wipe_") and kind[5:].isdigit():
            self.wipes += 1

    def feedback(self):
        if self.down_since is None:
            p = NS(
                position=NS(x=self.x, y=self.y),
                orientation=NS(x=0.0, y=0.0, z=math.sin(self.yaw / 2), w=math.cos(self.yaw / 2)),
            )
            self.base.on_odom(NS(pose=NS(pose=p)))
        pk = self.pk
        pk.drive_status = self.base.status()
        pk.arm_status = self.arm.arm_request("/status", {})
        self.trace.append([self.now, self.x, self.y, self.yaw, *self.arm.q])
        self.states.append(pk.state)
        o = pk.drive_status["odom"]
        if pk.spill_check_wanted or pk.phase == "start":
            pk.spill_check_wanted = False
            rel = odom_to_camera(o, self.spill)
            visible = rel[0] > 0 and abs(rel[1]) < 0.45 * rel[0]
            pk.note_spill({"centre_m": rel} if visible else None, o, self.now)
        if not (pk.measuring or pk.phase == "start"):
            return
        if self.case == "approach camera loss" and self.commands:
            return
        if self.case == "camera lost after wipe" and self.drops:
            return
        # Keep the scene and detector output separate. In particular, the cloth can
        # still be visible in the pixels while the detector returns no result.
        first = self.inspect and len(self.closed) == 1
        repick = self.inspect and bool(self.drops)
        if first and (self.case == "camera offline" or (self.case == "brief outage" and not self.retry_checks)):
            return
        if first and self.case == "frozen frame":
            if self.frozen_seq is None:
                self.frozen_seq = self.seq + 1
            self.seq = self.frozen_seq
        else:
            self.seq += 1
        if first:
            self.first_views += 1
        suppressed = ((first and self.first_views <= self.missed_frames)
                      or (repick and self.case == "uncertain after wipe"))
        missed = self.case == "three misses" or (
            first and (self.case in ("first miss", "brief outage") or self.missed_frames > 0)
        ) or (repick and (self.case in ("uncertain after wipe", "three repick misses")
                          or (self.case == "repick miss" and len(self.closed) == self.initial_grasps + 1)))
        if not self.inspect:
            self.image = LEFT_BEHIND if self.closed else BEFORE
        elif self.case == "overexposed view":
            self.image = OVEREXPOSED
        elif missed and not (suppressed and self.case == "false clear then miss"):
            self.image = LEFT_BEHIND
        else:
            self.image = CLEAR
        seen = not self.inspect or (missed and not suppressed) or self.case == "false positive on floor"
        if self.drops and self.case == "rag missing after wipe":
            seen = False
        g = odom_to_camera(o, self.towel)
        # After release the cloth starts so close that only a clipped outline is available.
        hidden = bool(self.drops) and not self.inspect and g[0] - 0.10 < picker.EDGE_SEEN_M
        if hidden:
            # Emulate a close-up with no YOLOE box. SAM needs a prompt near the new cloth location.
            seen = seen and pk.rag_seen and math.dist(pk.rag_guess, g) < 0.10
        height = HEIGHT * 0.75 if self.drops and self.case == "rag shifted" else HEIGHT
        found = dict(src="sam_pred" if hidden else "sim", grasp=None if hidden else g, edge_fwd=g[0] - 0.10,
                     hidden=hidden, top_z=height, top_cut=False)
        pk.note_rag(self.seq, self.image, found if seen else None)

    def advance(self, seconds):
        # Integrate the twist at 20 Hz or faster. Drive.run_move supplies the feedback law.
        while seconds > 1e-8:
            dt = min(0.05, seconds)
            self.now += dt
            assert self.now < 450, "virtual timeout"
            self.x += dt * self.v * math.cos(self.yaw)
            self.y += dt * self.v * math.sin(self.yaw)
            self.yaw += dt * self.w
            self.feedback()
            seconds -= dt

    def run(self):
        # Keep the real arm-fold check, replacing its status request with a local reply.
        def status(*a, **kw):
            return io.BytesIO(json.dumps(self.arm.arm_request("/status", {})).encode())

        with (
            patch.object(drive, "urllib", NS(request=NS(urlopen=status))),
            patch.object(drive, "time", self.clock),
            patch.object(picker, "time", self.clock),
            patch.object(picker, "log", lambda *_: None),
            patch.object(robot_link, "time", self.clock),
            patch.object(fake_robot, "time", self.clock),
            patch.object(robot_link, "get_json", self.request),
            patch.object(picker, "get_json", self.request),
        ):
            self.feedback()
            self.pk.run()
        self.trace = np.array(self.trace)
        if "STOPPED (error)" in self.pk.state:
            raise RuntimeError(self.pk.state)
        return self


# Expected controller decisions under specified synthetic input, not physical trial results.
# Initial attempts, post-wipe attempts, inconclusive checks, sweeps and final state.
EXPECTED = {
    "clear spot": (1, 1, 0, 4, "DONE"),
    "first miss": (2, 1, 0, 4, "DONE"),
    "six missed detections": (2, 1, 1, 4, "DONE"),
    "persistent missed detections": (1, 0, 2, 0, "STOPPED: pickup uncertain"),
    "false clear then miss": (2, 1, 0, 4, "DONE"),
    "false positive on floor": (1, 0, 2, 0, "STOPPED: pickup uncertain"),
    "brief outage": (2, 1, 1, 4, "DONE"),
    "camera offline": (1, 0, 2, 0, "STOPPED: pickup uncertain"),
    "frozen frame": (1, 0, 2, 0, "STOPPED: pickup uncertain"),
    "overexposed view": (1, 0, 2, 0, "STOPPED: pickup uncertain"),
    "approach camera loss": (0, 0, 0, 0, "STOPPED: only 0 usable camera frames"),
    "three misses": (3, 0, 0, 0, "gave up"),
    "lost odometry": (0, 0, 0, 0, "STOPPED: drive step: odometry stopped"),
    "long return": (1, 1, 0, 4, "DONE"),
    "rag shifted": (1, 1, 0, 4, "DONE"),
    "repick miss": (1, 2, 0, 4, "DONE"),
    "three repick misses": (1, 3, 0, 4, "gave up"),
    "uncertain after wipe": (1, 1, 2, 4, "STOPPED: pickup uncertain"),
    "rag missing after wipe": (1, 0, 0, 4, "STOPPED: rag not found"),
    "unrelated rag": (1, 0, 0, 4, "STOPPED: detected rag too far"),
    "camera lost after wipe": (1, 0, 0, 4, "STOPPED: only 0 usable camera frames"),
    "return odometry lost": (1, 1, 0, 4, "STOPPED: drive step: odometry stopped"),
    "start holding": (0, 0, 0, 4, "DONE"),
}


def exercise(*, smooth=True):
    results = []
    print("Scenario                         pickup  repick  rechecks  wipes  drop error   decision")
    for case, (initial, repicks, checks, wipes, label) in EXPECTED.items():
        s = Simulation(case, smooth=smooth).run()
        done = s.pk.state.startswith("DONE")
        error = math.dist(s.drops[1], TOWEL) if len(s.drops) == 2 else None
        distance = f"{error * 1000:.1f} mm" if error is not None else "-"
        decision = "sequence complete" if done else s.pk.state
        print(f"{case:<31} {s.initial_grasps:>7} {len(s.closed) - s.initial_grasps:>7} "
              f"{s.retry_checks:>9} {s.wipes:>6}  {distance:>10}   {decision}")
        assert (s.initial_grasps, len(s.closed) - s.initial_grasps, s.retry_checks, s.wipes) == (
            initial, repicks, checks, wipes), case
        assert s.pk.state.startswith(label), case
        assert s.v == s.w == 0 and np.isfinite(s.trace).all()
        assert any(phase == "go to the spill" for _, phase, *_ in s.commands) == bool(wipes)
        assert all(err < 0.015 for err in s.grasp_errors), case
        for attempts in (s.closed[:initial], s.closed[initial:]):
            assert all(np.diff(attempts) < 0), case
        if initial:
            assert math.dist(s.pk.rag_origin_odom, TOWEL) < 0.001, case
            assert sum(kind == "rag_origin" for _, kind, _ in s.notices) == 1
        if wipes:
            assert math.dist(s.drops[0], s.spill) < 0.03
        if done:
            assert drive.folded(s.arm.q) and not s.pk.holding and not s.arm.torque
        returning = [cmd for cmd in s.commands if cmd[1] == "return the rag"]
        if done and initial:
            assert error is not None and error <= picker.RETURN_TOL_M, case
            height = HEIGHT * 0.75 if case == "rag shifted" else HEIGHT
            assert abs(s.closed[initial] - height * picker.GRIP_FRACTIONS[0]) < 0.001, case
            assert returning and s.notices[-1][1] == "done"
        else:
            assert len(s.drops) == int(bool(wipes)), "no release at an unverified location"
            assert bool(returning) == (case == "return odometry lost")
        if case == "long return":
            assert returning[0][2] == "a" and any(kind == "d" for _, _, kind, _ in returning)
        if label == "STOPPED: pickup uncertain":
            cutoff = max(t for t, k, _ in s.notices if k.endswith("_6_aside"))
            assert not any(t >= cutoff for t, *_ in s.commands)
        if case == "approach camera loss":
            assert len(s.commands) == 1, "a missing feed must not cause a backup"
        if case in ("camera lost after wipe", "rag missing after wipe", "unrelated rag"):
            cutoff = next(t for t, k, _ in s.notices if k == "dropped")
            assert not any(t >= cutoff for t, *_ in s.commands)
        results.append(s)
    return results


def sweep_misses(*, smooth=True):
    """With the rag still on the floor, suppress the first N detector outputs after lifting."""
    print("Missed frames  Initial grasps  Wipe commands  Decision")
    for n in range(13):
        s = Simulation("first miss", missed_frames=n, smooth=smooth).run()
        went_to_spill = any(phase == "go to the spill" for _, phase, *_ in s.commands)
        # Two six-frame checks allow at most nine missed detections before
        # fewer than three observations remain to confirm the miss.
        if n <= 9:
            assert s.pk.state.startswith("DONE") and s.initial_grasps == 2 and s.closed[1] < s.closed[0], n
            assert went_to_spill and s.wipes == 4 and len(s.drops) == 2, n
            decision = "retry lower, wipe and return rag"
        else:
            assert s.pk.state.startswith("STOPPED: pickup uncertain") and len(s.closed) == 1, n
            assert not went_to_spill and s.wipes == 0, n
            decision = "stop in place"
        print(f"{n:>13}  {s.initial_grasps:>14}  {s.wipes:>13}  {decision}")


def replay(runs, show, speed=6):
    """Swift renders outputs after simulation, as in HW10. It never drives a motor."""
    import swift
    import spatialgeometry as sg
    from spatialmath import SE3
    import so101_kinematics as kin
    from time import monotonic

    env = swift.Swift()
    env.launch(headless=not show, axes=False, ground_pattern="@grid")
    try:
        env.set_camera_pose([0.69, -1.03, 0.73], [0.30, -0.035, 0.115])
        orange, blue, green = [0.96, 0.40, 0.10], [0.10, 0.53, 0.99], [0.20, 0.76, 0.39]
        dark, silver = [0.15, 0.18, 0.21], [0.68, 0.76, 0.82]
        # The fixed markers are test targets, not simulated cloth or fluid.
        spill = sg.Cylinder(0.044, 0.003, pose=SE3(*SPILL, 0.002), color=blue)
        env.add_shape(spill, name="Spill target")
        env.add_shape(sg.Cuboid([0.092, 0.075, 0.004], pose=SE3(*TOWEL, 0.003), color=green), name="Pickup target")
        body = sg.Cuboid([0.20, 0.145, 0.088], color=dark)
        deck = sg.Cuboid([0.212, 0.16, 0.012], color=silver)
        camera = sg.Cuboid([0.028, 0.058, 0.032], color=blue)
        wheels = [sg.Cylinder(0.038, 0.024, color=dark) for _ in range(2)]
        mount = sg.Cylinder(0.031, 0.092, color=dark)
        # Align FK at the taught floor touch. This is a visual registration at one
        # pose, not an independently calibrated base-to-arm transformation.
        touch = np.radians(SETUP["touch_deg"]["pose"])
        offset = np.r_[runs[0].pk.spot + [CAMERA_AHEAD_M, 0], 0.0] - kin.tcp_pose(touch)[:3, 3]
        init = kin.chain(touch)
        lengths = [np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(init, init[1:])]
        rods = [
            sg.Cylinder(0.012 if i < 4 else 0.008, float(length), color=orange) for i, length in enumerate(lengths)
        ]
        joints = [sg.Sphere(0.019 if i < 5 else 0.008, color=dark if i < 5 else orange) for i in range(6)]
        fingers = [sg.Cuboid([0.009, 0.009, 0.036], color=dark) for _ in range(2)]
        shapes = [body, deck, camera, mount, *wheels, *rods, *joints, *fingers]
        current, elapsed, playing, before = 0, 0.0, True, monotonic()
        label = swift.Label(label="", compact=True)

        def draw(s, i):
            r = s.trace[i]
            spill.T = SE3(*s.spill, 0.002)
            base = SE3(r[1], r[2], 0) * SE3.Rz(r[3])
            body.T, deck.T = base * SE3(0, 0, 0.08), base * SE3(0, 0, 0.13)
            camera.T = base * SE3(0.08, 0, 0.055)
            for sign, wheel in zip((-1, 1), wheels):
                wheel.T = base * SE3(0, sign * 0.084, 0.038) * SE3.Rx(math.pi / 2)
            arm = base * SE3(*offset)
            poses = [arm * SE3(h, check=False) for h in kin.chain(np.radians(r[4:9]))]
            mount.T = base * SE3(0.087, 0, 0.18)
            for ball, pose in zip(joints, poses):
                ball.T = pose
            for link, a, b in zip(rods, poses, poses[1:]):
                link.T = SE3((a.t + b.t) / 2) * SE3.OA([0, 1, 0], b.t - a.t)
            gap = 0.007 + 0.019 * np.clip((r[9] + 62) / 47, 0, 1)
            for sign, finger in zip((-1, 1), fingers):
                finger.T = poses[-1] * SE3(sign * gap, 0, -0.018)
            state = s.pk.state if i == len(s.trace) - 1 else s.states[i]
            if state.startswith("DONE") and len(s.drops) == 2:
                state = f"Rag returned. Simulated drop error {math.dist(s.drops[1], TOWEL) * 1000:.1f} mm."
            label.label = (
                f"{s.case} · {r[0]:.1f} s · {speed:g}×<br>{state}<br>"
                "Green: pickup and return target · Blue: spill<br>Simulated observations · No contact model"
            )

        draw(runs[0], 0)
        for obj in shapes:
            env.add_shape(obj)
        if not show:
            for s in runs:
                # Sample the motion plus every recorded decision and final pose.
                idx = np.searchsorted(s.trace[:, 0], [t for t, _, _ in s.notices]).clip(0, len(s.trace) - 1)
                for i in sorted(set([*range(0, len(s.trace), 20), *idx, len(s.trace) - 1])):
                    draw(s, i)
                    env.step(0, render=False)
                    assert all(np.isfinite(obj.T).all() for obj in shapes)
            print(f"Swift headless playback passed for {len(runs)} scenarios.")
            return

        def restart(_=None):
            nonlocal elapsed, playing, before
            elapsed, playing, before = 0.0, True, monotonic()
            toggle.label = "Pause"

        def select(index):
            nonlocal current
            current = int(index)
            restart()

        def pause(_):
            nonlocal playing, before
            if elapsed >= runs[current].now:
                return restart()
            playing, before = not playing, monotonic()
            toggle.label = "Pause" if playing else "Play"

        def frame(_t, _values):
            nonlocal elapsed, before, playing
            s = runs[current]
            now = monotonic()
            if playing:
                elapsed = min(s.now, elapsed + speed * (now - before))
                if elapsed >= s.now:
                    playing = False
                    toggle.label = "Play"
            before = now
            draw(s, min(len(s.trace) - 1, int(np.searchsorted(s.trace[:, 0], elapsed))))
            return body.T

        env.add_ui(swift.Select(select, options=[s.case for s in runs], label="Test"))
        toggle = swift.Button(pause, label="Pause")
        env.add_ui(toggle)
        env.add_ui(swift.Button(restart, label="Restart"))
        env.add_ui(label)
        env.add_shape(sg.Sphere(0.004, color=silver), callback=frame, name="Base center")
        restart()
        env.run(dt=0.03)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-arm", action="store_true", help="Replay the original stop at every pose")
    parser.add_argument("--speed", type=int, choices=(1, 2, 3, 6), default=6, help="Swift playback speed")
    viewer = parser.add_mutually_exclusive_group()
    viewer.add_argument("--view", action="store_true", help="Open the interactive Swift viewer")
    viewer.add_argument(
        "--check-viewer", action="store_true", help="Check Swift playback without opening a browser"
    )
    viewer.add_argument(
        "--sweep-misses", action="store_true", help="Test 0 to 12 consecutive misses by the detector"
    )
    options = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the simulation checks are active.")
    if options.sweep_misses:
        sweep_misses(smooth=not options.legacy_arm)
    else:
        runs = exercise(smooth=not options.legacy_arm)
        if options.view or options.check_viewer:
            replay(runs, options.view, options.speed)
