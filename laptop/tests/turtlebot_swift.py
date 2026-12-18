"""Test the cleaning controller offline and optionally replay its motion in Swift.

The test-then-replay workflow follows the EECS 106A HW10 simulator. We model
wheel motion and ideal arm servos, with scripted detector observations. These
tests check control decisions, not grasp quality or liquid removal.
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
    def __init__(self, case):
        self.case = case
        self.x, self.y = START["x"], START["y"]
        self.yaw = math.radians(START["yaw_deg"])
        self.v = self.w = self.now = 0.0
        self.seq = self.retry_checks = self.wipes = 0
        self.inspect = False
        self.frozen_seq = None
        self.closed, self.trace, self.commands, self.notices, self.states = [], [], [], [], []
        self.image = np.full((16, 16, 3), 140, np.uint8)
        self.down_since = None
        # Use the repository's simulated servo without starting its HTTP servers.
        a = self.arm = fake_robot.FakeRobot.__new__(fake_robot.FakeRobot)
        a.lock, a.hiccups, a.status_count = threading.Lock(), False, 0
        a.mode, a.torque, a.speed, a.target = "idle", False, 30.0, None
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
            holding=False,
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
            if self.case == "lost odometry" and self.down_since is None:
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

    def record(self, kind, ok=None, outcome=""):
        self.notices.append((self.now, kind, outcome))
        if kind.endswith("_4_closed"):
            self.closed.append(self.pk.path.tip_height(self.pk.closed_at))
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
            rel = odom_to_camera(o, SPILL)
            visible = rel[0] > 0 and abs(rel[1]) < 0.45 * rel[0]
            pk.note_spill({"centre_m": rel} if visible else None, o, self.now)
        if not (pk.measuring or pk.phase == "start"):
            return
        # All camera faults start after the first grasp, once the arm is aside.
        first = self.inspect and len(self.closed) == 1
        if first and (self.case == "camera offline" or (self.case == "brief outage" and not self.retry_checks)):
            return
        if first and self.case == "frozen frame":
            if self.frozen_seq is None:
                self.frozen_seq = self.seq + 1
            self.seq = self.frozen_seq
        else:
            self.seq += 1
        # Inject observations only. The controller decides whether to move or retry.
        seen = (
            not self.inspect
            or self.case == "three misses"
            or (first and self.case in ("first miss", "brief outage"))
        )
        g = odom_to_camera(o, TOWEL)
        found = dict(src="sim", grasp=g, edge_fwd=g[0] - 0.10, hidden=False, top_z=HEIGHT, top_cut=False)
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
EXPECTED = {
    "clear spot": (1, 0, 4, "DONE"),
    "first miss": (2, 0, 4, "DONE"),
    "brief outage": (2, 1, 4, "DONE"),
    "camera offline": (1, 2, 0, "STOPPED: pickup uncertain"),
    "frozen frame": (1, 2, 0, "STOPPED: pickup uncertain"),
    "three misses": (3, 0, 0, "gave up"),
    "lost odometry": (0, 0, 0, "STOPPED: drive step: odometry stopped"),
}


def exercise():
    results = []
    print("Synthetic inputs                  grasps  uncertain checks  wipe commands  decision")
    for case, (n, checks, wipes, label) in EXPECTED.items():
        s = Simulation(case).run()
        decision = "sequence complete" if s.pk.state.startswith("DONE") else s.pk.state
        print(f"{case:<31} {len(s.closed):>7} {s.retry_checks:>17} {s.wipes:>14}  {decision}")
        assert (len(s.closed), s.retry_checks, s.wipes) == (n, checks, wipes), case
        assert s.pk.state.startswith(label), case
        assert s.v == s.w == 0 and np.isfinite(s.trace).all()
        assert bool([cmd for cmd in s.commands if cmd[1] == "go to the spill"]) == bool(wipes)
        if len(s.closed) > 1:
            assert all(np.diff(s.closed) < 0)
        for when, event, _ in s.notices:
            if event.endswith("_4_closed") or event == "arm_wipe_1_down":
                # Check the nominal reach spot in the simulated world, independent of
                # the display geometry. This says nothing about fabric contact.
                row = s.trace[np.argmin(abs(s.trace[:, 0] - when))]
                o = dict(x=row[1], y=row[2], yaw_deg=math.degrees(row[3]))
                if event.endswith("_4_closed"):
                    assert np.linalg.norm(camera_to_odom(o, s.pk.spot) - TOWEL) < 0.015
                else:
                    assert np.linalg.norm(camera_to_odom(o, s.pk.rag_spot) - SPILL) < 0.03
        if case in ("frozen frame", "camera offline"):
            cutoff = next(t for t, k, msg in s.notices if k.endswith("_6_aside"))
            assert not any(t >= cutoff for t, *_ in s.commands)
        results.append(s)
    return results


def replay(runs, show):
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
        env.add_shape(sg.Cylinder(0.044, 0.003, pose=SE3(*SPILL, 0.002), color=blue), name="Spill target")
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
            state = s.states[i]
            if state.startswith("DONE"):
                state = "Four sweeps commanded. Arm at rest."
            if i == len(s.trace) - 1 and not s.pk.state.startswith("DONE"):
                state = s.pk.state
            label.label = (
                f"{s.case} · {r[0]:.1f} s · 6×<br>{state}<br>"
                "Green: pickup target · Blue: spill target<br>Simulated observations · No contact model"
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
                elapsed = min(s.now, elapsed + 6 * (now - before))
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
    viewer = parser.add_mutually_exclusive_group()
    viewer.add_argument("--view", action="store_true", help="Open the interactive Swift viewer")
    viewer.add_argument(
        "--check-viewer", action="store_true", help="Check Swift playback without opening a browser"
    )
    options = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the simulation checks are active.")
    runs = exercise()
    if options.view or options.check_viewer:
        replay(runs, options.view)
