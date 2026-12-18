"""A fake robot for testing the demo on the laptop alone: it replays a recorded run (demo_runs/<run>/).

Used by replay_test.py. It answers like the robot's two servers:
  arm and camera (tag_follow.py):  /status, /frame.jpg, /cmd/pose, /cmd/path, /cmd/rest, /cmd/hold
  wheels (drive_server.py):        /status, /move?d=, /turn?deg=, /stop
The camera picture it serves is the recorded picture taken closest to where the fake robot is now: the same
odometry and arm pose. When the demo asks for a wheel move that the recording also made, the fake moves by
what the real wheels did then (they overshoot a little), so the replay stays close to the recorded run.
Every command is written to a log (JSON lines), so two runs of the demo can be compared.
Two troubles of the real robot can be added: a clock that is off the laptop's by clock_off_s (the robot can't set
its clock without internet), and Wi-Fi hiccups (every 15th status reply comes 1.5 s late).
"""
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "robot"))
from arm_trajectory import JointTrajectory, parse_path  # noqa: E402

REST = [0.0, -102.8, 94.9, 45.0, 0.0, -61.5]
FPS = 15


class FakeRobot:
    def __init__(self, run_dir, log_path, arm_port=18080, drive_port=18081, clock_off_s=0.0, hiccups=False):
        run_dir = Path(run_dir)
        self.clock_off_s, self.hiccups, self.status_count = clock_off_s, hiccups, 0
        events = [json.loads(line) for line in open(run_dir / "events.jsonl", encoding="utf-8")]
        self.frames = []                    # (odom, arm angles, jpeg bytes) of every recorded picture
        for e in events:
            if e.get("raw") and e.get("odom") and e.get("arm_deg"):
                self.frames.append((e["odom"], e["arm_deg"], (run_dir / e["raw"]).read_bytes()))
        self.drives = [e for e in events if e["kind"] in ("drive_move", "drive_turn")]
        start = next(e for e in events if e["kind"] == "spill_fixed")     # where the robot stood at SPACE
        self.odom = dict(start["odom"])
        self.q = [float(v) for v in start["arm_deg"]]
        self.cmd = list(self.q)
        self.target, self.speed, self.mode, self.torque = None, 30.0, "idle", False
        self.smooth, self.trajectory, self.path_id = True, None, 0
        self.moving, self.last_move, self.seq = False, None, 0
        self.lock = threading.Lock()
        self.log = open(log_path, "w", encoding="utf-8")
        self.t0 = time.time()
        self.t_frame = 0.0
        self.t_arm = time.time()
        for port, handler in ((arm_port, self.arm_request), (drive_port, self.drive_request)):
            server = QuietServer(("127.0.0.1", port), make_handler(handler))
            threading.Thread(target=server.serve_forever, daemon=True).start()

    def note(self, what, **details):
        with self.lock:
            self.log.write(json.dumps({"t": round(time.time() - self.t0, 2), "cmd": what, **details}) + "\n")
            self.log.flush()

    def clock(self):
        """The robot's clock."""
        return time.time() + self.clock_off_s

    def maybe_hiccup(self):
        """With hiccups on, every 15th status reply comes 1.5 s late (the demo's polls give up after 1 s)."""
        with self.lock:
            self.status_count += 1
            late = self.hiccups and self.status_count % 15 == 0
        if late:
            time.sleep(1.5)

    # ---- arm: the command moves toward the target at the asked speed; the joints follow it exactly
    def step_arm(self):
        now = time.time()
        dt, self.t_arm = now - self.t_arm, now
        if self.target is None:
            return
        if self.trajectory is not None:
            self.cmd = self.trajectory.step(dt).tolist()
            self.q = list(self.cmd)
            return
        for j in range(6):
            d = self.target[j] - self.cmd[j]
            self.cmd[j] += max(-self.speed * dt, min(self.speed * dt, d))
        self.q = list(self.cmd)
        if self.mode == "rest" and self.arrived():
            self.mode, self.torque, self.target = "idle", False, None

    def arrived(self):
        if self.trajectory is not None:
            return self.trajectory.done
        return self.target is not None and max(abs(a - b) for a, b in zip(self.cmd, self.target)) < 0.05

    def arm_request(self, path, query):
        parts = path.strip("/").split("/")
        if parts[0] == "frame.jpg":
            return self.frame()
        if parts[0] == "status":
            self.maybe_hiccup()
        with self.lock:
            self.step_arm()
            if parts[0] == "status":
                status = {"mode": self.mode, "torque": self.torque, "q_deg": [round(v, 2) for v in self.q],
                          "cmd_deg": [round(v, 2) for v in self.cmd], "target_deg": self.target,
                          "arrived": self.arrived(), "message": f"fake arm: {self.mode}"}
                if self.smooth:
                    status.update(path_id=self.path_id if self.trajectory else None,
                                  path_index=self.trajectory.index if self.trajectory else 0)
                return status
        if self.smooth and parts[:2] == ["cmd", "path"]:
            points, speed = parse_path(parts[2:])
            self.note("path", targets=points.tolist(), speed=speed)
            with self.lock:
                self.trajectory = JointTrajectory(self.cmd, points, speed)
                self.target, self.mode, self.torque = points[-1].tolist(), "move", True
                self.path_id += 1
                return {"path_started": self.path_id}
        if parts[:2] == ["cmd", "pose"]:
            target = [float(v) for v in parts[2].split(",")]
            self.note("pose", target=target, speed=float(parts[3]))
            with self.lock:
                self.trajectory = None
                self.target, self.speed, self.mode, self.torque = target, float(parts[3]), "move", True
            return {"ok": True}
        if parts[:2] == ["cmd", "rest"]:
            self.note("rest")
            with self.lock:
                self.trajectory = None
                self.target, self.speed, self.mode = list(REST), 30.0, "rest"
            return {"ok": True}
        if parts[:2] == ["cmd", "hold"]:
            self.note("hold")
            with self.lock:
                self.trajectory = None
                self.target, self.mode = list(self.cmd), "hold"
            return {"ok": True}
        return {"error": "unknown request " + path}

    def frame(self):
        """The recorded picture taken nearest to the fake robot's odometry and arm pose, at most FPS a second."""
        wait = self.t_frame + 1.0 / FPS - time.time()
        if wait > 0:
            time.sleep(wait)
        self.t_frame = time.time()
        with self.lock:
            self.step_arm()
            o, q = dict(self.odom), list(self.q)

        def distance(rec):
            ro, rq = rec[0], rec[1]
            cm = 100 * math.hypot(ro["x"] - o["x"], ro["y"] - o["y"])
            deg = abs((ro["yaw_deg"] - o["yaw_deg"] + 180) % 360 - 180)
            arm = sum(abs(a - b) for a, b in zip(rq[:4], q[:4]))
            return cm + 0.5 * deg + 0.1 * arm
        best = min(range(len(self.frames)), key=lambda i: (distance(self.frames[i]), -i))
        self.seq += 1
        headers = {"X-Frame-Seq": str(self.seq), "X-Frame-Time": f"{self.clock():.3f}",
                   "X-Joints-Deg": ",".join(f"{v:.1f}" for v in self.q)}
        return ("image/jpeg", self.frames[best][2], headers)

    # ---- wheels
    def drive_request(self, path, query):
        if path == "/status":
            self.maybe_hiccup()
            with self.lock:
                return {"moving": self.moving, "odom": dict(self.odom), "odom_age_s": 0.02, "battery_v": 11.5,
                        "last": self.last_move, "message": "fake wheels"}
        if path == "/stop":
            self.note("stop")
            return {"ok": True}
        if path in ("/move", "/turn"):
            kind = "move" if path == "/move" else "turn"
            asked = float(query["d" if kind == "move" else "deg"][0])
            with self.lock:
                if self.moving:
                    return {"ok": False, "message": "already moving"}
                self.moving = True
            self.note(kind, asked=asked)
            threading.Thread(target=self.run_move, args=(kind, asked), daemon=True).start()
            return {"ok": True, "message": f"{kind} {asked:+.3f}"}
        return {"error": "unknown request " + path}

    def run_move(self, kind, asked):
        done = asked                                    # what the real wheels did for this request, if recorded
        unit = "m" if kind == "move" else "deg"
        for e in self.drives:
            if e["kind"] == "drive_" + kind and f"asked {asked:+.3f} {unit}" in e["outcome"]:
                done = float(e["outcome"].split("did ")[1].split(" ")[0])
                break
        time.sleep(0.3 + (abs(done) / 0.2 if kind == "move" else abs(done) / 60.0))
        with self.lock:
            if kind == "move":
                yaw = math.radians(self.odom["yaw_deg"])
                self.odom["x"] += done * math.cos(yaw)
                self.odom["y"] += done * math.sin(yaw)
            else:
                self.odom["yaw_deg"] += done
            self.last_move = {"kind": kind, "asked": asked, "done": done, "result": "done", "time": self.clock()}
            self.moving = False


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass                    # the demo was stopped in the middle of a request: nothing to report


def make_handler(answer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlparse(self.path)
            reply = answer(url.path, parse_qs(url.query))
            if isinstance(reply, tuple):
                kind, body, headers = reply
            else:
                kind, body, headers = "application/json", json.dumps(reply).encode(), {}
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
    return Handler
