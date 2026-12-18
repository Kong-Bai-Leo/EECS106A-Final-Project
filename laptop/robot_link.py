"""Talking to the robot over Wi-Fi. The robot runs two small web servers (see robot/):

    tag_follow.py    port 8080   camera pictures (/frame.jpg), the arm's state (/status) and arm moves (/cmd/...)
    drive_server.py  port 8081   the wheels: measured steps (/move, /turn), odometry and battery (/status)

The arm servers keep the arm still if nobody has asked for /status for 3 s, so whoever moves the arm keeps asking.
"""
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

SAVED_IP = Path(__file__).resolve().parent.parent / ".robot_ip"     # written by connect_robot.sh


def robot_ip():
    """The robot's address: the one connect_robot.sh last found (.robot_ip), else the dorm address."""
    ip = SAVED_IP.read_text().strip() if SAVED_IP.exists() else ""
    return ip or "192.168.1.18"


class Stopped(Exception):
    """The user pressed q: everything stops where it is."""


class Failed(Exception):
    """A step could not be done (the message says why); the demo stops."""


def get_json(url, timeout=3.0):
    return json.loads(urllib.request.urlopen(url, timeout=timeout).read())


WIFI_PATIENCE_S = 3.0           # status polls: how long a slow or lost reply is asked again before it's an error


def poll_json(url, timeout=1.0):
    """get_json for status polls, which are asked many times a second: one slow or lost reply (the lab Wi-Fi has
    hiccups of over a second) is asked again, for up to WIFI_PATIENCE_S, before the error goes up."""
    t0 = time.time()
    while True:
        try:
            return get_json(url, timeout)
        except OSError:                     # timed out, refused, cut off (urllib's URLError is an OSError too)
            if time.time() - t0 > WIFI_PATIENCE_S:
                raise
            time.sleep(0.1)


def angles_url(angles):
    return ",".join(f"{v:.1f}" for v in angles)


class CameraFeed:
    """Keeps the newest camera picture from the robot, fetched in the background."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.lock = threading.Lock()
        self.picture, self.meta, self.count, self.error = None, {}, 0, None
        threading.Thread(target=self._fetch_forever, daemon=True).start()

    def _fetch_forever(self):
        while True:
            try:
                reply = urllib.request.urlopen(self.url + "/frame.jpg", timeout=3)
                picture = cv2.imdecode(np.frombuffer(reply.read(), np.uint8), cv2.IMREAD_COLOR)
                meta = {"seq": int(reply.headers.get("X-Frame-Seq", 0)),           # the robot's frame number
                        "time": float(reply.headers.get("X-Frame-Time", 0)),
                        "joints_deg": [float(v) for v in reply.headers.get("X-Joints-Deg", "").split(",") if v]}
                with self.lock:
                    self.picture, self.meta, self.count, self.error = picture, meta, self.count + 1, None
            except Exception as e:                    # robot off, a Wi-Fi hiccup, the server restarting
                with self.lock:
                    self.error = str(e)
                time.sleep(1.0)

    def latest(self):
        """(picture, its metadata, how many pictures so far, the last error or None)."""
        with self.lock:
            return self.picture, dict(self.meta), self.count, self.error


class Arm:
    """Arm moves through tag_follow.py. Angles are the 6 joints in degrees: pan (base, + to the robot's right),
    lift, elbow, wrist, wrist roll, gripper. stop_requested() is checked while moving (the user's q)."""

    CONTACT_LAG_DEG = 8.0      # lowering: joints this much further behind their command = something pushes back

    def __init__(self, url, stop_requested, log):
        self.url = url.rstrip("/")
        self.stop_requested = stop_requested
        self.log = log

    def status(self):
        return poll_json(self.url + "/status")

    def hold(self):
        get_json(self.url + "/cmd/hold")

    def rest(self):
        """tag_follow's rest mode: fold to the rest pose, then the torque goes off."""
        get_json(self.url + "/cmd/rest")

    def _send(self, angles, speed):
        get_json(self.url + "/cmd/pose/" + angles_url(angles) + f"/{speed:g}")

    def move_path(self, poses, speed, now, reached=None):
        """Send the whole path once. The robot clocks the servo ticks, independent of Wi-Fi latency."""
        if self.stop_requested():
            raise Stopped()
        points = [now, *poses]
        travel = sum(max(abs(x - y) for x, y in zip(a, b)) for a, b in zip(points, poses))
        limit = 8 + 2 * (travel / speed + len(poses))
        path = "/".join(angles_url(pose) for pose in poses)
        start = time.monotonic()
        reported = 0
        try:
            reply = get_json(f"{self.url}/cmd/path/{speed:g}/{path}")
            path_id = reply.get("path_started")
            if path_id is None:
                raise Failed(reply.get("message", "arm path refused"))
            while True:
                time.sleep(0.1)
                if self.stop_requested():
                    self.hold()
                    raise Stopped()
                s = self.status()
                if s["mode"] != "move" or s.get("path_id") != path_id:
                    raise Failed(f"arm path interrupted: {s['message']}")
                while reported < s["path_index"]:
                    reported += 1
                    if reached is not None:
                        reached(reported)
                if s["arrived"] and reported == len(poses):
                    break
                if time.monotonic() - start > limit:
                    self.hold()
                    raise Failed("arm path took too long")
        except (Stopped, Failed):
            raise  # already held, refused, or replaced by another command
        except Exception:
            # An unfinished path could continue during background status polls.
            self.hold()
            raise
        time.sleep(0.3)  # settle only at the end of the action

    def move(self, angles, speed, now=None):
        """Move to `angles` at `speed` deg/s and wait until there. `now`: the current angles, if known (they
        set how long the move may take)."""
        if self.stop_requested():
            raise Stopped()
        angles = [float(v) for v in angles]
        self._send(angles, speed)
        t0 = time.time()
        now = now or angles
        limit = 8 + 2 * max(abs(a - b) for a, b in zip(angles, now)) / speed
        while True:
            time.sleep(0.1)
            if self.stop_requested():
                self.hold()
                raise Stopped()
            s = self.status()
            if s["mode"] != "move":
                raise Failed(f"arm stopped: {s['message']}")
            if s["arrived"] and time.time() - t0 > 0.2:
                break
            if time.time() - t0 > limit:
                self.hold()
                raise Failed("arm move took too long")
        time.sleep(0.3)
        return self.status()

    def lower(self, angles, speed):
        """Like move(), but stops where the gripper meets something (the rag). Lift, elbow or wrist falling more
        than CONTACT_LAG_DEG further behind their command than at the start means it pushes back; the arm then
        stays at that command, pressing gently. Returns how far behind the joints were at contact (degrees), or
        None if the arm got all the way down."""
        s = self.status()
        start_lag = max(abs(s["cmd_deg"][j] - s["q_deg"][j]) for j in (1, 2, 3)) if s.get("cmd_deg") else 0.0
        self._send(angles, speed)
        t0 = time.time()
        limit = 8 + 2 * max(abs(a - b) for a, b in zip(angles, s["q_deg"])) / speed
        trace = []                   # (time, lift, elbow, wrist, and how far each is behind), for the console
        while True:
            time.sleep(0.1)
            if self.stop_requested():
                self.hold()
                raise Stopped()
            s = self.status()
            if s["mode"] != "move":
                raise Failed(f"arm stopped: {s['message']}")
            lag = max(abs(s["cmd_deg"][j] - s["q_deg"][j]) for j in (1, 2, 3))
            trace.append((round(time.time() - t0, 1), *[round(v, 1) for v in s["q_deg"][1:4]],
                          *[round(c - q, 1) for c, q in zip(s["cmd_deg"][1:4], s["q_deg"][1:4])]))
            if s["arrived"] and time.time() - t0 > 0.2:
                self.log(f"lowering reached the bottom; start lag {start_lag:.1f} deg; "
                         f"trace (t, lift, elbow, wrist, lags): {trace}")
                return None
            if lag - start_lag > self.CONTACT_LAG_DEG and time.time() - t0 > 0.5:
                self.log(f"lowering met resistance; start lag {start_lag:.1f} deg; "
                         f"trace (t, lift, elbow, wrist, lags): {trace}")
                self._send(s["cmd_deg"][:5] + [angles[5]], 20)            # stay where it is
                return lag
            if time.time() - t0 > limit:
                self.hold()
                raise Failed("lowering took too long")


class Wheels:
    """Measured wheel steps through drive_server.py (it refuses to move unless the arm is folded)."""

    def __init__(self, url, stop_requested):
        self.url = url.rstrip("/")
        self.stop_requested = stop_requested

    def stop(self, timeout=3.0):
        get_json(self.url + "/stop", timeout)

    def status(self):
        return poll_json(self.url + "/status")

    def step(self, kind, amount):
        """kind "move": drive `amount` metres (negative: back); "turn": turn `amount` degrees (+: left). Waits
        until done and returns the server's report: {"kind", "asked", "done", "result", "time"}.
        The step is done when that report replaces the one before it. (Its "time" is the robot's clock, which can
        be hours off the laptop's: with no internet, as on zumynet, the robot can't set its clock after a restart.)"""
        before = self.status().get("last")
        request = f"/move?d={amount:.4f}" if kind == "move" else f"/turn?deg={amount:.2f}"
        reply = get_json(self.url + request)
        if not reply.get("ok"):
            raise Failed("drive refused: " + reply.get("message", "?"))
        t0 = time.time()
        while True:
            time.sleep(0.1)
            if self.stop_requested():
                self.stop()
                raise Stopped()
            s = self.status()
            if not s["moving"] and s.get("last") and s["last"] != before:
                return s["last"]
            if time.time() - t0 > 30:
                self.stop()
                raise Failed("drive step did not finish")
