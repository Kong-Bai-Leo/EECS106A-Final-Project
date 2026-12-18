#!/usr/bin/env python3
"""Drive the TurtleBot3 in small measured steps, for the cloth picker on the laptop.

Runs inside the tb3-humble container next to turtlebot3_bringup (drive_start.sh starts both). HTTP, port 8081:
  /status          {"moving", "odom": {"x", "y", "yaw_deg"}, "odom_age_s", "battery_v", "last", "message"}
  /move?d=0.10     drive straight d metres (negative: backwards); /odom says when to stop
  /turn?deg=15     turn in place (positive: to the left, counterclockwise)
  /stop            stop now
A move is refused, and a running one is stopped, unless tag_follow.py (port 8080) reports the arm folded at
rest: the arm must never be out while the wheels turn. Moves are small and slow, with a time limit.
"""
import json
import math
import signal
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState

PORT = 8081
ARM_URL = "http://127.0.0.1:8080/status"
TOP_V, MIN_V = 0.06, 0.015            # m/s
TOP_W, MIN_W = 0.35, 0.12             # rad/s
MAX_D, MAX_DEG = 0.5, 120.0           # biggest single step
DONE_D, DONE_RAD = 0.003, math.radians(0.7)
ARM_CHECK_S = 0.2


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def folded(q):
    """Lift swung back and elbow folded: the arm's rest pose (pan and wrist don't matter)."""
    return q is not None and len(q) >= 3 and q[1] < -85 and q[2] > 80


def arm_check():
    """(ok, reason): may the wheels turn now?"""
    try:
        s = json.loads(urllib.request.urlopen(ARM_URL, timeout=0.5).read())
    except Exception as e:
        return False, f"cannot read the arm's state ({e})"
    if s.get("mode") in ("follow", "autocal", "calib", "solving"):
        return False, f"the arm is busy ({s.get('mode')})"
    if s.get("path_id") is not None and not s.get("arrived"):
        # A path can leave the folded pose and come back to it.
        return False, "the arm is following a path"
    if not folded(s.get("q_deg")):
        q = s.get("q_deg") or [None] * 3
        return False, f"the arm is not folded at rest (lift {q[1]}, elbow {q[2]})"
    if s.get("mode") == "move" and not folded(s.get("target_deg")):
        return False, "the arm is about to move"
    return True, ""


class Drive(Node):
    def __init__(self):
        super().__init__("cloth_drive")
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_subscription(Odometry, "odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(BatteryState, "battery_state", self.on_battery, qos_profile_sensor_data)
        self.odom, self.odom_t, self.battery = None, 0.0, None
        self.lock = threading.Lock()
        self.moving, self.cancel, self.last, self.message = False, False, None, "ready"

    def on_odom(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        self.odom, self.odom_t = (p.x, p.y, yaw), time.time()

    def on_battery(self, m):
        self.battery = float(m.voltage)

    def send(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def halt(self):
        for _ in range(5):
            self.send(0.0, 0.0)
            time.sleep(0.02)

    def status(self):
        o = self.odom
        return {"moving": self.moving, "message": self.message, "last": self.last,
                "odom": None if o is None else {"x": round(o[0], 4), "y": round(o[1], 4),
                                                "yaw_deg": round(math.degrees(o[2]), 2)},
                "odom_age_s": None if o is None else round(time.time() - self.odom_t, 2),
                "battery_v": None if self.battery is None else round(self.battery, 2)}

    def start(self, kind, amount):
        """kind 'd' (metres) or 'a' (radians). Returns (ok, message)."""
        with self.lock:
            if self.moving:
                return False, "already moving"
            if self.odom is None or time.time() - self.odom_t > 0.5:
                return False, "no odometry (is the bringup running?)"
            ok, why = arm_check()
            if not ok:
                self.message = "refused: " + why
                return False, self.message
            self.moving, self.cancel = True, False
            self.message = f"{'driving' if kind == 'd' else 'turning'} {amount if kind == 'd' else math.degrees(amount):+.3f}"
        threading.Thread(target=self.run_move, args=(kind, amount), daemon=True).start()
        return True, self.message

    def run_move(self, kind, amount):
        reason, t_start, t_arm = "done", time.time(), 0.0
        x0, y0, yaw0 = self.odom
        turned, yaw_prev, done = 0.0, yaw0, 0.0
        budget = 3.0 + 2.0 * (abs(amount) / TOP_V if kind == "d" else abs(amount) / TOP_W)
        log(f"start {kind} {amount:+.4f}")
        try:
            while True:
                now = time.time()
                if self.cancel:
                    reason = "stopped"
                    break
                if now - t_start > budget:
                    reason = "took too long (wheels slipping or blocked?)"
                    break
                if now - self.odom_t > 0.5:
                    reason = "odometry stopped"
                    break
                if now - t_arm > ARM_CHECK_S:
                    t_arm = now
                    ok, why = arm_check()
                    if not ok:
                        reason = "arm: " + why
                        break
                x, y, yaw = self.odom
                if kind == "d":
                    done = (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
                    rem = amount - done
                    if abs(rem) < DONE_D:
                        break
                    v = math.copysign(max(MIN_V, min(TOP_V, 0.8 * abs(rem) + 0.005)), rem)
                    self.send(v, 0.0)
                else:
                    turned += math.atan2(math.sin(yaw - yaw_prev), math.cos(yaw - yaw_prev))
                    yaw_prev = yaw
                    done = turned
                    rem = amount - turned
                    if abs(rem) < DONE_RAD:
                        break
                    w = math.copysign(max(MIN_W, min(TOP_W, 1.5 * abs(rem))), rem)
                    self.send(0.0, w)
                time.sleep(0.05)
        except Exception as e:
            reason = f"error: {e}"
        finally:
            self.halt()
            time.sleep(0.3)                                    # let it coast to a stop, then read where it is
            x, y, yaw = self.odom
            if kind == "d":
                done = (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
            else:
                done = turned + math.atan2(math.sin(yaw - yaw_prev), math.cos(yaw - yaw_prev))
            self.last = {"kind": "move" if kind == "d" else "turn", "asked": round(amount if kind == "d" else math.degrees(amount), 4),
                         "done": round(done if kind == "d" else math.degrees(done), 4), "result": reason,
                         "time": time.time()}
            self.message = f"{self.last['kind']} {reason}: asked {self.last['asked']}, did {self.last['done']}"
            log(self.message + (f"  battery {self.battery:.2f} V" if self.battery else ""))
            self.moving = False


def make_handler(node):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(url.query)
            try:
                if url.path == "/status":
                    return self.reply(node.status())
                if url.path == "/stop":
                    node.cancel = True
                    node.halt()
                    return self.reply({"ok": True, **node.status()})
                if url.path == "/move":
                    d = float(q["d"][0])
                    if not math.isfinite(d) or abs(d) > MAX_D:
                        return self.reply({"ok": False, "message": f"|d| must be at most {MAX_D} m"})
                    ok, msg = node.start("d", d)
                    return self.reply({"ok": ok, "message": msg})
                if url.path == "/turn":
                    a = float(q["deg"][0])
                    if not math.isfinite(a) or abs(a) > MAX_DEG:
                        return self.reply({"ok": False, "message": f"|deg| must be at most {MAX_DEG}"})
                    ok, msg = node.start("a", math.radians(a))
                    return self.reply({"ok": ok, "message": msg})
            except (KeyError, ValueError) as e:
                return self.reply({"ok": False, "message": f"bad request: {e}"})
            self.send_error(404)
    return Handler


def main():
    rclpy.init()
    node = Drive()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    node.halt()

    def stop(signum, frame):                                   # docker stop: wheels off first
        node.cancel = True
        node.halt()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(node))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"drive server on port {PORT}")
    t_log = 0.0
    while True:
        time.sleep(1.0)
        if time.time() - t_log > 30:
            t_log = time.time()
            log(f"battery {node.battery} V, odometry {'ok' if node.odom and time.time() - node.odom_t < 1 else 'missing'}")


if __name__ == "__main__":
    main()
