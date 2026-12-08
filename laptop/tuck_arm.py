"""Tuck the arm: open the gripper (it lets go of anything in it), close it again, and fold the arm to its rest
pose, then hand it to tag_follow's rest mode (torque off). Run it with tuck_arm.sh in the project folder.
Quit the picker first (q in its window): both would move the arm.

Where the arm is decides how:
  - reaching out or down: the gripper opens and closes where it is, then the arm folds back up the path taught
    for the pick (pick_setup.json), keeping its pan, and turns to the front at rest;
  - folded: it turns aside first (pan +90, where it carries the rag), so a cloth it lets go of falls beside the
    robot rather than onto the camera; it opens and closes there, then turns to the front.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SETUP_FILE = Path(__file__).with_name("pick_setup.json")
ASIDE_PAN = 90.0          # deg: the folded arm opens its gripper turned this far aside
OPEN_WAIT_S = 1.5         # the open gripper waits this long for a cloth to fall
SPEED = 30                # deg/s for folding and turning
GRIP_SPEED = 40


def get(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Arm:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def status(self):
        return get(self.url + "/status", 2.0)

    def wait(self, seconds):
        """Wait, asking for the status meanwhile: tag_follow.py holds the arm if nobody asks for 3 s."""
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.status()
            time.sleep(0.3)

    def pose(self, q, speed, what):
        q = [round(float(v), 1) for v in q]
        print(f"{what}: joints {q}", flush=True)
        now = self.status()["q_deg"]
        get(self.url + "/cmd/pose/" + ",".join(f"{v:.1f}" for v in q) + f"/{speed:g}")
        limit = 8 + 2 * max(abs(a - b) for a, b in zip(q, now)) / speed
        t0 = time.time()
        while True:
            time.sleep(0.2)
            s = self.status()
            if s["mode"] != "move":
                sys.exit(f"the arm stopped: {s['message']}")
            if s["arrived"] and time.time() - t0 > 0.4:
                return s
            if time.time() - t0 > limit:
                get(self.url + "/cmd/hold")
                sys.exit("the arm move took too long: it holds where it is")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="http://192.168.1.18:8080", help="tag_follow.py's address")
    args = ap.parse_args()
    S = json.loads(SETUP_FILE.read_text(encoding="utf-8"))
    rest = S["rest_deg"]                                  # pan, lift, elbow, wrist, roll
    closed, opened = S["gripper_deg"]["closed"], S["gripper_deg"]["open"]
    # the taught path, from rest down to the floor touch: (lift, elbow, wrist)
    path = [rest[1:4], *S["path_deg"]["out"], S["path_deg"]["above_low"], S["touch_deg"]["pose"][1:4]]

    arm = Arm(args.robot)
    try:
        q = arm.status()["q_deg"]
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"the arm server ({args.robot}) doesn't answer ({e}). Is the robot on and tag_follow.py running? "
                 "(start_picker.sh starts it)")
    if q is None:
        sys.exit("the arm server answers but reads no joint angles (is the arm powered?)")
    print(f"arm now: {[round(v, 1) for v in q]}", flush=True)
    pan, roll = q[0], q[4]
    folded = q[1] < -85 and q[2] > 80
    if folded:
        if abs(pan) < 60:
            arm.pose([ASIDE_PAN, *q[1:5], q[5]], SPEED, "turning the folded arm aside")
            pan = ASIDE_PAN
        arm.pose([pan, *q[1:5], opened], GRIP_SPEED, "opening the gripper")
        arm.wait(OPEN_WAIT_S)
        arm.pose([pan, *q[1:5], closed], GRIP_SPEED, "closing the gripper")
    else:
        arm.pose([*q[:5], opened], GRIP_SPEED, "opening the gripper where the arm is")
        arm.wait(OPEN_WAIT_S)
        arm.pose([*q[:5], closed], GRIP_SPEED, "closing the gripper")
        # fold back up the taught path, from its pose nearest to where the arm is; if the arm is already past
        # that pose on the way up (between it and the one above), from the one above: no dip on the way out
        def dist(a, b):
            return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
        k = min(range(len(path)), key=lambda i: dist(path[i], q[1:4]))
        if k > 0 and dist(q[1:4], path[k - 1]) < dist(path[k], path[k - 1]):
            k -= 1
        for n, i in enumerate(range(k, -1, -1)):
            arm.pose([pan, *path[i], roll, closed], SPEED, f"folding up the taught path ({n + 1}/{k + 1})")
    arm.pose([0.0, *rest[1:5], closed], SPEED, "turning to the front, at rest")
    get(arm.url + "/cmd/rest")                            # tag_follow's rest mode: torque off once there
    t0 = time.time()
    while time.time() - t0 < 15:
        s = arm.status()
        if s["mode"] == "idle":
            break
        time.sleep(0.3)
    print(f"done: {s['message']} joints {[round(v, 1) for v in s['q_deg']]}")


if __name__ == "__main__":
    main()
