"""Teach the demo the floor spot the arm reaches, and the path the arm takes to get there. Needed again only if
the arm or the camera is moved on the robot.

It records three things:
  - where a floor tag lies, seen by the camera while the arm is folded;
  - the arm's joint angles while its closed jaw tips touch the tag's centre (the arm limp, moved by hand);
  - the path the arm took from rest to get there.
`apply` writes them into pick_setup.json. The old file is kept in laptop/setup_backups/.

  python laptop/teach_reach_spot.py record 600 reach_log.json
      Put one floor tag (ID 8, 9 or 10, 30 mm) flat where the arm comfortably reaches, at least 10 cm in front of
      the camera lens and nearer the camera than any other tag in view (the nearest tag is taken as the spot).
      Keep the arm folded for 3 s so the camera sees the tag. Then move the limp arm by hand, gripper closed,
      until the jaw tips touch the tag's centre; hold still 3 s; fold the arm back to rest.
  python laptop/teach_reach_spot.py apply reach_log.json

Needs tag_follow.py running on the robot (port 8080) with the torque off ("Go to rest" on its page). The floor
plane in pick_setup.json (measured with robot/floor_check.py) stays as it is.
"""
import argparse
import json
import math
import shutil
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from arm_path import kinematics
from floor import Floor, load_camera
from robot_link import robot_ip

HERE = Path(__file__).resolve().parent
SETUP_FILE = HERE / "pick_setup.json"
TAG_IDS = (8, 9, 10)


def folded(q):
    return q is not None and q[1] < -85 and q[2] > 80


def tips_down(kin, q):
    """The model's jaw-tip height is off in absolute terms, but it tells a floor touch (well below the base) from
    rest."""
    return kin.tcp_pose(np.radians(q[:5]))[2, 3] < -0.06


def tag_detector():
    """An ArUco detector tuned for tags seen almost edge-on (as in robot/floor_check.py)."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.01
    params.polygonalApproxAccuracyRate = 0.05
    params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 3, 53, 4
    params.perspectiveRemovePixelPerCell = 8
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2
    params.minCornerDistanceRate = 0.01
    params.maxErroneousBitsInBorderRate = 0.5
    params.errorCorrectionRate = 0.8
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)


def record(robot, seconds, out):
    """Log the arm's joints (10 a second) and the floor tags the camera sees (4 a second) for `seconds`."""
    kin = kinematics()
    detector = tag_detector()
    data = {"status": [], "tags": []}
    latest = {"q": None}
    stop = time.time() + seconds

    def ask_status_forever():
        while time.time() < stop:
            try:
                s = json.loads(urllib.request.urlopen(robot + "/status", timeout=2).read())
                ok = s["q_deg"] is not None and "not answering" not in (s["message"] or "")
                data["status"].append({"t": time.time(), "q_deg": s["q_deg"], "arm_ok": ok, "torque": s["torque"]})
                latest["q"] = s["q_deg"] if ok else None
            except Exception as e:
                print("status failed:", e, flush=True)
            time.sleep(0.1)
    threading.Thread(target=ask_status_forever, daemon=True).start()

    seen_said, touch_said, save_time = False, False, 0.0
    while time.time() < stop:
        try:
            reply = urllib.request.urlopen(robot + "/frame.jpg", timeout=3)
            picture = cv2.imdecode(np.frombuffer(reply.read(), np.uint8), cv2.IMREAD_COLOR)
        except Exception as e:
            print("frame failed:", e, flush=True)
            time.sleep(1)
            continue
        q = latest["q"]
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
        tags = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in TAG_IDS:
                    tags[int(i)] = c.reshape(4, 2).mean(0).tolist()
        data["tags"].append({"t": time.time(), "folded": folded(q), "tags": tags})
        if tags and folded(q) and not seen_said:
            print(time.strftime("%H:%M:%S"), "camera sees tag(s)",
                  {k: np.round(v).astype(int).tolist() for k, v in tags.items()}, flush=True)
            seen_said = True
        # say so as soon as a touch is held: joints still for 2 s with the tips down
        recent = [s for s in data["status"][-25:] if s["arm_ok"]]
        if len(recent) >= 20 and not touch_said:
            qq = np.array([s["q_deg"][:5] for s in recent])
            if np.ptp(qq, 0).max() < 0.6 and tips_down(kin, qq[-1]) and recent[-1]["t"] - recent[0]["t"] >= 2.0:
                print(time.strftime("%H:%M:%S"), "touch recorded:", np.round(qq[-1], 1).tolist(), flush=True)
                touch_said = True
        if time.time() - save_time > 2:
            Path(out).write_text(json.dumps(data))
            save_time = time.time()
        time.sleep(0.25)
    Path(out).write_text(json.dumps(data))
    print(f"saved {len(data['status'])} arm readings and {len(data['tags'])} frames to {out}", flush=True)


def find_touches(kin, t, q):
    """Stretches of 2 s or more with every joint within 0.4 deg and the jaw tips down:
    [(start time, end time, first index, last index, median joints)]."""
    touches = []
    i = 0
    while i < len(q):
        j = i
        while j + 1 < len(q) and np.abs(q[j + 1, :5] - np.median(q[i:j + 2, :5], 0)).max() < 0.4:
            j += 1
        if t[j] - t[i] >= 2.0 and tips_down(kin, np.median(q[i:j + 1], 0)):
            touches.append((t[i], t[j], i, j, np.median(q[i:j + 1], 0)))
        i = j + 1
    return touches


def apply(log_file, setup_file=SETUP_FILE, tag=None):
    kin = kinematics()
    data = json.loads(Path(log_file).read_text())
    readings = [s for s in data["status"] if s["arm_ok"]]
    t = np.array([s["t"] for s in readings])
    q = np.array([s["q_deg"] for s in readings])
    touches = find_touches(kin, t, q)
    if not touches:
        raise SystemExit("no touch found (still for 2 s with the tips down)")
    for touch in touches:
        print(f"touch at {time.strftime('%H:%M:%S', time.localtime(touch[0]))}: {touch[1] - touch[0]:.1f} s, "
              f"joints {np.round(touch[4], 1).tolist()}")
    setup_file = Path(setup_file)
    setup = json.loads(setup_file.read_text())
    K, D = load_camera()
    floor = Floor(setup, K, D)

    # the tags: their median pixel over the last frames before the first touch, with the arm folded
    rows = [r for r in data["tags"] if r["folded"] and r["t"] < touches[0][0] and r["tags"]]
    seen = {}
    for k in {k for r in rows for k in r["tags"]}:
        pixels = [r["tags"][k] for r in rows if k in r["tags"]][-20:]
        if len(pixels) >= 3:
            seen[k] = np.median(pixels, 0)
    if not seen:
        raise SystemExit("no tag seen steadily (3+ frames) while the arm was folded before the touch")
    ground = {k: floor.to_ground([v])[0] for k, v in seen.items()}
    for k in sorted(seen):
        print(f"   tag {k}: pixel {np.round(seen[k]).astype(int).tolist()}, {ground[k][0] * 100:.1f} cm ahead, "
              f"{ground[k][1] * 100:+.1f} cm left")
    if tag is not None:
        tag_id = str(tag)
    else:
        nearest = sorted(ground, key=lambda k: ground[k][0])
        if len(nearest) == 1 or ground[nearest[1]][0] - ground[nearest[0]][0] > 0.03:
            tag_id = nearest[0]                    # one tag clearly nearer: it was put there to be the spot
        else:
            tag_id = min(ground, key=lambda k: abs(ground[k][1]))   # otherwise the one straight ahead
    if tag_id not in seen:
        raise SystemExit(f"tag {tag_id} was not seen")
    px, g = seen[tag_id], ground[tag_id]

    # the touch on that tag: the one whose pan is nearest what the tag's sideways position needs
    td = setup["touch_deg"]
    expect = td["pose"][0] + td["pan_per_m_left"] * (g[1] - setup["spot"]["ground_m"][1])
    _, _, i0, _, touch = min(touches, key=lambda tt: abs(tt[4][0] - expect))
    print(f"spot: tag {tag_id}; its touch has pan {touch[0]:.1f} deg (expected about {expect:.1f})")
    print(f"tag {tag_id} at pixel {np.round(px, 1).tolist()} -> {g[0] * 100:.1f} cm ahead, {g[1] * 100:+.1f} cm left")

    # the path out: from the last folded reading before the touch to the touch, thinned to steps of about 15 deg
    k0 = max(k for k in range(i0) if folded(q[k]))
    path = q[k0:i0 + 1, 1:4]
    keep = [path[0]]
    for p in path[1:]:
        if np.abs(p - keep[-1]).max() >= 15:
            keep.append(p)
    touch_lew = touch[1:4]
    far = [p for p in keep if np.abs(p - touch_lew).max() >= 30]
    near = [p for p in path if np.abs(p - touch_lew).max() >= 15]
    out_path = [np.round(p, 1).tolist() for p in far[1:]] or [np.round(path[len(path) // 2], 1).tolist()]
    above_low = np.round(near[-1], 1).tolist() if near else out_path[-1]

    # sideways: how far the arm's pan axis is behind the camera (from the first teaching), and the new spot's
    # distance from it, give how much pan one metre to the left needs
    old_spot = np.array(setup["spot"]["ground_m"])
    r_old = -math.degrees(1.0) / setup["touch_deg"].get("pan_per_m_left_ref", setup["touch_deg"]["pan_per_m_left"])
    axis_fwd = setup["touch_deg"].get("pan_axis_fwd_m", old_spot[0] - r_old)
    r_new = math.hypot(g[0] - axis_fwd, g[1])
    print(f"pan axis about {-axis_fwd * 100:.0f} cm behind the camera; new spot {r_new * 100:.1f} cm from it "
          f"(old {r_old * 100:.1f})")

    backups = setup_file.parent / "setup_backups"
    backups.mkdir(exist_ok=True)
    backup = backups / f"pick_setup_before_{time.strftime('%Y%m%d_%H%M%S')}.json"
    shutil.copy(setup_file, backup)
    setup["made"] = f"{time.strftime('%Y-%m-%d %H:%M')}: reach spot from teach_reach_spot.py ({Path(log_file).name})"
    setup["spot"] = {"why": f"where the jaw tips touched the floor at tag {tag_id} (touch pose below)", "tag": tag_id,
                     "pixel": px.tolist(), "ground_m": g.tolist()}
    setup["touch_deg"] = {"pose": np.round(touch[:5], 1).tolist(), "pan_per_m_left": -math.degrees(1.0) / r_new,
                          "pan_per_m_left_ref": -math.degrees(1.0) / r_old, "pan_axis_fwd_m": axis_fwd}
    setup["path_deg"] = {"why": "lift, elbow, wrist_flex along the path the arm was moved by hand from rest to the floor",
                         "out": out_path, "above_low": above_low}
    setup_file.write_text(json.dumps(setup, indent=1))
    print("path out:", out_path, "\nabove the spot:", above_low)
    print(f"wrote {setup_file} (the old one is kept as {backup})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="log the arm and the floor tags while you teach the touch by hand")
    rec.add_argument("seconds", type=float)
    rec.add_argument("log", help="where to save the log (JSON)")
    rec.add_argument("--robot", default=f"http://{robot_ip()}:8080", help="tag_follow.py's address")
    app = sub.add_parser("apply", help="write a recorded touch into pick_setup.json")
    app.add_argument("log")
    app.add_argument("--setup", default=str(SETUP_FILE), help="the setup file to update")
    app.add_argument("--tag", default=None, help="use this tag as the spot (default: the nearest)")
    args = ap.parse_args()
    if args.command == "record":
        record(args.robot.rstrip("/"), args.seconds, args.log)
    else:
        apply(args.log, args.setup, args.tag)


if __name__ == "__main__":
    main()
