#!/usr/bin/env python3
"""Make the SO-101 gripper go to an ArUco tag that the C922 camera sees, and follow the tag as it moves.

Run on the robot:   ~/arm-venv/bin/python tag_follow.py
Then open http://<robot-ip>:8080 on a laptop on the same Wi-Fi and follow the steps on the page.

  1. Camera-to-arm calibration: once, and again whenever the camera or the arm is moved on the robot.
     Tape a small tag (ID 11, 25 mm) flat on the gripper body. Put the arm where the camera sees that
     tag well, click Hold still, then Auto-calibrate: the arm moves itself through about 35 poses around
     that one and records the tag at each. (Or capture by hand with the arm limp, which is less accurate:
     pushing on the arm shifts it.) The solve finds where the camera sits relative to the arm's base. It
     also finds where the tag sits on the gripper and small corrections to the lift, elbow and wrist zero
     angles. It does this by matching the tag corners the camera sees against where the arm's kinematics
     put them.
  2. Follow: hold up any other tag. The arm puts the point between its jaw tips a set distance in front
     of the tag (the "standoff"), and keeps doing so as the tag moves.

The picker uses /cmd/pose/<6 angles in degrees>[/<deg per s>] for individual poses and
/cmd/path/<deg per s>/<pose>/<pose>/... for smooth joint paths. Both stay in "move" mode with torque
on at the end. Both are refused while drive_server.py on port 8081 reports wheel motion.

Needs the camera calibration (c922_640x480.yaml, valid with autofocus off at its fixed focus) and
LeRobot's arm calibration (ember_arm.json). Results go to ~/tagfollow/. Needs only OpenCV, numpy and
the Feetech servo SDK that LeRobot installs.
"""
import fcntl
import json
import os
import re
import signal
import struct
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import scservo_sdk as scs

try:                       # a USB serial adapter that drops off the bus raises termios.error, not IOError
    import termios
    PORT_ERRORS = (IOError, termios.error)
except ImportError:        # (not on Windows, where only the tests run)
    PORT_ERRORS = (IOError,)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # also when run with python -I, which leaves the script's folder out
import so101_kinematics as kin  # noqa: E402
from arm_trajectory import JointTrajectory, parse_path  # noqa: E402

OUT = Path.home() / "tagfollow"


def find(name, repo_dir):
    """A data file next to this script (as copied to the robot), else in its place in the repo."""
    return HERE / name if (HERE / name).exists() else HERE.parent / repo_dir / name


CAMERA_YAML = find("c922_640x480.yaml", "cameras/calibration")
TAG_SIZES_YAML = find("aruco_tag_sizes.yaml", "cameras/calibration_prints")
ARM_CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/ember_arm.json"
CAM_TO_ARM = OUT / "cam_to_arm.json"
SAMPLES_FILE = OUT / "calib_samples.json"

DEVICE = "/dev/v4l/by-id/usb-046d_C922_Pro_Stream_Webcam_2F4A9C2F-video-index0"
ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB0181424-if00"
W, H = 640, 480
HTTP_PORT = 8080
DETECT_HZ = 15                     # tag searches per second
CONTROL_HZ = 30                    # arm reads and goal updates per second
GRIPPER_TAG = 11                   # default ID of the tag taped to the gripper (calibration only)
MIN_SAMPLES = 12
STILL_S, STILL_RAD = 0.6, np.radians(0.4)   # joints moving less than this over STILL_S count as still
NEW_SAMPLE_RAD = np.radians(8)     # a new sample's joints must differ this much from every saved one
JOINT_MARGIN = np.radians(3)       # goals stay this far inside the calibrated joint ranges
OFFSET_JOINTS = [1, 2, 3]          # lift, elbow, wrist_flex: zero-angle corrections the calibration fits
OFFSET_SIGMA = np.radians(5)       # ...expected to be within a few degrees
FLOOR_WEIGHT_PX = 10.0             # a floor prior one standard deviation off costs like a 10 px corner error
REST_DEG = [0, -105, 98, 45, 0]    # the folded pose the arm rests in (clipped to the joint ranges)
REST_SPEED = np.radians(30)
SPEED_DEG = 45                     # default top joint speed while following, degrees per second
STANDOFF_M = 0.05                  # default gap between the jaw tips and the tag
FOOTPRINT_R_M, Z_MIN_M = 0.12, 0.03   # within this distance of the arm's axis (over the robot), stay this high
FLOOR_Z_M = -0.25                  # never aim the jaw tips lower than this (base frame), anywhere
CAMERA_KEEPOUT_M = 0.08            # no arm joint may be sent closer than this to the camera
HOLD_GAIN, HOLD_BIAS_MAX = 1.5, np.radians(6)   # slow correction of gravity sag while following/holding

# Auto-calibration: the arm moves itself through poses around the one it starts in.
AUTOCAL_STEPS_DEG = [(6, 0, 0, 0, 0), (-6, 0, 0, 0, 0), (0, 5, 0, 0, 0), (0, -5, 0, 0, 0), (0, 0, 7, 0, 0),
                     (0, 0, -7, 0, 0), (0, 0, 0, 10, 0), (0, 0, 0, -10, 0), (0, 0, 0, 0, 15), (0, 0, 0, 0, -15)]
AUTOCAL_SPAN_DEG = np.array([15, 12, 15, 20, 30])   # how far phase 2 may go from the start pose, per joint
AUTOCAL_PHASE2 = 24                # poses chosen in phase 2
AUTOCAL_MIN_DEPTH_M = 0.11         # phase 2 keeps the gripper tag at least this far from the camera
AUTOCAL_SPEED = np.radians(30)
TAG_LOST_S = 0.7
# Following only trusts a tag position after it repeats: one false or flipped detection (seen: tag 2
# "at 1.4 m" for a single frame) must not make the arm lunge.
FOLLOW_MAX_CAM_DIST_M = 0.8        # tags farther than this from the camera are ignored when following
JUMP_M = 0.10                      # a detection this far from the tracked position is a jump...
CONFIRM_FRAMES, CONFIRM_M = 3, 0.06   # ...accepted only after this many detections in a row agree this well
FOLLOW_MAX_MISS_M = 0.08           # goals farther out of reach than this: hold instead of stretching
HEARTBEAT_S = 3.0                  # following stops (arm holds) if the web page stops polling this long
BLOCKED_RAD, BLOCKED_S = np.radians(20), 0.5   # a joint this far behind its command for this long = blocked
TEMP_LIMIT_C = 65
PAN_AXIS_XY = np.array([0.0388353, 0.0])       # where shoulder_pan's axis meets the base plane
MOVE_SPEED_DEG = 30                # default top joint speed of /cmd/pose moves, degrees per second
DRIVE_STATUS_URL = "http://127.0.0.1:8081/status"   # drive_server.py (wheels); no answer = not driving

ADDR_TORQUE, ADDR_GOAL, ADDR_POS, ADDR_VOLT, ADDR_TEMP = 40, 42, 56, 62, 63
ADDR_LOCK, ADDR_MIN_POS, ADDR_TORQUE_LIMIT = 55, 9, 48
# Gripper strength. LeRobot sets the gripper up gently: torque cap 50 %, current limit ~1.6 A, and after 2 s
# above 25 % load it drops to 20 % (a held towel slipped out). For gripping cloth it gets the arm joints' torque
# cap and current limit (~2 A), the factory stiffness, a torque cap of 80 % so the overload protection (now at
# 90 %) never cuts in, and its closed limit moved GRIP_SQUEEZE_TICKS past where the jaws touch, so a command
# there keeps pressing on whatever is between them. The closed limit is put back when this program exits.
GRIP_REGS = [(21, 1, 32), (16, 2, 1000), (28, 2, 310), (36, 1, 90)]   # (address, bytes, value), EEPROM:
#            P_Coefficient, Max_Torque_Limit, Protection_Current (x 6.5 mA), Overload_Torque (%)
GRIP_TORQUE_LIMIT = 800            # RAM, per mille of full torque
GRIP_SQUEEZE_TICKS = 100           # ~8.8 degrees past closed
VIDIOC_S_CTRL = 0xC008561C
FOCUS_AUTO, FOCUS_ABSOLUTE, ZOOM_ABSOLUTE = 0x009A090C, 0x009A090A, 0x009A090D
FONT = cv2.FONT_HERSHEY_SIMPLEX
cv2.setNumThreads(2)
try:                                   # no per-frame drawFrameAxes warnings in the log (not in every build)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(2)             # 2 = errors only


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


class Abort(Exception):
    """The auto-calibration was stopped (Hold, Rest, page closed, or a blocked joint)."""


# ---------------------------------------------------------------- files

def load_camera(path):
    """K, D and the fixed focus value the calibration is valid for, from a ROS camera_info YAML."""
    text = path.read_text()

    def data(key):
        m = re.search(key + r":.*?data:\s*\[([^\]]*)\]", text, re.S)
        return np.array([float(v) for v in m.group(1).split(",")])
    m = re.search(r"focus_absolute=(\d+)", text)
    return data("camera_matrix").reshape(3, 3), data("distortion_coefficients"), int(m.group(1)) if m else 0


def load_tag_sizes(path):
    return {int(i): float(s) for i, s in re.findall(r"^\s+(\d+):\s*([0-9.]+)\s*$", path.read_text(), re.M)}


# ---------------------------------------------------------------- geometry

def tag_corners_3d(size):
    """Corners in the tag's frame, in the order ArUco reports them (OpenCV's IPPE_SQUARE convention)."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def tf(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv_tf(T):
    return tf(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def rodrigues(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def project(K, D, pts):
    """Pixel coordinates of camera-frame points (N, 3) under OpenCV's plumb_bob lens model."""
    z = np.maximum(pts[:, 2], 1e-3)
    x, y = pts[:, 0] / z, pts[:, 1] / z
    k1, k2, p1, p2, k3 = (list(np.ravel(D)) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)


def kabsch(a, b):
    """R, t that minimise |R a_i + t - b_i| over point pairs (N, 3)."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def robust_mean_rotation(Rs, inlier_deg=20):
    """Average of the largest group of rotations that agree within inlier_deg (ignores flipped tag poses)."""
    def angle(a, b):
        return np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
    best = max(range(len(Rs)), key=lambda i: sum(angle(Rs[i], r) < inlier_deg for r in Rs))
    group = [r for r in Rs if angle(Rs[best], r) < inlier_deg]
    U, _, Vt = np.linalg.svd(sum(group))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def levenberg_marquardt(resid, jac, x, iters=60):
    r = resid(x)
    cost, lam = r @ r, 1e-3
    for _ in range(iters):
        J = jac(x, r)
        A, g = J.T @ J, J.T @ r
        improved = False
        while lam < 1e10:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            r_new = resid(x + step)
            if r_new @ r_new < cost:
                gain = cost - r_new @ r_new
                x, r, cost, lam, improved = x + step, r_new, r_new @ r_new, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or gain < 1e-9 * cost:
            break
    return x


def solve_cam_to_arm(samples, K, D, floor=None, touches=None):
    """Fit camera pose, tag-on-gripper pose and joint zero corrections to the saved samples.

    Each sample is the arm's joint angles plus the gripper tag's four corners in the image. Model:
    corners = project(T_cam_base * FK(q + dq) * T_gripper_tag * tag_corner). Least squares on pixels.

    Poses from a small region can't tell a tilted camera from a shoulder/elbow zero error. `floor` pins the
    camera to the floor measured by floor_check.py, with the arm's base parallel to the floor:
    {"up_cam": floor normal in camera coordinates, "up_sigma_deg": ...,
     "cam_z_m": camera height in the base frame (camera above floor - base above floor), "z_sigma_m": ...};
    either part may be left out. `touches` are moments when the jaw tips touched a point the camera
    measured: [{"q": joint angles (rad), "p_cam": that point in camera coordinates (m), "sigma_m": ...}].
    """
    q = np.array([s["q"][:5] for s in samples])
    corners = np.array([s["corners"] for s in samples], float)       # (N, 4, 2)
    obj = tag_corners_3d(samples[0]["size"])
    n = len(samples)

    # Start: tag pose per image (PnP), then the camera pose from tag positions alone, alternating
    # between a rigid fit and the tag's offset on the gripper.
    R_ct, t_ct = [], []
    for c in corners:
        _, rvec, tvec = cv2.solvePnP(obj, c, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        R_ct.append(rodrigues(rvec))
        t_ct.append(tvec.ravel())
    t_ct = np.array(t_ct)
    G = [kin.gripper_pose(qi) for qi in q]
    p = np.zeros(3)
    for _ in range(50):
        R, t = kabsch(np.array([g[:3, :3] @ p + g[:3, 3] for g in G]), t_ct)
        A = np.vstack([R @ g[:3, :3] for g in G])
        y = np.concatenate([t_ct[i] - t - R @ G[i][:3, 3] for i in range(n)])
        p = np.linalg.lstsq(A, y, rcond=None)[0]
    R_gt = robust_mean_rotation([g[:3, :3].T @ R.T @ rc for g, rc in zip(G, R_ct)])
    x0 = np.concatenate([cv2.Rodrigues(R)[0].ravel(), t, cv2.Rodrigues(R_gt)[0].ravel(), p, np.zeros(3)])

    def unpack(x):
        dq = np.zeros(5)
        dq[OFFSET_JOINTS] = x[12:15]
        return tf(rodrigues(x[:3]), x[3:6]), tf(rodrigues(x[6:9]), x[9:12]), dq

    def predict(x, use, G=None):
        T_cb, T_gt, dq = unpack(x)
        if G is None:
            G = [kin.gripper_pose(q[i] + dq) for i in use]
        pts = np.concatenate([obj @ T[:3, :3].T + T[:3, 3] for T in (T_cb @ g @ T_gt for g in G)])
        return project(K, D, pts).reshape(len(use), 4, 2), G

    def floor_resid(xx):
        """Floor and touch priors, scaled so that one standard deviation costs like FLOOR_WEIGHT_PX pixels."""
        out = []
        if floor:
            T_bc = inv_tf(tf(rodrigues(xx[:3]), xx[3:6]))
            if floor.get("up_cam") is not None:          # the floor's normal must be the base's +z
                tilt = T_bc[:3, :3] @ np.asarray(floor["up_cam"], float)
                out += list(tilt[:2] / np.radians(floor.get("up_sigma_deg", 0.5)))
            if floor.get("cam_z_m") is not None:
                out.append((T_bc[2, 3] - floor["cam_z_m"]) / floor.get("z_sigma_m", 0.005))
        if touches:                                      # jaw tips (arm model) = the point the camera saw
            T_cb, _, dq = unpack(xx)
            for tch in touches:
                p = kin.tcp_pose(np.asarray(tch["q"][:5], float) + dq)[:3, 3]
                out += list((T_cb[:3, :3] @ p + T_cb[:3, 3] - np.asarray(tch["p_cam"], float))
                            / tch.get("sigma_m", 0.007))
        return np.array(out) * FLOOR_WEIGHT_PX

    def fit(use, x):
        def resid(xx, G=None):
            pred, _ = predict(xx, use, G)
            return np.concatenate([(pred - corners[use]).ravel(), xx[12:15] / OFFSET_SIGMA, floor_resid(xx)])

        def jac(xx, r):
            _, G = predict(xx, use)
            J = np.zeros((r.size, xx.size))
            for k in range(xx.size):
                dx = np.zeros(xx.size)
                dx[k] = 1e-6
                J[:, k] = (resid(xx + dx, G if k < 12 else None) - r) / 1e-6   # FK only changes with dq
            return J
        return levenberg_marquardt(resid, jac, x)

    use = list(range(n))
    x = fit(use, x0)
    per = np.sqrt(((predict(x, range(n))[0] - corners) ** 2).sum(2).mean(1))   # RMS px per sample
    keep = [i for i in range(n) if per[i] <= max(3 * np.median(per), 2.0)]
    if len(keep) < n and len(keep) >= MIN_SAMPLES:
        use = keep
        x = fit(use, x)
        per = np.sqrt(((predict(x, range(n))[0] - corners) ** 2).sum(2).mean(1))
    T_cb, T_gt, dq = unpack(x)
    pred_centres = np.array([(T_cb @ kin.gripper_pose(qi + dq) @ T_gt)[:3, 3] for qi in q])
    err3d = np.linalg.norm(pred_centres - t_ct, axis=1)
    return {"T_cam_base": T_cb, "T_base_cam": inv_tf(T_cb), "T_gripper_tag": T_gt, "dq": dq,
            "rms_px": float(np.sqrt((per[use] ** 2).mean())), "per_sample_px": per, "used": use,
            "err3d_mm_median": float(np.median(err3d[use]) * 1000)}


# ---------------------------------------------------------------- hardware

class Camera:
    """The C922 at 640x480 with autofocus off and the calibrated fixed focus; reopens after USB resets."""

    def __init__(self, focus):
        self.lock = threading.Lock()
        self.focus = focus
        self.reconnects = 0
        self.cap, self.fd = None, None
        frame = self._open()
        if frame is None:
            raise SystemExit(f"camera did not deliver {W}x{H} frames")
        self.frame, self.seq = frame, 1
        threading.Thread(target=self._reader, daemon=True).start()

    def _open(self):
        if not os.path.exists(DEVICE):
            return None
        cap = cv2.VideoCapture(os.path.realpath(DEVICE), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        ok, frame = cap.read()
        if not ok or frame.shape[:2] != (H, W):
            cap.release()
            return None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
        self.cap, self.fd = cap, os.open(DEVICE, os.O_RDWR)
        for cid, value in ((ZOOM_ABSOLUTE, 100), (FOCUS_AUTO, 0), (FOCUS_ABSOLUTE, self.focus)):
            fcntl.ioctl(self.fd, VIDIOC_S_CTRL, struct.pack("Ii", cid, value))
        return frame

    def _reader(self):
        fails = 0
        while True:
            ok, frame = self.cap.read()
            if ok:
                fails = 0
                with self.lock:
                    self.frame, self.seq = frame, self.seq + 1
                continue
            fails += 1
            if fails < 10:
                time.sleep(0.05)
                continue
            self.cap.release()
            while True:
                time.sleep(1.0)
                try:
                    frame = self._open()
                except OSError:
                    frame = None
                if frame is not None:
                    break
            self.reconnects += 1
            fails = 0

    def latest(self):
        with self.lock:
            return self.frame, self.seq


class Arm:
    """The six STS3215 servos, in LeRobot's calibrated units: radians from the middle of each joint's range."""

    def __init__(self):
        cal = json.loads(ARM_CAL.read_text())
        self.names = kin.JOINTS + ["gripper"]
        self.ids = [cal[n]["id"] for n in self.names]
        self.lo = np.array([cal[n]["range_min"] for n in self.names], float)
        self.hi = np.array([cal[n]["range_max"] for n in self.names], float)
        self.mid = (self.lo + self.hi) / 2
        self.ph = scs.PortHandler(ARM_PORT)
        try:       # LeRobot's fix for the SDK's packet timeout (needed for reliable group reads)
            from lerobot.motors.feetech.feetech import patch_setPacketTimeout
            self.ph.setPacketTimeout = patch_setPacketTimeout.__get__(self.ph, scs.PortHandler)
        except ImportError:
            pass
        if not self.ph.openPort() or not self.ph.setBaudRate(1_000_000):
            raise SystemExit(f"cannot open the arm's serial port {ARM_PORT}")
        self.pk = scs.PacketHandler(0)
        self.reader = scs.GroupSyncRead(self.ph, self.pk, ADDR_POS, 2)
        for i in self.ids:
            self.reader.addParam(i)
        self.writer = scs.GroupSyncWrite(self.ph, self.pk, ADDR_GOAL, 2)
        self.grip_closed = int(self.lo[5])                 # where the jaws touch (the calibration's range end)
        self.setup_gripper(squeeze=True)
        self.lo[5] -= GRIP_SQUEEZE_TICKS                    # commands may now go past closed (mid stays put)

    def setup_gripper(self, squeeze):
        """squeeze=True: the gripping settings above. False: put the closed limit back where the jaws touch."""
        gid = self.ids[5]

        def write(addr, n, value):
            for attempt in range(3):
                fn = self.pk.write2ByteTxRx if n == 2 else self.pk.write1ByteTxRx
                res, err = fn(self.ph, gid, addr, int(value))
                if res == scs.COMM_SUCCESS:
                    return
            raise IOError(f"gripper register {addr} not written")
        write(ADDR_LOCK, 1, 0)
        try:
            if squeeze:
                for addr, n, value in GRIP_REGS:
                    write(addr, n, value)
            write(ADDR_MIN_POS, 2, self.grip_closed - (GRIP_SQUEEZE_TICKS if squeeze else 0))
        finally:
            write(ADDR_LOCK, 1, 1)
        if squeeze:
            write(ADDR_TORQUE_LIMIT, 2, GRIP_TORQUE_LIMIT)

    def restore_gripper(self):
        try:
            self.setup_gripper(squeeze=False)
        except Exception as e:
            print(f"could not put the gripper's closed limit back: {e}", flush=True)

    def reopen(self):
        """Open the serial port again, e.g. after a USB reset: the adapter comes back under a new /dev/ttyACM*
        name, but its /dev/serial/by-id path (ARM_PORT) follows it."""
        try:
            self.ph.ser.close()
        except Exception:
            pass
        self.ph.is_open = False
        # The SDK marks the port busy at the start of every packet and clears it at the end; a packet cut
        # short by an exception leaves it marked, and every later call then fails with "Port is in use".
        self.ph.is_using = False
        if not self.ph.openPort():                 # opens ARM_PORT again at the stored 1 Mbaud
            raise IOError(f"cannot reopen {ARM_PORT}")

    def ticks_to_rad(self, t):
        return (np.asarray(t, float) - self.mid) * 2 * np.pi / 4095

    def rad_to_ticks(self, q):
        return np.clip(np.round(np.asarray(q, float) * 4095 / (2 * np.pi) + self.mid), self.lo, self.hi)

    def read_ticks(self):
        res = self.reader.txRxPacket()
        if res != scs.COMM_SUCCESS:
            raise IOError(self.pk.getTxRxResult(res))
        out = []
        for i in self.ids:
            if not self.reader.isAvailable(i, ADDR_POS, 2):
                raise IOError(f"no position from servo {i}")
            v = self.reader.getData(i, ADDR_POS, 2)
            out.append(-(v & 0x7FFF) if v & 0x8000 else v)
        return np.array(out, float)

    def write_goal(self, ticks):
        self.writer.clearParam()
        for i, t in zip(self.ids, np.asarray(ticks).astype(int)):
            self.writer.addParam(i, [t & 0xFF, (t >> 8) & 0xFF])
        res = self.writer.txPacket()
        if res != scs.COMM_SUCCESS:
            raise IOError(self.pk.getTxRxResult(res))

    def set_torque(self, on):
        for i in self.ids:
            for attempt in range(3):
                res, err = self.pk.write1ByteTxRx(self.ph, i, ADDR_TORQUE, int(on))
                if res == scs.COMM_SUCCESS:
                    break
            else:
                raise IOError(f"servo {i} did not take torque {'on' if on else 'off'}")

    def read_health(self):
        """(temperatures C, voltages V); None for a servo that didn't answer."""
        temps, volts = [], []
        for i in self.ids:
            t, r1, _ = self.pk.read1ByteTxRx(self.ph, i, ADDR_TEMP)
            v, r2, _ = self.pk.read1ByteTxRx(self.ph, i, ADDR_VOLT)
            temps.append(t if r1 == scs.COMM_SUCCESS else None)
            volts.append(v / 10 if r2 == scs.COMM_SUCCESS else None)
        return temps, volts


def wheels_moving():
    """True if drive_server.py says the TurtleBot is driving. No answer (not running) counts as not driving."""
    try:
        return bool(json.loads(urllib.request.urlopen(DRIVE_STATUS_URL, timeout=0.3).read()).get("moving"))
    except Exception:
        return False


def pt(p):
    return int(round(p[0])), int(round(p[1]))


def outlined(img, text, org, scale=0.5, color=(255, 255, 255)):
    org = pt(org)
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- the app

class App:
    def __init__(self):
        OUT.mkdir(exist_ok=True)
        (OUT / "calib_frames").mkdir(exist_ok=True)
        self.K, self.D, focus = load_camera(CAMERA_YAML)
        self.tag_sizes = load_tag_sizes(TAG_SIZES_YAML)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        self.arm = Arm()
        self.lim = np.stack([self.arm.ticks_to_rad(self.arm.lo), self.arm.ticks_to_rad(self.arm.hi)], 1)
        self.cam = Camera(focus)

        self.lock = threading.RLock()  # re-entrant: the Ctrl-C handler may run while the main thread holds it
        self.mode = "idle"             # idle | calib | solving | autocal | follow | hold | rest | move
        self.move_goal, self.move_speed = None, np.radians(MOVE_SPEED_DEG)   # for mode "move"
        self.path_goals, self.trajectory, self.path_id = None, None, 0
        self.torque_on = False
        self.exiting = False
        self.message = "Ready. Arm is limp (torque off)."
        self.grip_tag = GRIPPER_TAG
        self.target_id = None          # None: follow any tag except the gripper tag
        self.standoff = STANDOFF_M
        self.speed = np.radians(SPEED_DEG)
        self.q_now, self.q_hist = None, deque()
        self.q_cmd, self.q_target = None, None
        self.bias = np.zeros(6)        # added to the goals to cancel gravity sag (follow/hold only)
        self.health = ""
        self.fps = self.arm_hz = 0.0
        self.last_poll = time.time()
        self.tags, self.det_seq, self.last_frame = {}, 0, None
        self.follow_id = None
        self.tag_filt, self.tag_seen_t, self.goal_tag, self.goal, self.goal_text = None, 0.0, None, None, ""
        self.goal_kind = None
        self.pending = []              # (time, position) of unconfirmed tag detections (see update_follow)
        self.last_grip_corners = None
        self.flash_until = 0.0
        self.jpeg, self.jpeg_n, self.viewers = b"", 0, 0
        self.cond = threading.Condition()

        self.samples = json.loads(SAMPLES_FILE.read_text()) if SAMPLES_FILE.exists() else []
        self.calib = None
        if CAM_TO_ARM.exists():
            self.calib = self.load_calib(json.loads(CAM_TO_ARM.read_text()))
            self.message += f" Camera-to-arm calibration loaded ({self.calib['summary']})."
        threading.Thread(target=self.control_loop, daemon=True).start()

    # ------------------------------------------------------------ commands from the page
    def command(self, path):
        parts = path.strip("/").split("/")
        cmd, arg = parts[0], (parts[1] if len(parts) > 1 else "")
        driving = cmd in ("pose", "path") and wheels_moving()  # before the lock (it's a web request)
        with self.lock:
            busy = self.mode in ("solving", "autocal")
            if cmd not in ("standoff_up", "standoff_down", "speed_up", "speed_down"):
                log(f"command {path} (mode {self.mode})")
            if cmd == "autocal" and not busy:
                if self.mode not in ("idle", "calib", "hold"):
                    self.message = "Click Hold still (or put the arm in place while it is limp) before Auto-calibrate."
                else:
                    self.mode, self.last_poll = "autocal", time.time()
                    self.message = "Auto-calibration starting: the arm will move by itself. Keep clear."
                    threading.Thread(target=self.run_autocal, daemon=True).start()
            elif cmd == "calib_start" and not busy:
                if self.torque_on:
                    self.message = "Click 'Go to rest' first: the arm must be limp to move it by hand."
                else:
                    self.mode = "calib"
                    self.message = (f"Capturing. Hold the arm, move it so the gripper tag (ID {self.grip_tag}) "
                                    "faces the camera, and pause at each new spot.")
            elif cmd == "calib_stop" and self.mode == "calib":
                self.mode, self.message = "idle", f"Stopped capturing ({len(self.samples)} samples)."
            elif cmd == "calib_clear" and not busy:
                self.samples = []
                self.save_samples()
                self.message = "Samples cleared."
            elif cmd == "solve" and not busy and not self.torque_on:
                if len(self.samples) < MIN_SAMPLES:
                    self.message = f"Need at least {MIN_SAMPLES} samples (have {len(self.samples)})."
                else:
                    self.mode, self.message = "solving", "Solving..."
                    threading.Thread(target=self.run_solve, daemon=True).start()
            elif cmd == "follow" and not busy:
                if self.calib is None:
                    self.message = "Do the camera-to-arm calibration first."
                else:
                    self.mode, self.tag_filt, self.goal_tag, self.goal = "follow", None, None, None
                    self.pending = []
                    self.last_poll = time.time()
                    self.message = "Following. Hold a target tag in front of the arm."
            elif cmd == "hold" and self.mode != "solving":      # also stops a running auto-calibration
                self.mode = "hold"
                if self.q_cmd is not None:
                    self.q_target = self.q_cmd.copy()
                self.message = "Holding still."
            elif cmd == "rest" and self.torque_on:
                self.mode = "rest"
                self.q_target = self.q_cmd.copy()
                self.q_target[:5] = np.clip(np.radians(REST_DEG), self.lim[:5, 0], self.lim[:5, 1])
                self.message = "Going to rest; torque turns off when it gets there."
            elif cmd in ("pose", "path") and not busy:
                # /cmd/pose/<angles>[/<speed>] or /cmd/path/<speed>/<angles>/<angles>/...
                try:
                    if cmd == "path":
                        goals, sp = parse_path(parts[1:])
                    else:
                        goals = np.array([[float(v) for v in arg.split(",")]])
                        sp = float(parts[2]) if len(parts) > 2 else MOVE_SPEED_DEG
                        if goals.shape != (1, 6) or not np.isfinite(goals).all() or not np.isfinite(sp):
                            raise ValueError
                except ValueError:
                    self.message = f"Bad {cmd} command: {path}"
                    return
                if driving:
                    self.message = "Pose refused: the wheels are moving."
                    return
                goals = np.clip(np.radians(goals), self.lim[:, 0], self.lim[:, 1])
                self.move_goal = goals[-1]
                self.path_goals = goals if cmd == "path" else None
                self.trajectory = None  # initialize from the actual command when torque is on
                self.move_speed = np.radians(float(np.clip(sp, 5, 60)))
                self.mode, self.last_poll = "move", time.time()
                if self.q_cmd is not None:
                    self.q_target = self.move_goal.copy()
                if cmd == "path":
                    self.path_id += 1
                    self.message = "Following a joint path."
                    return self.path_id
                self.message = "Moving to a pose."
            elif cmd == "relax" and self.mode in ("follow", "hold", "rest", "autocal", "move"):
                self.mode, self.message = "idle", "Torque off: the arm is limp."
            elif cmd in ("standoff_up", "standoff_down"):
                self.standoff = float(np.clip(self.standoff + (0.01 if cmd == "standoff_up" else -0.01), 0.0, 0.2))
                self.goal_tag = None                       # re-solve with the new standoff
            elif cmd in ("speed_up", "speed_down"):
                deg = np.degrees(self.speed) + (15 if cmd == "speed_up" else -15)
                self.speed = np.radians(np.clip(deg, 15, 120))
            elif cmd == "target":
                self.target_id = int(arg) if arg.isdigit() else None
                self.tag_filt, self.goal_tag, self.pending = None, None, []
            elif cmd == "griptag" and arg.isdigit() and int(arg) in self.tag_sizes and not busy:
                if int(arg) != self.grip_tag and self.samples:
                    self.samples = []
                    self.save_samples()
                self.grip_tag = int(arg)
                self.message = f"Gripper tag is now ID {self.grip_tag} ({self.tag_sizes[self.grip_tag] * 1000:g} mm)."

    # ------------------------------------------------------------ arm control thread
    def control_loop(self):
        """Runs _control_loop for good: an unexpected error is logged and the loop starts again, so the arm
        is never left without its controller while the page looks normal."""
        while True:
            try:
                self._control_loop()
            except Exception:
                log("arm control loop error; restarting it:\n" + traceback.format_exc())
                self.message = "Arm control hit an error and restarted (details in tag_follow.log)."
                time.sleep(0.5)

    def advance_command(self, period):
        """Advance one servo tick, without jumping ahead after an I/O stall. Called under the lock."""
        if self.mode == "move" and self.path_goals is not None:
            if self.trajectory is None:
                self.trajectory = JointTrajectory(self.q_cmd, self.path_goals, self.move_speed)
            self.q_cmd = self.trajectory.step(period)
        else:
            speed = {"rest": REST_SPEED, "autocal": AUTOCAL_SPEED, "move": self.move_speed}.get(self.mode, self.speed)
            err = self.q_target - self.q_cmd
            biggest = np.abs(err).max()
            self.q_cmd += err * (min(1.0, speed * period / biggest) if biggest > 0 else 0.0)

    def _control_loop(self):
        period = 1.0 / CONTROL_HZ
        n, t_hz, t_health, fails, rest_done_t, blocked_t = 0, time.time(), 0.0, 0, None, None
        hot_before = []
        while True:
            t0 = time.time()
            try:
                q = self.arm.ticks_to_rad(self.arm.read_ticks())
                if fails >= 15:
                    log("arm answering again")
                    self.message = "Arm connection is back."
                fails = 0
            except PORT_ERRORS as e:
                fails += 1
                self.arm.ph.is_using = False           # see Arm.reopen
                if fails == 15:
                    log(f"arm not answering: {e}")
                    self.message = f"Arm not answering ({e}): check the arm battery and USB cable."
                    if self.mode in ("follow", "autocal", "move"):
                        self.command("hold")
                if fails % 15 == 0:            # about twice a second: the USB adapter may be back
                    try:
                        self.arm.reopen()
                    except Exception as e2:
                        if fails == 15:
                            log(f"arm port reopen failed: {e2}")
                if fails % 300 == 0:           # every ~10 s while it lasts, say what the error is now
                    log(f"arm still not answering ({fails} tries): {e}")
                time.sleep(period)
                continue
            with self.lock:
                self.q_now = q
                self.q_hist.append((t0, q))
                while t0 - self.q_hist[0][0] > 1.5:
                    self.q_hist.popleft()
                mode = self.mode
            want_torque = mode in ("follow", "hold", "rest", "autocal", "move")
            try:
                if want_torque and not self.torque_on:
                    self.arm.write_goal(self.arm.rad_to_ticks(q))       # goal = where it is: no jump
                    self.arm.set_torque(True)
                    with self.lock:
                        self.q_cmd, self.q_target = q.copy(), q.copy()
                        if self.mode == "move" and self.move_goal is not None:
                            self.q_target = self.move_goal.copy()
                        self.bias = np.zeros(6)
                    self.torque_on = True
                elif not want_torque and self.torque_on:
                    self.arm.set_torque(False)
                    self.torque_on = False
                    with self.lock:
                        self.q_cmd = self.q_target = None
                if self.torque_on:
                    with self.lock:
                        mode = self.mode
                        self.advance_command(period)
                        cmd, left = self.q_cmd.copy(), np.abs(self.q_target - self.q_cmd).max()
                        # once there, slowly add whatever offset makes the joints really reach the goal
                        # (the servos sag a little under the arm's weight); not in rest or auto-calibration
                        if mode in ("follow", "hold") and left < np.radians(0.5):
                            miss = np.clip(cmd, self.lim[:, 0], self.lim[:, 1]) - q
                            miss[5] = 0.0                                   # leave the gripper alone
                            miss[np.abs(miss) < np.radians(0.15)] = 0.0     # ignore the last tick of jitter
                            self.bias = np.clip(self.bias + HOLD_GAIN * period * np.clip(miss, -0.05, 0.05),
                                                -HOLD_BIAS_MAX, HOLD_BIAS_MAX)
                        elif mode in ("rest", "autocal", "move"):
                            self.bias *= max(0.0, 1.0 - 2.0 * period)      # fade out over about half a second
                        goal = cmd + self.bias
                    self.arm.write_goal(self.arm.rad_to_ticks(goal))
                    # a joint far behind its command (pushing on something, or a hand): stop where it is
                    lag = np.abs(np.clip(cmd, self.lim[:, 0], self.lim[:, 1]) - q)[:5]
                    if lag.max() > BLOCKED_RAD and mode != "rest":
                        blocked_t = blocked_t or t0
                        if t0 - blocked_t > BLOCKED_S:
                            with self.lock:
                                self.mode = "hold"
                                self.q_cmd, self.q_target = q.copy(), q.copy()
                            self.message = (f"{self.arm.names[int(lag.argmax())]} could not reach its goal "
                                            "(blocked?): holding where it is.")
                            blocked_t = None
                    else:
                        blocked_t = None
                    if mode == "rest":
                        if left < np.radians(0.5):
                            rest_done_t = rest_done_t or t0
                            if t0 - rest_done_t > 0.8:
                                with self.lock:
                                    if self.mode == "rest":
                                        self.mode = "idle"
                                self.message = "Arm at rest; torque off."
                                rest_done_t = None
                        else:
                            rest_done_t = None
            except PORT_ERRORS as e:
                self.message = f"Arm write failed: {e}"
            if self.exiting and not self.torque_on and self.mode == "idle":
                self.arm.restore_gripper()
                os._exit(0)
            if t0 - t_health > 2.0:
                t_health = t0
                try:
                    temps, volts = self.arm.read_health()
                except PORT_ERRORS:
                    temps, volts = [None] * 6, [None] * 6
                ok_t = [t for t in temps if t is not None]
                ok_v = [v for v in volts if v is not None]
                self.health = (f"servos: max {max(ok_t) if ok_t else '?'} C, "
                               f"{min(ok_v) if ok_v else '?'} V" + ("" if len(ok_t) == 6 else " (some not answering)"))
                # a servo must read too hot twice in a row (2 s apart): one garbled reply once read 90 C while
                # every servo was below 40 C
                hot = [i for i, t in enumerate(temps) if t is not None and t >= TEMP_LIMIT_C]
                confirmed = [i for i in hot if i in hot_before]
                if hot and not confirmed:
                    log(f"servo temperature reading over the limit, waiting for a second reading: {temps}")
                hot_before = hot
                if confirmed and self.torque_on and self.mode != "rest":
                    log(f"servo too hot: {temps}")
                    self.command("rest")
                    self.message = (f"{self.arm.names[confirmed[0]]} servo reached {temps[confirmed[0]]} C: going to "
                                    "rest to let it cool.")
            n += 1
            if t0 - t_hz >= 2.0:
                self.arm_hz, n, t_hz = n / (t0 - t_hz), 0, t0
            time.sleep(max(0.0, period - (time.time() - t0)))

    # ------------------------------------------------------------ camera loop (main thread)
    def run(self):
        last_seq, t_proc, count, t_fps, t_status = 0, 0.0, 0, time.time(), 0.0
        while True:
            frame, seq = self.cam.latest()
            now = time.time()
            if seq == last_seq or now - t_proc < 1 / DETECT_HZ:
                time.sleep(0.005)
                continue
            t_proc = now
            count += seq - last_seq
            last_seq = seq
            if now - t_fps >= 1.0:
                self.fps, count, t_fps = count / (now - t_fps), 0, now
            self.tags, self.last_frame = self.detect(frame), frame
            self.det_seq += 1
            if self.mode == "calib":
                self.consider_sample(frame, now)
            elif self.mode in ("follow", "autocal", "move") and now - self.last_poll > HEARTBEAT_S:
                self.command("hold")
                self.message = "The web page stopped answering: holding still."
            elif self.mode == "follow":
                self.update_follow(now)
            self.publish(self.annotate(frame, now))
            if now - t_status > 1.0:
                t_status = now
                (OUT / "status.json").write_text(json.dumps(self.status()))

    def detect(self, frame):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        tags = {}
        for c, i in zip(corners, ids.ravel() if ids is not None else []):
            size = self.tag_sizes.get(int(i))
            if size is None:
                continue
            c = c.reshape(4, 2).astype(float)
            area = cv2.contourArea(c.astype(np.float32))
            if int(i) in tags and tags[int(i)]["area"] >= area:
                continue                  # same ID twice: keep the bigger one (false detections are small)
            ok, rvec, tvec = cv2.solvePnP(tag_corners_3d(size), c, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                tags[int(i)] = {"corners": c, "rvec": rvec, "tvec": tvec.ravel(), "size": size, "area": area}
        return tags

    # ------------------------------------------------------------ calibration
    def consider_sample(self, frame, now):
        tag = self.tags.get(self.grip_tag)
        if tag is None:
            self.message = f"Gripper tag (ID {self.grip_tag}) not in view."
            self.last_grip_corners = None
            return
        moved_px = 99.0 if self.last_grip_corners is None else np.abs(tag["corners"] - self.last_grip_corners).max()
        self.last_grip_corners = tag["corners"]
        with self.lock:
            hist = list(self.q_hist)
            q = self.q_now
        recent = np.array([h for t, h in hist if now - t <= STILL_S])
        if q is None or len(recent) < 5 or now - hist[0][0] < STILL_S:
            return
        if np.ptp(recent[:, :5], axis=0).max() > STILL_RAD or moved_px > 1.5:
            self.message = "Hold still..."
            return
        if self.samples and min(np.linalg.norm(q[:5] - np.array(s["q"][:5])) for s in self.samples) < NEW_SAMPLE_RAD:
            self.message = "Have this pose already: move the arm somewhere new. " + self.calib_hint()
            return
        k = len(self.samples) + 1
        cv2.imwrite(str(OUT / "calib_frames" / f"{k:03d}.jpg"), frame)
        self.samples.append({"q": q.tolist(), "corners": tag["corners"].tolist(), "size": tag["size"],
                             "tag": self.grip_tag, "file": f"{k:03d}.jpg"})
        self.save_samples()
        self.flash_until = now + 0.5
        self.message = f"Saved sample {k}. " + self.calib_hint()

    def save_samples(self):
        SAMPLES_FILE.write_text(json.dumps(self.samples))

    def calib_progress(self):
        """Spread of the samples: pan, height, reach, wrist tilt; 1.0 = enough."""
        if not self.samples:
            return np.zeros(4)
        q = np.array([s["q"][:5] for s in self.samples])
        tcp = np.array([kin.tcp_pose(qi)[:3, 3] for qi in q])
        spans = [np.ptp(q[:, 0]) / np.radians(60), np.ptp(tcp[:, 2]) / 0.12,
                 np.ptp(np.linalg.norm(tcp[:, :2] - PAN_AXIS_XY, axis=1)) / 0.10, np.ptp(q[:, 3]) / np.radians(60)]
        return np.minimum(spans, 1.0)

    def calib_hint(self):
        tips = ["swing it further left and right", "go higher and lower", "reach nearer and farther",
                "tilt the wrist up and down more"]
        todo = [t for t, p in zip(tips, self.calib_progress()) if p < 1.0]
        if todo:
            return "Still needed: " + "; ".join(todo) + "."
        if len(self.samples) < 25:
            return "Bars full. A few more varied poses (25-30 total) make it more accurate."
        return "Enough samples: click Solve."

    def fit_and_save(self, extra=None):
        """Solve from the saved samples, save and load cam_to_arm.json; returns a one-line summary."""
        r = solve_cam_to_arm(self.samples, self.K, self.D)
        cam = r["T_base_cam"][:3, 3]
        data = {"T_base_cam": r["T_base_cam"].tolist(), "T_cam_base": r["T_cam_base"].tolist(),
                "T_gripper_tag": r["T_gripper_tag"].tolist(),
                "joint_offsets_deg": {kin.JOINTS[j]: round(float(np.degrees(r["dq"][j])), 2) for j in range(5)},
                "rms_px": round(r["rms_px"], 3), "median_3d_error_mm": round(r["err3d_mm_median"], 1),
                "samples_used": len(r["used"]), "samples_total": len(self.samples),
                "per_sample_px": [round(float(v), 2) for v in r["per_sample_px"]],
                "gripper_tag": self.grip_tag, "tag_size_m": self.samples[0]["size"],
                "date": time.strftime("%Y-%m-%d %H:%M"), **(extra or {})}
        CAM_TO_ARM.write_text(json.dumps(data, indent=2))
        self.calib = self.load_calib(data)
        offs = ", ".join(f"{kin.JOINTS[j]} {np.degrees(r['dq'][j]):+.1f}" for j in OFFSET_JOINTS)
        quality = "good" if r["rms_px"] < 2.0 else "so-so" if r["rms_px"] < 4.0 else "POOR"
        summary = (f"Solved ({quality}): RMS {r['rms_px']:.2f} px over {len(r['used'])} of {len(self.samples)} "
                   f"samples; tag centres within {r['err3d_mm_median']:.0f} mm (median). Camera is at "
                   f"x {cam[0] * 100:.1f}, y {cam[1] * 100:.1f}, z {cam[2] * 100:.1f} cm in the arm's base frame. "
                   f"Joint zero corrections (deg): {offs}. The green arm drawing should now sit on the real arm.")
        log(summary)
        return summary

    def run_solve(self):
        try:
            self.message = self.fit_and_save()
        except Exception as e:                       # keep the page alive and show what went wrong
            self.message = f"Solve failed: {e!r}"
        with self.lock:
            self.mode = "idle"

    # ------------------------------------------------------------ auto-calibration
    def run_autocal(self):
        """The arm visits poses around the one it starts in and records the gripper tag at each.

        Phase 1: one joint at a time, a few degrees. A rough solve from those predicts where the tag will
        be, so phase 2 can pick bigger, varied poses that keep the tag in view and the arm off the camera.
        The start pose is visited three times; the spread of the tag there shows whether something in the
        arm or its mounting is loose (the joint readings would not change, but the tag would).
        """
        try:
            t_end = time.time() + 3.0
            while not (self.torque_on and self.q_target is not None):
                self.autocal_check()
                if time.time() > t_end:
                    raise Abort("torque did not come on")
                time.sleep(0.05)
            with self.lock:
                center = self.q_now.copy()
            self.samples = []
            self.save_samples()
            repeat = []                                    # tag position at each visit of the start pose

            def visit(q, label):
                self.autocal_move(q)
                s = self.autocal_capture()
                self.message = f"Auto-calibration: {label}; {len(self.samples)} samples so far. Keep clear."
                return s

            s = visit(center, "start pose")
            if s is None:
                raise Abort(f"the gripper tag (ID {self.grip_tag}) is not in view at the start pose. Put the "
                            "arm where the camera sees the tag well (about 15 cm away), click Hold still, then "
                            "Auto-calibrate")
            repeat.append(s["tvec"])
            for k, step in enumerate(AUTOCAL_STEPS_DEG):
                q = center.copy()
                q[:5] += np.radians(step)
                visit(q, f"phase 1, pose {k + 1}/{len(AUTOCAL_STEPS_DEG)}")
            s = visit(center, "back at the start pose")
            if s is not None:
                repeat.append(s["tvec"])
            if len(self.samples) < 6:
                raise Abort(f"only {len(self.samples)} poses showed the tag; start from a pose where it is "
                            "more squarely in view")
            rough = solve_cam_to_arm(self.samples, self.K, self.D)
            log(f"autocal rough solve: RMS {rough['rms_px']:.2f} px from {len(self.samples)} samples")
            poses = self.autocal_pick(center, rough)
            for k, q in enumerate(poses):
                visit(q, f"phase 2, pose {k + 1}/{len(poses)}")
            s = visit(center, "back at the start pose")
            if s is not None:
                repeat.append(s["tvec"])
            rep = np.array(repeat)
            spread_mm = float(np.max(np.linalg.norm(rep - rep.mean(0), axis=1)) * 1000) if len(rep) > 1 else -1.0
            summary = self.fit_and_save({"autocal_start_pose_deg": np.round(np.degrees(center), 2).tolist(),
                                         "repeatability_mm": round(spread_mm, 2)})
            rep_text = (f" Repeatability at the start pose: the tag landed within {spread_mm:.1f} mm over "
                        f"{len(rep)} visits" + (" (good)." if spread_mm < 2 else
                                                " (HIGH: something in the arm or a mount may be loose)."))
            self.message = summary + rep_text + " The arm is holding; click Go to rest or Follow tag."
            log(rep_text)
            with self.lock:
                if self.mode == "autocal":
                    self.mode = "hold"
        except Abort as e:
            self.message = "Auto-calibration stopped" + (f": {e}." if str(e) else ".")
            log(self.message)
            with self.lock:
                if self.mode == "autocal":
                    self.mode = "hold"
        except Exception as e:
            self.message = f"Auto-calibration failed: {e!r}"
            log(self.message)
            with self.lock:
                if self.mode == "autocal":
                    self.mode = "hold"

    def autocal_check(self):
        if self.mode != "autocal":
            raise Abort()

    def autocal_move(self, q):
        """Go to q (reading space, 6 joints) and wait until the arm has settled there."""
        with self.lock:
            self.autocal_check()
            self.q_target = np.clip(q, self.lim[:, 0], self.lim[:, 1])
        t0 = time.time()
        while True:
            time.sleep(0.05)
            with self.lock:
                self.autocal_check()
                left = np.abs(self.q_target - self.q_cmd).max()
            if left < 1e-4:
                break
            if time.time() - t0 > 20:
                raise Abort("a move took too long")
        t_arrive = time.time()
        while time.time() - t_arrive < 3.0:          # settled: joints still for 0.4 s (at least 0.6 s after arriving)
            time.sleep(0.05)
            self.autocal_check()
            with self.lock:
                recent = np.array([h for t, h in self.q_hist if time.time() - t <= 0.4])
            if time.time() - t_arrive > 0.6 and len(recent) > 5 and np.ptp(recent[:, :5], axis=0).max() < np.radians(0.25):
                return

    def autocal_capture(self):
        """Save a sample once two detections in a row agree; None if the tag isn't seen within 2 s."""
        last, seq, t_end = None, self.det_seq, time.time() + 2.0
        while time.time() < t_end:
            time.sleep(0.02)
            self.autocal_check()
            if self.det_seq == seq:
                continue
            seq = self.det_seq
            tag, frame = self.tags.get(self.grip_tag), self.last_frame
            if tag is None:
                last = None
                continue
            if last is not None and np.abs(tag["corners"] - last).max() < 1.0:
                with self.lock:
                    q = np.mean([h for t, h in self.q_hist if time.time() - t <= 0.3], axis=0)
                k = len(self.samples) + 1
                cv2.imwrite(str(OUT / "calib_frames" / f"{k:03d}.jpg"), frame)
                self.samples.append({"q": q.tolist(), "corners": tag["corners"].tolist(), "size": tag["size"],
                                     "tag": self.grip_tag, "file": f"{k:03d}.jpg", "auto": True})
                self.save_samples()
                self.flash_until = time.time() + 0.4
                return {"tvec": tag["tvec"].copy()}
            last = tag["corners"]
        return None

    def autocal_pick(self, center, rough):
        """Phase 2 poses: random poses near the start that the rough fit says keep the tag in view and the
        arm away from the camera; the most spread-out AUTOCAL_PHASE2 of them, in a short visiting order."""
        rng = np.random.default_rng(int(time.time()))
        T_cb, T_gt, dq, cam = rough["T_cam_base"], rough["T_gripper_tag"], rough["dq"], rough["T_base_cam"][:3, 3]
        obj = tag_corners_3d(self.tag_sizes[self.grip_tag])
        span = np.radians(AUTOCAL_SPAN_DEG)
        lo, hi = self.lim[:5, 0] + np.radians(5), self.lim[:5, 1] - np.radians(5)
        cands = []
        for _ in range(800):
            q = center.copy()
            q[:5] += rng.uniform(-1, 1, 5) * span
            if (q[:5] < lo).any() or (q[:5] > hi).any():
                continue
            ch = kin.chain(q[:5] + dq)
            T = T_cb @ ch[4] @ T_gt
            if not AUTOCAL_MIN_DEPTH_M < T[2, 3] < 0.8:       # closer than this, the fixed focus blurs it
                continue
            if T[:3, 2] @ (-T[:3, 3] / np.linalg.norm(T[:3, 3])) < np.cos(np.radians(50)):
                continue                                     # tag would be seen too much from the side
            px = project(self.K, self.D, obj @ T[:3, :3].T + T[:3, 3])
            if (px < 25).any() or (px[:, 0] > W - 25).any() or (px[:, 1] > H - 25).any():
                continue
            pts = [c[:3, 3] for c in ch[2:]]
            pts += [(a + b) / 2 for a, b in zip(pts[:-1], pts[1:])]
            if min(np.linalg.norm(np.array(pts) - cam, axis=1)) < CAMERA_KEEPOUT_M:
                continue
            cands.append(q)
        if not cands:
            return []
        # most spread out: repeatedly take the candidate farthest from everything chosen (and the start)
        norm = lambda a: a[:5] / span                       # noqa: E731
        chosen, dist = [], np.array([np.linalg.norm(norm(c) - norm(center)) for c in cands])
        while len(chosen) < min(AUTOCAL_PHASE2, len(cands)):
            i = int(dist.argmax())
            chosen.append(cands[i])
            dist = np.minimum(dist, [np.linalg.norm(norm(c) - norm(cands[i])) for c in cands])
        order, here = [], center                            # nearest-neighbour visiting order
        while chosen:
            i = min(range(len(chosen)), key=lambda j: np.abs(chosen[j][:5] - here[:5]).max())
            here = chosen.pop(i)
            order.append(here)
        log(f"autocal phase 2: {len(cands)} usable candidates, visiting {len(order)}")
        return order

    def load_calib(self, data):
        dq = np.array([np.radians(data["joint_offsets_deg"][j]) for j in kin.JOINTS])
        return {"T_base_cam": np.array(data["T_base_cam"]), "T_cam_base": np.array(data["T_cam_base"]),
                "T_gripper_tag": np.array(data["T_gripper_tag"]), "dq": dq,
                "summary": f"RMS {data['rms_px']} px, {data['samples_used']} samples, {data['date']}"}

    # ------------------------------------------------------------ following
    def update_follow(self, now):
        T_bc = self.calib["T_base_cam"]
        cand = {i: (T_bc @ np.append(t["tvec"], 1.0))[:3] for i, t in self.tags.items()
                if i != self.grip_tag and (self.target_id is None or i == self.target_id)
                and np.linalg.norm(t["tvec"]) <= FOLLOW_MAX_CAM_DIST_M}
        tracking = self.tag_filt is not None and now - self.tag_seen_t <= 1.0
        if not cand:
            self.pending = []          # confirmation needs detections in consecutive frames
            if now - self.tag_seen_t > TAG_LOST_S:
                self.follow_id = None
                self.set_goal_text("lost", "No target tag in view (within "
                                           f"{FOLLOW_MAX_CAM_DIST_M * 100:.0f} cm of the camera): holding.")
            return
        if tracking:      # the candidate nearest to what is being followed
            tag_id, p = min(cand.items(), key=lambda kv: np.linalg.norm(kv[1] - self.tag_filt))
        else:             # nothing followed yet: the biggest in the image
            tag_id = max(cand, key=lambda i: self.tags[i]["area"])
            p = cand[tag_id]
        if tracking and np.linalg.norm(p - self.tag_filt) <= JUMP_M:
            self.tag_filt = self.tag_filt + 0.4 * (p - self.tag_filt)       # smooth out detection jitter
            self.pending = []
        else:
            # first sighting, reappearing, or a jump: only believe it after it repeats in consecutive frames
            if self.pending and np.linalg.norm(p - self.pending[-1][1]) > CONFIRM_M:
                self.pending = []
            self.pending.append((now, p))
            if len(self.pending) < CONFIRM_FRAMES:
                self.goal_text = (f"tag {tag_id} {'jumped' if tracking else 'seen'}: waiting for it to show up "
                                  "steadily before moving.")     # not logged: it flickers with every false frame
                return
            self.tag_filt = np.mean([q for _, q in self.pending], axis=0)
            self.pending = []
        self.follow_id, self.tag_seen_t = tag_id, now
        if self.goal_tag is None or np.linalg.norm(self.tag_filt - self.goal_tag) > 0.004:
            self.solve_goal(self.tag_filt.copy())

    def solve_goal(self, p_tag):
        d = p_tag[:2] - PAN_AXIS_XY
        reach = np.linalg.norm(d)
        if reach < 0.02:
            return
        u = np.append(d / reach, 0.0)                     # horizontal, from the arm out towards the tag
        goal = p_tag - self.standoff * u
        over_robot = np.linalg.norm(goal[:2] - PAN_AXIS_XY) < FOOTPRINT_R_M
        goal[2] = max(goal[2], Z_MIN_M if over_robot else FLOOR_Z_M)
        dq = self.calib["dq"]
        lim = self.lim[:5] + dq[:, None] + np.array([JOINT_MARGIN, -JOINT_MARGIN])
        with self.lock:
            if self.q_target is None:
                return                                    # torque not on yet; try again next frame
            roll = self.q_target[4]
        seed = np.array([-np.arctan2(d[1], d[0]), 0.0, 0.0, 0.0, roll + dq[4]])   # the L-shaped middle pose
        q_model, err = kin.ik(goal, seed, lim, approach=u)
        points = [c[:3, 3] for c in kin.chain(q_model)[2:]]
        points += [(a + b) / 2 for a, b in zip(points[:-1], points[1:])]
        cam_gap = min(np.linalg.norm(np.array(points) - self.calib["T_base_cam"][:3, 3], axis=1))
        where = (f"tag {self.follow_id} at x {p_tag[0] * 100:.0f}, y {p_tag[1] * 100:.0f}, z {p_tag[2] * 100:.0f} cm "
                 f"({reach * 100:.0f} cm from the arm's axis)")
        if cam_gap < CAMERA_KEEPOUT_M:
            self.set_goal_text("camera", where + f": that pose would bring the arm within {cam_gap * 100:.0f} cm "
                                                 "of the camera; not moving.")
            return
        if err > FOLLOW_MAX_MISS_M:
            self.set_goal_text("toofar", where + f": {err * 100:.0f} cm out of reach; holding. Bring it closer.")
            return
        with self.lock:
            if self.mode != "follow" or self.q_target is None:
                return
            self.q_target[:5] = q_model - dq
        self.goal, self.goal_tag = goal, p_tag
        if err < 0.005:
            self.set_goal_text("reach", where + ": reachable.")
        else:
            self.set_goal_text("far", where + f": OUT OF REACH by {err * 100:.1f} cm, going as close as it can.")

    def set_goal_text(self, kind, text):
        if kind != self.goal_kind:                        # log changes only, not every frame
            log("follow: " + text)
            self.goal_kind = kind
        self.goal_text = text

    # ------------------------------------------------------------ drawing and serving
    def annotate(self, frame, now):
        img = frame.copy()
        for i, t in self.tags.items():
            color = (255, 0, 255) if i == self.grip_tag else (0, 255, 255) if i == self.follow_id else (0, 200, 0)
            cv2.polylines(img, [t["corners"].astype(np.int32)], True, color, 2)
            outlined(img, f"{i}  {np.linalg.norm(t['tvec']) * 100:.0f}cm", t["corners"][0] + [0, -6], 0.45, color)
            if i == self.follow_id:
                cv2.drawFrameAxes(img, self.K, self.D, t["rvec"], t["tvec"].reshape(3, 1), t["size"])
        if self.calib is not None and self.q_now is not None:
            T_cb, dq = self.calib["T_cam_base"], self.calib["dq"]
            ch = kin.chain(self.q_now[:5] + dq)
            pts = np.array([[0, 0, 0]] + [c[:3, 3] for c in ch])
            cam_pts = pts @ T_cb[:3, :3].T + T_cb[:3, 3]
            front = cam_pts[:, 2] > 0.03                  # only draw what is in front of the camera
            px = project(self.K, self.D, cam_pts)
            for k in range(len(px) - 1):
                if front[k] and front[k + 1]:
                    cv2.line(img, pt(px[k]), pt(px[k + 1]), (80, 255, 80), 2, cv2.LINE_AA)
            for k in range(len(px) - 1):
                if front[k]:
                    cv2.circle(img, pt(px[k]), 4, (80, 255, 80), -1)
            if front[-1]:
                cv2.circle(img, pt(px[-1]), 7, (0, 140, 255), 2)       # the jaw tips
            T = T_cb @ ch[4] @ self.calib["T_gripper_tag"]
            tag_px = project(self.K, self.D, tag_corners_3d(self.tag_sizes[self.grip_tag]) @ T[:3, :3].T + T[:3, 3])
            if T[2, 3] > 0.03:
                cv2.polylines(img, [np.round(tag_px).astype(np.int32)], True, (255, 120, 255), 1, cv2.LINE_AA)
            if self.goal is not None and self.mode in ("follow", "hold"):
                g = T_cb[:3, :3] @ self.goal + T_cb[:3, 3]
                if g[2] > 0.03:
                    cv2.drawMarker(img, pt(project(self.K, self.D, g[None])[0]), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        if self.mode == "calib":
            for i, (label, p) in enumerate(zip(["Pan", "Height", "Reach", "Wrist"], self.calib_progress())):
                y = 12 + i * 20
                outlined(img, label, (8, y + 11), 0.42)
                cv2.rectangle(img, (62, y), (182, y + 13), (60, 60, 60), -1)
                cv2.rectangle(img, (62, y), (62 + int(120 * p), y + 13), (0, 200, 0) if p >= 1 else (0, 170, 255), -1)
        torque = "torque ON" if self.torque_on else "limp"
        outlined(img, f"{self.mode} | {torque} | samples {len(self.samples)} | {self.fps:.0f} fps", (10, H - 15), 0.55)
        if now < self.flash_until:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 255, 0), 8)
        return img

    def publish(self, img):
        if self.viewers <= 0:
            return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                self.jpeg, self.jpeg_n = buf.tobytes(), self.jpeg_n + 1
                self.cond.notify_all()

    def next_jpeg(self, last_n):
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg_n != last_n, timeout=5)
            return self.jpeg, self.jpeg_n

    def raw_jpeg(self):
        """The newest camera frame with nothing drawn on it (for the laptop's object detector), plus the
        frame number, the time, and the arm's joint angles."""
        frame, seq = self.cam.latest()
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        q = self.q_now
        headers = {"X-Frame-Seq": str(seq), "X-Frame-Time": f"{time.time():.3f}",
                   "X-Joints-Deg": ",".join(f"{np.degrees(v):.2f}" for v in q) if q is not None else ""}
        return buf.tobytes(), headers

    def status(self):
        q = self.q_now
        joints = "  ".join(f"{n} {np.degrees(v):+.0f}" for n, v in zip(self.arm.names, q)) if q is not None else "?"
        cal = self.calib["summary"] if self.calib else "not done"
        lines = [f"Mode: {self.mode}   arm: {'TORQUE ON' if self.torque_on else 'limp (torque off)'}   "
                 f"camera {self.fps:.0f} fps   arm {self.arm_hz:.0f} Hz   {self.health}"
                 + (f"   camera USB resets: {self.cam.reconnects}" if self.cam.reconnects else ""),
                 f"Joints (deg): {joints}",
                 f"Camera-to-arm calibration: {cal}.   Samples: {len(self.samples)}   gripper tag: ID {self.grip_tag}",
                 f"Follow: target {'any tag' if self.target_id is None else 'ID %d' % self.target_id}, "
                 f"standoff {self.standoff * 100:.0f} cm, speed {np.degrees(self.speed):.0f} deg/s.   {self.goal_text}",
                 self.message]
        with self.lock:
            qt, qc, mode = self.q_target, self.q_cmd, self.mode
            path = mode == "move" and self.path_goals is not None
            # A wipe starts and ends at the center. Proximity alone cannot signal completion.
            arrived = bool(self.torque_on and qt is not None and qc is not None
                           and (not path or (self.trajectory is not None and self.trajectory.done))
                           and np.abs(qt - qc).max() < np.radians(0.3))
            path_id = self.path_id if path else None
            index = self.trajectory.index if path and self.trajectory is not None else 0
        return {"mode": mode, "torque": self.torque_on, "samples": len(self.samples),
                "path_id": path_id, "path_index": index,
                "q_deg": None if q is None else np.round(np.degrees(q), 1).tolist(),
                "target_deg": None if qt is None else np.round(np.degrees(qt), 1).tolist(), "arrived": arrived,
                "cmd_deg": None if qc is None else np.round(np.degrees(qc), 1).tolist(),
                "tags": sorted(self.tags), "message": self.message, "goal": self.goal_text, "text": "\n".join(lines)}


PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Tag follow</title>
<style>body{font-family:sans-serif;margin:16px;background:#151515;color:#eee}
img{width:960px;max-width:100%;border:1px solid #444;display:block;margin:8px 0}
button{font-size:15px;margin:3px 5px 3px 0;padding:7px 12px}input{width:50px;font-size:15px}
.row{margin:6px 0}.warn{background:#7a1f1f;color:#fff}
#s{white-space:pre-wrap;font-family:monospace;font-size:14px;max-width:960px}li{margin:4px 0}</style></head>
<body><h2>SO-101: go to the ArUco tag</h2>
<div class="row"><b>1. Camera-to-arm calibration:</b>
<button onclick="if(confirm('The arm will move by itself for about 2 minutes, around the pose it is in now. It replaces the saved samples. Keep hands and objects clear. Start?'))c('autocal')"><b>Auto-calibrate</b></button>
&nbsp; by hand (arm limp): <button onclick="c('calib_start')">Start capturing</button><button onclick="c('calib_stop')">Stop</button>
<button onclick="c('solve')">Solve</button><button onclick="if(confirm('Delete all samples?'))c('calib_clear')">Clear samples</button>
gripper tag ID <input id="g" value="11"><button onclick="c('griptag/'+g.value)">Set</button></div>
<div class="row"><b>2. Follow:</b>
<button onclick="c('follow')">Follow tag</button><button onclick="c('hold')">Hold still</button>
<button onclick="c('rest')">Go to rest (then limp)</button>
target ID <input id="t" placeholder="any"><button onclick="c('target/'+(t.value||'any'))">Set</button>
standoff <button onclick="c('standoff_down')">-1 cm</button><button onclick="c('standoff_up')">+1 cm</button>
speed <button onclick="c('speed_down')">slower</button><button onclick="c('speed_up')">faster</button>
<button class="warn" onclick="if(confirm('The arm goes limp and will fall if nobody holds it. Continue?'))c('relax')">Relax now</button></div>
<div id="s">connecting...</div><img src="/stream">
<ol><li><b>Auto-calibrate (recommended):</b> the gripper tag (ID 11, 25 mm) is taped flat on the gripper body. With the
arm limp, hold it so the tag faces the camera near the middle of the view and <b>as far from the camera as the arm
comfortably reaches</b> (about 15 cm; much closer gets blurry). Click <i>Hold still</i> (the arm stiffens; let go), then
<i>Auto-calibrate</i>. The arm moves itself through about 35 poses around that one (about 2 minutes), slowly, and
solves at the end. Keep this page open; <i>Hold still</i> stops it. Afterwards the green drawing should sit on the real
arm and the thin magenta square on the gripper tag. The result also says how repeatable the arm is.
<br><i>By hand</i> is the older way: the arm is limp and you move it; pushing on it adds errors.</li>
<li><b>Follow:</b> click <i>Follow tag</i> (torque turns on) and hold any other tag (a 30 or 40 mm one) facing the camera
within about 30 cm of the arm. The jaw tips go to the red cross, a standoff distance in front of the tag. <i>Hold
still</i> freezes the arm; <i>Go to rest</i> folds it and turns torque off. Following stops if this page is closed.</li></ol>
<script>function c(x){fetch('/cmd/'+x).then(r=>r.json()).then(u)}
function u(j){document.getElementById('s').textContent=j.text}
setInterval(()=>fetch('/status').then(r=>r.json()).then(u).catch(()=>{}),500)</script></body></html>"""


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype, headers=None):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE, "text/html; charset=utf-8")
            elif self.path == "/status":
                app.last_poll = time.time()
                self.send(json.dumps(app.status()).encode(), "application/json")
            elif self.path.startswith("/cmd/"):
                started = app.command(self.path[5:])
                status = app.status()
                if started is not None:
                    status["path_started"] = started
                self.send(json.dumps(status).encode(), "application/json")
            elif self.path.split("?")[0] == "/frame.jpg":          # undrawn camera frame, for detectors
                body, headers = app.raw_jpeg()
                self.send(body, "image/jpeg", headers)
            elif self.path == "/calibration.json":                  # the current camera-to-arm calibration
                self.send(CAM_TO_ARM.read_bytes() if CAM_TO_ARM.exists() else b"{}", "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                n = -1
                app.viewers += 1
                try:
                    while True:
                        jpg, n = app.next_jpeg(n)
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(jpg) + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    app.viewers -= 1
            else:
                self.send_error(404)
    return Handler


if __name__ == "__main__":
    app = App()

    def stop(signum, frame):
        """On Ctrl-C or kill: fold the arm to rest first if it is holding itself up, then exit."""
        if not app.torque_on:
            app.arm.restore_gripper()
            os._exit(0)
        app.exiting = True
        app.command("rest")

        def force():
            try:
                app.arm.set_torque(False)
                app.arm.restore_gripper()
            finally:
                os._exit(1)
        threading.Timer(15, force).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    server = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"live view on http://<robot-ip>:{HTTP_PORT}", flush=True)
    app.run()
