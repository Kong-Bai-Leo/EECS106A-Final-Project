#!/usr/bin/env python3
"""Calibrate the robot's camera with a live view in a web browser (the robot has no screen).

Run on the robot:   ~/arm-venv/bin/python camcal.py
Then open http://<robot-ip>:8080 on a laptop on the same Wi-Fi and follow the steps on the page:
  1. Find focus   hold the checkerboard still about 40 cm from the camera. Autofocus is switched off
                  and the sharpest fixed focus is chosen (autofocus would change the calibration).
  2. Capture      move the board around. A frame is saved whenever the board is held still in a view
                  that differs enough from the saved ones (the same rule ROS camera_calibration uses).
  3. Calibrate    runs OpenCV's calibration and writes a ROS camera_info YAML. Afterwards the page shows
                  the board's distance from the camera, so the result can be checked with a ruler.
Everything is saved in ~/camcal/. Needs only OpenCV and numpy.
"""
import fcntl
import json
import os
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

# Fixed name for the C922: after a USB reset the camera can come back as /dev/video1, /dev/video2, ...
DEVICE = "/dev/v4l/by-id/usb-046d_C922_Pro_Stream_Webcam_2F4A9C2F-video-index0"
# Focus values tried by "Find focus". Driving the lens to close focus (high values) draws enough current
# to reset the Pi's USB bus; at 35-50 cm the sharpest values were 0-20 anyway.
FOCUS_VALUES = range(0, 41, 5)
W, H = 640, 480
PATTERN = (8, 6)                 # inner corners per row, rows (the 7 x 9-square board, held either way)
SQUARE_M = 0.025
HTTP_PORT = 8080
OUT = Path.home() / "camcal"
MIN_VIEWS = 15

# V4L2 controls of the C922 (ids from `v4l2-ctl --list-ctrls`)
VIDIOC_G_CTRL, VIDIOC_S_CTRL = 0xC008561B, 0xC008561C
FOCUS_AUTO, FOCUS_ABSOLUTE, ZOOM_ABSOLUTE = 0x009A090C, 0x009A090A, 0x009A090D

# Sample selection, as in ROS camera_calibration: X, Y, size and skew of the board in the image
PARAM_RANGES = np.array([0.7, 0.7, 0.4, 0.5])
MIN_PARAM_DISTANCE = 0.2
STILL_PX = 1.0                   # mean corner movement between frames that still counts as "held still"
COVER_GRID = (4, 3)              # columns, rows: every cell of the image should get board corners in it
DETECT_HZ = 8                    # board searches per second; every frame (30/s) overheats the Pi 4
cv2.setNumThreads(2)

OBJ = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
OBJ[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_M
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Camera:
    def __init__(self):
        self.lock = threading.Lock()
        self.locked_focus = None       # re-applied after a reconnect (a USB reset turns autofocus back on)
        self.reconnects = 0
        self.cap, self.fd = None, None
        frame = self._open()
        if frame is None:
            raise SystemExit(f"camera did not deliver {W}x{H} frames")
        self.frame, self.seq = frame, 1
        threading.Thread(target=self._reader, daemon=True).start()

    def _open(self):
        """Open the camera at 640x480 YUYV; returns the first frame or None."""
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
        self.cap, self.fd = cap, os.open(DEVICE, os.O_RDWR)   # second handle, only for focus/zoom controls
        self.set_ctrl(ZOOM_ABSOLUTE, 100)
        if self.locked_focus is not None:
            self.set_ctrl(FOCUS_AUTO, 0)
            self.set_ctrl(FOCUS_ABSOLUTE, self.locked_focus)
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
            self.cap.release()                       # the camera dropped off USB: wait for it, reopen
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

    def set_ctrl(self, cid, value):
        fcntl.ioctl(self.fd, VIDIOC_S_CTRL, struct.pack("Ii", cid, value))

    def get_ctrl(self, cid):
        buf = bytearray(struct.pack("Ii", cid, 0))
        fcntl.ioctl(self.fd, VIDIOC_G_CTRL, buf)
        return struct.unpack("Ii", buf)[1]


def detect(gray):
    """Inner corners as a (48, 1, 2) array, 6 rows of 8, whichever way the board is held."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, PATTERN, flags=flags)
    if ok:
        grid = c.reshape(PATTERN[1], PATTERN[0], 2)
    else:
        ok, c = cv2.findChessboardCorners(gray, PATTERN[::-1], flags=flags)
        if not ok:
            return None
        grid = np.rot90(c.reshape(PATTERN[0], PATTERN[1], 2))     # turn into 6 rows of 8
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
    win = int(max(2, min(5, spacing * 0.4)))
    corners = grid.reshape(-1, 1, 2)
    cv2.cornerSubPix(gray, corners, (win, win), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return corners


def view_params(corners):
    """[x, y, size, skew] of the board in the image, each 0..1, plus its outline."""
    g = corners.reshape(PATTERN[1], PATTERN[0], 2)
    quad = np.array([g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]])
    x, y = quad[:, 0], quad[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    border = np.sqrt(area)
    px = min(1.0, max(0.0, (g[..., 0].mean() - border / 2) / (W - border)))
    py = min(1.0, max(0.0, (g[..., 1].mean() - border / 2) / (H - border)))
    a, b = quad[0] - quad[1], quad[2] - quad[1]
    angle = np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
    skew = min(1.0, 2 * abs(np.pi / 2 - angle))
    return np.array([px, py, np.sqrt(area / (W * H)), skew]), quad


def outlined(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


class App:
    def __init__(self):
        OUT.mkdir(exist_ok=True)
        frames = OUT / "frames"
        if frames.exists() and any(frames.iterdir()):
            frames.rename(OUT / time.strftime("frames_old_%Y%m%d_%H%M%S"))
        frames.mkdir(exist_ok=True)
        self.cam = Camera()
        self.state = "live"            # live | focus | capture | calibrating | done
        self.message = "Click 1. Find focus while holding the board still about 40 cm from the camera."
        self.focus = None
        self.samples = []              # dicts: corners, params, quad, file
        self.covered = np.zeros(COVER_GRID[::-1], bool)
        self.calib = None              # dict after calibration
        self.fps = 0.0
        self.jpeg, self.jpeg_n = b"", 0
        self.viewers = 0
        self.cond = threading.Condition()
        self.flash_until = 0.0
        self.last_grid, self.last_grid_t = None, 0.0
        self.bbox = None

    # ------------------------------------------------------------ commands from the page
    def command(self, cmd):
        if self.state in ("focus", "calibrating"):
            return
        if cmd == "focus":
            if self.last_grid is None or time.time() - self.last_grid_t > 1.0:
                self.message = "Hold the whole board in view first (the corners get drawn), then click Find focus."
            else:
                self.state = "focus"
        elif cmd == "capture":
            if self.focus is None:
                self.message = "Run 1. Find focus first, so the focus is fixed during calibration."
            else:
                self.state, self.message = "capture", "Capturing: move the board and pause at each new spot."
        elif cmd == "pause":
            self.state, self.message = "live", "Paused."
        elif cmd == "calibrate":
            if len(self.samples) < MIN_VIEWS:
                self.message = f"Need at least {MIN_VIEWS} saved views (have {len(self.samples)})."
            else:
                self.state, self.message = "calibrating", "Calibrating..."
                threading.Thread(target=self.run_calibration, daemon=True).start()

    # ------------------------------------------------------------ main loop
    def run(self):
        last_seq, count, t_fps, t_status, t_proc = 0, 0, time.time(), 0.0, 0.0
        while True:
            frame, seq = self.cam.latest()
            if seq == last_seq or time.time() - t_proc < 1 / DETECT_HZ:
                time.sleep(0.01)
                continue
            t_proc = time.time()
            count += seq - last_seq
            last_seq = seq
            now = time.time()
            if now - t_fps >= 1.0:
                self.fps, count, t_fps = count / (now - t_fps), 0, now
            if self.state == "focus":
                self.focus_sweep()
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = detect(gray)
            pose = None
            if corners is not None:
                if self.state == "capture":
                    self.consider_sample(frame, corners, now)
                elif self.state == "done":
                    ok, rvec, tvec = cv2.solvePnP(OBJ, corners, self.calib["K"], self.calib["D"])
                    pose = (rvec, tvec) if ok else None
                pts = corners.reshape(-1, 2)
                self.bbox = (pts.min(0), pts.max(0))
                self.last_grid, self.last_grid_t = corners, now
            elif self.state == "capture":
                self.message = "Board not found: show the whole board (all of its corners)."
            self.publish(self.annotate(frame, corners, pose))
            if now - t_status > 1.0:
                t_status = now
                (OUT / "status.json").write_text(json.dumps(self.status()))

    def consider_sample(self, frame, corners, now):
        moving = (self.last_grid is None or now - self.last_grid_t > 0.5 or
                  np.abs(corners - self.last_grid).reshape(-1, 2).sum(1).mean() > STILL_PX)
        params, quad = view_params(corners)
        if moving:
            self.message = "Hold still..."
            return
        if self.samples and min(np.abs(params - s["params"]).sum() for s in self.samples) <= MIN_PARAM_DISTANCE:
            self.message = "Already have this view: move, tilt, or change the distance."
            return
        n = len(self.samples) + 1
        path = OUT / "frames" / f"{n:03d}.png"
        cv2.imwrite(str(path), frame)
        self.samples.append({"corners": corners.copy(), "params": params, "quad": quad, "file": path.name})
        pts = corners.reshape(-1, 2)
        cols = np.clip((pts[:, 0] * COVER_GRID[0] / W).astype(int), 0, COVER_GRID[0] - 1)
        rows = np.clip((pts[:, 1] * COVER_GRID[1] / H).astype(int), 0, COVER_GRID[1] - 1)
        self.covered[rows, cols] = True
        self.message = f"Saved view {n}. " + self.hint()
        self.flash_until = now + 0.6

    def progress(self):
        if not self.samples:
            return np.zeros(4)
        p = np.array([s["params"] for s in self.samples])
        return np.minimum((p.max(0) - p.min(0)) / PARAM_RANGES, 1.0)

    def hint(self):
        prog = self.progress()
        tips = ["reach the left and right edges", "reach the top and bottom edges",
                "go both closer and farther", "tilt the board more (up/down and left/right)"]
        todo = [t for t, p in zip(tips, prog) if p < 1.0]
        if not self.covered.all():
            todo.insert(0, "get board corners into the red areas")
        if todo:
            return "Still needed: " + "; ".join(todo) + "."
        if len(self.samples) < 30:
            return "Bars full. A few more varied views (30-40 total) make it more accurate."
        return "Enough views: click 3. Calibrate."

    # ------------------------------------------------------------ focus
    def focus_sweep(self):
        (x0, y0), (x1, y1) = self.bbox
        pad = 10
        x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        x1, y1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))

        def sharpness_at(value):
            self.cam.set_ctrl(FOCUS_ABSOLUTE, value)
            t_end, frame = time.time() + 0.8, None
            while time.time() < t_end:              # let the lens move; keep the stream alive
                frame, _ = self.cam.latest()
                img = frame.copy()
                outlined(img, f"Finding focus: trying {value}. Hold the board still.", (10, H - 15), 0.6)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 255), 1)
                self.publish(img)
                time.sleep(0.05)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
            return cv2.Laplacian(gray, cv2.CV_64F).var()

        try:
            reconnects = self.cam.reconnects
            self.cam.set_ctrl(FOCUS_AUTO, 0)
            scores = {v: sharpness_at(v) for v in FOCUS_VALUES}
            if self.cam.reconnects != reconnects:
                raise OSError("the camera reset during the focus search; try again")
            best = max(scores, key=scores.get)
            self.cam.locked_focus = best
            self.cam.set_ctrl(FOCUS_ABSOLUTE, best)
            time.sleep(0.5)
            self.focus = self.cam.get_ctrl(FOCUS_ABSOLUTE)
            auto = self.cam.get_ctrl(FOCUS_AUTO)
            self.message = (f"Focus locked at {self.focus} (autofocus {'OFF' if auto == 0 else 'STILL ON?'}; "
                            f"board was roughly {self.board_distance_guess():.2f} m away). "
                            f"Now click 2. Start capturing.")
            (OUT / "focus_sweep.json").write_text(json.dumps(
                {"chosen": self.focus, "focus_auto": auto, "scores": {str(k): round(v, 1) for k, v in sorted(scores.items())}}))
        except OSError as e:
            self.message = f"Could not set the focus: {e}"
        self.state = "live"

    def board_distance_guess(self):
        """Rough distance before calibration, assuming the C922's ~70 degree horizontal view."""
        g = self.last_grid.reshape(PATTERN[1], PATTERN[0], 2)
        row_px = (np.linalg.norm(g[0, -1] - g[0, 0]) + np.linalg.norm(g[-1, -1] - g[-1, 0])) / 2
        fx_guess = (W / 2) / np.tan(np.radians(35))
        return fx_guess * SQUARE_M * (PATTERN[0] - 1) / max(row_px, 1.0)

    # ------------------------------------------------------------ calibration
    def run_calibration(self):
        try:
            used = list(self.samples)
            flags = cv2.CALIB_FIX_K3                    # k1, k2, p1, p2 like ROS's default plumb_bob fit
            for attempt in range(2):
                rms, K, D, rvecs, tvecs, std_in, _, per_view = cv2.calibrateCameraExtended(
                    [OBJ] * len(used), [s["corners"] for s in used], (W, H), None, None, flags=flags)
                per_view = per_view.ravel()
                limit = max(3 * np.median(per_view), 0.5)
                keep = [s for s, e in zip(used, per_view) if e <= limit]
                if attempt == 0 and len(keep) < len(used) and len(keep) >= MIN_VIEWS:
                    used = keep                          # drop blurry/bad views once and refit
                    continue
                break
            newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0.0)
            P = np.hstack([newK, np.zeros((3, 1))])
            std = std_in.ravel()
            self.calib = {"K": K, "D": D, "P": P, "rms": rms, "n": len(used), "n_total": len(self.samples),
                          "std": std[:4], "worst_view": float(per_view.max())}
            self.write_results(used, per_view)
            hfov = 2 * np.degrees(np.arctan(W / (2 * K[0, 0])))
            self.message = (f"Done: RMS error {rms:.3f} px over {len(used)} views (of {len(self.samples)}); "
                            f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}; "
                            f"horizontal view {hfov:.1f} deg. Hold the board in view and check its distance "
                            f"with a ruler (camera lens to board).")
            self.state = "done"
        except Exception as e:                              # keep the page alive and show what went wrong
            self.message = f"Calibration failed: {e!r}"
            self.state = "live"

    def write_results(self, used, per_view):
        c = self.calib
        fmt = lambda a: ", ".join(f"{v:.8g}" for v in np.ravel(a))
        stamp = time.strftime("%Y-%m-%d %H:%M")
        (OUT / "c922_640x480.yaml").write_text(f"""\
# Logitech C922 on the TurtleBot, {W}x{H} YUYV. Calibrated {stamp} from {c['n']} views of a
# 8x6-inner-corner board with {SQUARE_M * 1000:g} mm squares; RMS reprojection error {c['rms']:.3f} px.
# Only valid with these camera settings: focus_auto=0 (autofocus OFF), focus_absolute={self.focus}, zoom_absolute=100.
image_width: {W}
image_height: {H}
camera_name: c922
camera_matrix:
  rows: 3
  cols: 3
  data: [{fmt(c['K'])}]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [{fmt(c['D'].ravel()[:5])}]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [{fmt(c['P'])}]
""")
        report = {"rms_px": c["rms"], "views_used": c["n"], "views_saved": c["n_total"],
                  "std_fx_fy_cx_cy": [round(float(v), 3) for v in c["std"]],
                  "per_view_rms_px": {s["file"]: round(float(e), 3) for s, e in zip(used, per_view)},
                  "focus_absolute": self.focus, "coverage_x_y_size_skew": [round(float(p), 2) for p in self.progress()]}
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
        np.savez(OUT / "samples.npz", corners=np.array([s["corners"] for s in self.samples]),
                 files=np.array([s["file"] for s in self.samples]))

    # ------------------------------------------------------------ drawing and serving
    def annotate(self, frame, corners, pose):
        img = frame.copy()
        if self.state == "capture":              # tint the parts of the view no saved board has reached
            cw, ch = W // COVER_GRID[0], H // COVER_GRID[1]
            for r, c in zip(*np.nonzero(~self.covered)):
                cell = img[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
                cell[:] = (cell * 0.7 + np.array([0, 0, 255]) * 0.3).astype(np.uint8)
        for s in self.samples:
            cv2.polylines(img, [s["quad"].astype(np.int32)], True, (140, 140, 140), 1)
        if corners is not None:
            cv2.drawChessboardCorners(img, PATTERN, corners, True)
        if pose is not None:
            rvec, tvec = pose
            cv2.drawFrameAxes(img, self.calib["K"], self.calib["D"], rvec, tvec, 0.05)
            outlined(img, f"board origin: {np.linalg.norm(tvec):.3f} m from camera (z {tvec[2, 0]:.3f} m)",
                     (10, H - 40), 0.6, (0, 255, 255))
        for i, (label, p) in enumerate(zip(["X", "Y", "Size", "Skew"], self.progress())):
            y = 12 + i * 20
            outlined(img, label, (8, y + 11), 0.42)
            cv2.rectangle(img, (52, y), (172, y + 13), (60, 60, 60), -1)
            cv2.rectangle(img, (52, y), (52 + int(120 * p), y + 13), (0, 200, 0) if p >= 1 else (0, 170, 255), -1)
        focus = "auto" if self.focus is None else str(self.focus)
        outlined(img, f"{self.state} | views {len(self.samples)} | focus {focus} | {self.fps:.0f} fps",
                 (10, H - 15), 0.55)
        if time.time() < self.flash_until:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 255, 0), 8)
        return img

    def publish(self, img):
        if self.viewers <= 0:                   # nobody is watching: skip the JPEG work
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

    def status(self):
        prog = self.progress()
        lines = [f"State: {self.state}    saved views: {len(self.samples)}    focus: "
                 f"{'auto' if self.focus is None else self.focus}    camera: {self.fps:.0f} fps"
                 + (f"    camera USB resets: {self.cam.reconnects}" if self.cam.reconnects else ""),
                 "Coverage  X {:.0%}  Y {:.0%}  Size {:.0%}  Skew {:.0%}".format(*prog)
                 + f"    image areas still red: {int((~self.covered).sum())} of {self.covered.size}",
                 self.message]
        out = {"state": self.state, "views": len(self.samples), "focus": self.focus,
               "progress": [round(float(p), 2) for p in prog], "message": self.message, "text": "\n".join(lines)}
        if self.calib:
            out["calib"] = {"rms": round(self.calib["rms"], 4), "n": self.calib["n"],
                            "K": np.round(self.calib["K"], 2).tolist(), "D": np.round(self.calib["D"].ravel(), 5).tolist()}
        return out


PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Camera calibration</title>
<style>body{font-family:sans-serif;margin:16px;background:#151515;color:#eee}
img{width:960px;max-width:100%;border:1px solid #444;display:block;margin:8px 0}
button{font-size:16px;margin:4px 6px 4px 0;padding:8px 14px}
#s{white-space:pre-wrap;font-family:monospace;font-size:15px;max-width:960px}li{margin:4px 0}</style></head>
<body><h2>Camera calibration: C922, 640x480</h2>
<div><button onclick="c('focus')">1. Find focus</button><button onclick="c('capture')">2. Start capturing</button>
<button onclick="c('pause')">Pause</button><button onclick="c('calibrate')">3. Calibrate</button></div>
<div id="s">connecting...</div><img src="/stream">
<p><b>The board must be rigid and flat</b> (taped or glued to cardboard, a clipboard or a book): a bending sheet
of paper ruins the calibration.</p>
<ol><li><b>Find focus:</b> hold the board still about 40 cm from the camera, filling a good part of the view,
until the corners are drawn. Then click and keep it still for about 8 seconds.</li>
<li><b>Start capturing:</b> move the board slowly: to the left, right, top and bottom edges of the view, near and far,
and tilted (up to about 45 degrees) in different directions. Pause a moment at each spot: a view is saved (green flash)
when the board is still and the view is new. Grey outlines show the saved views; <b>red areas have no board
corners yet</b> and all of them must be filled, especially the bottom corners of the image (stand the board on
the floor close to the camera for those). Aim for all four bars green, no red, and 30-40 views. Keep the whole
board in view.</li>
<li><b>Calibrate.</b> Then hold the board in view: the screen shows its distance from the camera. Check it with a ruler.</li></ol>
<script>function c(x){fetch('/cmd/'+x).then(r=>r.json()).then(u)}
function u(j){document.getElementById('s').textContent=j.text}
setInterval(()=>fetch('/status').then(r=>r.json()).then(u).catch(()=>{}),700)</script></body></html>"""


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE, "text/html; charset=utf-8")
            elif self.path == "/status":
                self.send(json.dumps(app.status()).encode(), "application/json")
            elif self.path.startswith("/cmd/"):
                app.command(self.path[5:])
                self.send(json.dumps(app.status()).encode(), "application/json")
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
    server = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"live view on http://<robot-ip>:{HTTP_PORT}", flush=True)
    app.run()
