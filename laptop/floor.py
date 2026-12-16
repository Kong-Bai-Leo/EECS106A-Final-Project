"""Where things are on the floor, worked out from the robot's camera picture.

The camera sits about 5.5 cm above the floor, looking forward. Positions on the floor are written as
[forward, left] in metres, measured from the point on the floor straight under the camera ("floor coordinates").
pick_setup.json holds the floor plane as the camera sees it (measured from ArUco tags lying on the floor, see
robot/floor_check.py), so every pixel below the horizon can be turned into a floor position, with no tags needed.

The wheels' odometry gives the robot's pose in a fixed frame ("odometry coordinates"): x and y in metres and the
heading (yaw) in degrees, for the point midway between the two wheels. The camera is CAMERA_AHEAD_M in front of
that point. The helpers at the bottom convert between the two.
"""
import math
import re
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
CAMERA_YAML = REPO / "cameras" / "calibration" / "c922_640x480.yaml"
WIDTH, HEIGHT = 640, 480          # the robot camera's picture size
CAMERA_AHEAD_M = 0.08             # the camera is about this far in front of the wheels' axis (a measured guess)


def load_camera(path=CAMERA_YAML):
    """The camera matrix K and distortion coefficients D from the calibration file (ROS camera_info YAML)."""
    text = Path(path).read_text()

    def numbers(key):
        match = re.search(key + r":.*?data:\s*\[([^\]]*)\]", text, re.S)
        return np.array([float(v) for v in match.group(1).split(",")])
    return numbers("camera_matrix").reshape(3, 3), numbers("distortion_coefficients")


def polygon_centroid(points):
    """The centre of area of a closed polygon (N x 2). Falls back to the mean of the corners if it has no area."""
    x, y = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return points.mean(0)
    return np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6 * area)


class Floor:
    """Turns pixels into floor positions and back, using the floor plane from pick_setup.json."""

    def __init__(self, setup, K, D):
        up = np.array(setup["floor"]["up_cam"], float)             # "up", in camera coordinates
        self.up = up / np.linalg.norm(up)
        self.h = float(setup["floor"]["camera_height_m"])          # the camera's height above the floor
        forward = np.array([0.0, 0.0, 1.0]) - self.up[2] * self.up   # the camera's view, flattened onto the floor
        self.fwd = forward / np.linalg.norm(forward)
        self.left = np.cross(self.up, self.fwd)
        self.K, self.D = K, D

    def rays(self, px):
        """Viewing directions (camera coordinates, z = 1) of N pixels."""
        flat = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), self.K, self.D).reshape(-1, 2)
        return np.c_[flat, np.ones(len(flat))]

    def to_ground(self, px, lift=0.0):
        """N pixels -> N floor positions [forward, left] (or `lift` metres above the floor). Pixels at or above
        the horizon never reach the floor: NaN."""
        r = self.rays(px)
        down = -(r @ self.up)
        scale = np.full(len(r), np.nan)
        below = down > 1e-6
        scale[below] = (self.h - lift) / down[below]
        p = r * scale[:, None]
        return np.c_[p @ self.fwd, p @ self.left]

    def bearing(self, px):
        """Directions of pixels as seen from the camera, flat on the floor (radians, + to the left). Unlike floor
        positions, these stay sensible near and above the horizon."""
        r = self.rays(px)
        return np.arctan2(r @ self.left, r @ self.fwd)

    def elevation(self, px):
        """Angles of pixels above the horizontal (radians, negative below it)."""
        r = self.rays(px)
        return np.arctan2(r @ self.up, np.hypot(r @ self.fwd, r @ self.left))

    def to_pixel(self, ground, lift=0.0):
        """A floor position [forward, left] (or `lift` metres above it) -> its pixel."""
        p = ground[0] * self.fwd + ground[1] * self.left + (lift - self.h) * self.up
        px, _ = cv2.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
        return px.reshape(2)


# ---- floor coordinates (relative to the camera) <-> odometry coordinates (fixed)

def camera_pose(odom):
    """(x, y, heading in radians) of the floor point under the camera, in odometry coordinates."""
    yaw = math.radians(odom["yaw_deg"])
    return odom["x"] + CAMERA_AHEAD_M * math.cos(yaw), odom["y"] + CAMERA_AHEAD_M * math.sin(yaw), yaw


def camera_to_odom(odom, point):
    """A floor position [forward, left] seen from the robot at `odom` -> odometry x, y."""
    x, y, yaw = camera_pose(odom)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * point[0] - s * point[1], y + s * point[0] + c * point[1]])


def odom_to_camera(odom, point):
    """Odometry x, y -> a floor position [forward, left] seen from the robot at `odom`."""
    x, y, yaw = camera_pose(odom)
    dx, dy = point[0] - x, point[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy])
