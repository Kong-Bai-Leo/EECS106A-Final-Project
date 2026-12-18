"""Time-parameterized SO-101 joint commands, shared by the Pi and the ideal servo simulation."""
import numpy as np


def parse_path(parts):
    """Decode /cmd/path/<deg per second>/<pose>/<pose>/... with six angles per pose."""
    if not 2 <= len(parts) <= 33:
        raise ValueError("Expected 1 to 32 poses")
    speed = float(parts[0])
    points = np.array([[float(v) for v in p.split(",")] for p in parts[1:]])
    if points.shape[1] != 6 or not np.isfinite(points).all() or not 5 <= speed <= 60:
        raise ValueError("Expected six finite angles and 5 to 60 deg/s")
    if np.any(points[:, 5] != points[0, 5]):
        raise ValueError("Gripper changes need separate commands")
    return points, speed


class JointTrajectory:
    """Blend velocity through taught poses. Use the same angular unit for points and speed."""

    RAMP_S = 0.30

    def __init__(self, start, points, speed):
        self.q = np.vstack((start, points))
        delta = np.diff(self.q, axis=0)
        h = self.RAMP_S
        # At each waypoint, keep only velocity shared by the incoming and outgoing
        # segments. Each reversing axis stops, while other axes can continue.
        travel = np.max(np.abs(delta), axis=1) / speed
        nominal = delta / np.maximum(travel, 2 * h)[:, None]
        left, right = nominal[:-1], nominal[1:]
        self.v = np.zeros_like(self.q, dtype=float)
        self.v[1:-1] = np.where(left * right > 0,
                                np.sign(left) * np.minimum(abs(left), abs(right)), 0.0)
        # Each velocity ramp spans h seconds and averages its two boundary
        # velocities. Solve for the shortest cruise time respecting the speed cap.
        remaining = delta - 0.5 * h * (self.v[:-1] + self.v[1:])
        span = np.maximum(h, np.max(abs(remaining), axis=1) / speed)
        self.cruise = remaining / span[:, None]
        self.times = np.r_[0.0, np.cumsum(span + h)]
        self.elapsed = 0.0
        self.index = 0                  # number of waypoints reached

    @property
    def done(self):
        return self.index == len(self.cruise)

    def step(self, dt):
        self.elapsed += max(0.0, dt)
        while not self.done and self.elapsed + 1e-9 >= self.times[self.index + 1]:
            self.index += 1
        if self.done:
            return self.q[-1].copy()
        i, h = self.index, self.RAMP_S
        t, back = self.elapsed - self.times[i], self.times[i + 1] - self.elapsed
        v = self.cruise[i]
        if t < h:
            return self.q[i] + self._ramp(t, self.v[i], v)
        if back < h:
            return self.q[i + 1] - self._ramp(back, self.v[i + 1], v)
        return self.q[i] + 0.5 * h * (self.v[i] + v) + (t - h) * v

    def _ramp(self, t, initial, final):
        # Integral of quintic smoothstep. Acceleration and jerk vanish at both ends.
        x = t / self.RAMP_S
        return initial * t + (final - initial) * self.RAMP_S * x**4 * (2.5 - 3*x + x*x)
