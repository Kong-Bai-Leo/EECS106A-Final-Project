"""The arm's taught path, from its folded rest pose down to the floor spot it reaches, and how high the jaw tips
are along it.

The path was recorded by moving the limp arm by hand (teach_reach_spot.py) and is stored in pick_setup.json as
lift, elbow and wrist angles. It comes down nearly straight above the spot, so "go to height z" just means "go to
the point of the path where the jaw tips are z above the floor". The heights come from the arm's kinematic model
(robot/so101_kinematics.py), measured from the taught floor touch.
"""
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def kinematics():
    """The arm model robot/so101_kinematics.py. It lives with the robot's code; these two stand-ins let it
    import on Windows (they are only used on the robot)."""
    sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
    sys.modules.setdefault("scservo_sdk", types.ModuleType("scservo_sdk"))
    robot_dir = str(REPO / "robot")
    if robot_dir not in sys.path:
        sys.path.insert(0, robot_dir)
    import so101_kinematics
    return so101_kinematics


class ArmPath:
    def __init__(self, setup):
        self.kin = kinematics()
        self.touch = setup["touch_deg"]["pose"]          # pan, lift, elbow, wrist, roll with the tips on the floor
        lift_elbow_wrist = [np.array(p, float) for p in setup["path_deg"]["out"]]
        self.points = lift_elbow_wrist + [np.array(setup["path_deg"]["above_low"], float),
                                          np.array(self.touch[1:4], float)]
        self.heights = [self.tip_height(p) for p in self.points]

    def tip_height(self, lift_elbow_wrist):
        """Height of the jaw tips above the floor (the taught touch) for these lift, elbow and wrist angles. The
        pan doesn't change it."""
        def model_z(lew):
            return self.kin.tcp_pose(np.radians([self.touch[0], *lew, self.touch[4]]))[2, 3]
        return float(model_z(lift_elbow_wrist) - model_z(self.touch[1:4]))

    def at_height(self, z):
        """(i, lift_elbow_wrist): where the path has the jaw tips at height z, between its points i and i + 1."""
        zs = self.heights
        if z >= zs[0]:
            return 0, self.points[0]
        for i in range(len(zs) - 1):
            if zs[i] >= z >= zs[i + 1]:
                a, b = self.points[i], self.points[i + 1]
                lo, hi = 0.0, 1.0            # bisection: the height doesn't change linearly along a joint-space step
                for _ in range(30):
                    f = (lo + hi) / 2
                    lo, hi = (f, hi) if self.tip_height(a + f * (b - a)) > z else (lo, f)
                return i, a + lo * (b - a)
        return len(zs) - 1, self.points[-1]
