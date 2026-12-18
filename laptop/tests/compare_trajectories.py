"""Compare arm commands in the same offline cleaning scenario with both motion profiles."""
import math

import numpy as np

from turtlebot_swift import Simulation, TOWEL


def wipe_trace(run):
    """Pan samples from lowering the rag to returning to center, including settling."""
    start, end = [next(t for t, k, _ in run.notices if k == kind)
                  for kind in ("arm_wipe_1_down", "arm_wipe_2_done")]
    t = run.trace[:, 0]
    return run.trace[(t >= start) & (t <= end)][:, [0, 4]]


def motion(trace):
    """Finite differences at interval midpoints, using the actual simulation timestamps."""
    t, q = trace[:, 0], trace[:, 1:]
    peak = []
    for _ in range(3):
        q = np.diff(q, axis=0) / np.diff(t)[:, None]
        t = (t[1:] + t[:-1]) / 2
        peak.append(float(np.max(np.abs(q))))
    return (*peak, float(np.sqrt(np.mean(q ** 2))))


def metrics(run):
    wipe = wipe_trace(run)
    # Exclude the gripper, whose opening and squeezing are separate actions.
    arm = motion(run.trace[:, [0, 4, 5, 6, 7, 8]])
    pan = motion(wipe)
    return {
        "Total time (s)": run.now,
        "Grasp closures": len(run.closed),
        "Wipes": run.wipes,
        "Return error (mm)": math.dist(run.drops[1], TOWEL) * 1000,
        "Arm peak speed (deg/s)": arm[0],
        "Arm peak acceleration (deg/s^2)": arm[1],
        "Arm peak jerk (deg/s^3)": arm[2],
        "Arm RMS jerk (deg/s^3)": arm[3],
        "Wipe time (s)": wipe[-1, 0] - wipe[0, 0],
        "Pan range (deg)": np.ptp(wipe[:, 1]),
        "Pan peak speed (deg/s)": pan[0],
        "Pan peak acceleration (deg/s^2)": pan[1],
        "Pan peak jerk (deg/s^3)": pan[2],
        "Pan RMS jerk (deg/s^3)": pan[3],
    }


if __name__ == "__main__":
    runs = [Simulation("clear spot", smooth=enabled).run() for enabled in (False, True)]
    for run in runs:
        if not run.pk.state.startswith("DONE"):
            raise RuntimeError(run.pk.state)
    old, new = map(metrics, runs)
    print(f"{'Clear spot / ideal servos':<34}{'Before':>11}{'After':>11}")
    for label in old:
        print(f"{label:<34}{old[label]:11.2f}{new[label]:11.2f}")
