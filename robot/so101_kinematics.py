"""Forward and inverse kinematics of the SO-101 arm, in plain numpy.

Joint frames are copied from so101_new_calib.urdf (TheRobotStudio/SO-ARM100, Apache-2.0), the model
LeRobot uses for this arm. In that model a joint angle of 0 is the middle of the joint's calibrated
range, which is exactly LeRobot's "degrees" reading: (position - mid) * 360 / 4095.
Angles here are radians; lengths are metres; the base frame is the arm's base_link (z up through
the shoulder_pan axis when the base sits flat).
"""
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# (xyz, rpy) of each joint's origin in its parent link, from the URDF. Every joint turns about its own z.
_ORIGINS = [
    ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),          # shoulder_pan
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),                   # shoulder_lift
    ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),         # elbow_flex
    ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),          # wrist_flex
    ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),                 # wrist_roll
]
# gripper_frame_link: the point between the jaw tips; its +z axis points out along the fingers.
_TCP = ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0))

# URDF joint limits (rad); the servos' own calibrated limits are applied on top of these.
URDF_LIMITS = np.array([[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69],
                        [-1.65806, 1.65806], [-2.74385, 2.84121]])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = _rpy(*rpy)
    t[:3, 3] = xyz
    return t


_ORIGIN_TF = [_tf(*o) for o in _ORIGINS]
_TCP_TF = _tf(*_TCP)


def _rz(q):
    c, s = np.cos(q), np.sin(q)
    t = np.eye(4)
    t[0, 0], t[0, 1], t[1, 0], t[1, 1] = c, -s, s, c
    return t


def chain(q):
    """4x4 poses in the base frame of: shoulder, upper arm, lower arm, wrist, gripper, TCP."""
    out, t = [], np.eye(4)
    for origin, qi in zip(_ORIGIN_TF, q):
        t = t @ origin @ _rz(qi)
        out.append(t)
    out.append(t @ _TCP_TF)
    return out


def gripper_pose(q):
    """Pose of gripper_link (the frame after wrist_roll) in the base frame."""
    return chain(q)[4]


def tcp_pose(q):
    return chain(q)[5]


def _jacobian(f, q, idx, eps=1e-5):
    f0 = f(q)
    jac = np.zeros((f0.size, len(idx)))
    for k, i in enumerate(idx):
        dq = np.array(q, float)
        dq[i] += eps
        jac[:, k] = (f(dq) - f0) / eps
    return f0, jac


def ik(p_goal, q_seed, limits, approach=None, approach_weight=0.05, iters=40):
    """Joint angles that put the TCP at p_goal (base frame).

    Moves pan, lift, elbow and wrist_flex; wrist_roll stays at q_seed's value. `approach` is an
    optional preferred pointing direction of the fingers (unit vector, base frame); it is followed only
    as far as it doesn't cost position accuracy. `limits` is a (5, 2) array in radians.
    Returns (q, position_error_m). If p_goal is out of reach, q is the closest reachable pose.
    """
    idx = [0, 1, 2, 3]
    q = np.clip(np.array(q_seed, float), limits[:, 0], limits[:, 1])

    def residual(qq, w):
        t = tcp_pose(qq)
        r = t[:3, 3] - p_goal
        if w > 0:
            r = np.concatenate([r, w * (t[:3, 2] - approach)])
        return r

    # 1) position plus the preferred approach direction, 2) position only, starting from there
    for w in ((approach_weight, 0.0) if approach is not None else (0.0,)):
        f = lambda qq: residual(qq, w)  # noqa: E731
        r, jac = _jacobian(f, q, idx)
        cost, lam = r @ r, 1e-2
        for _ in range(iters):
            a = jac.T @ jac
            step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-9), -jac.T @ r)
            q_new = q.copy()
            q_new[idx] += step
            q_new = np.clip(q_new, limits[:, 0], limits[:, 1])
            r_new = f(q_new)
            if r_new @ r_new < cost:
                done = cost - r_new @ r_new < 1e-12 or np.abs(step).max() < 1e-5
                q, r, cost, lam = q_new, r_new, r_new @ r_new, max(lam / 3, 1e-6)
                if done:
                    break
                jac = _jacobian(f, q, idx)[1]
            else:
                lam *= 4
                if lam > 1e3:            # no step helps any more: at the (closest) solution
                    break
    err = np.linalg.norm(tcp_pose(q)[:3, 3] - p_goal)
    return q, err
