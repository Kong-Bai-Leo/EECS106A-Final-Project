# Refit the camera-to-arm calibration from the saved auto-calibration samples, pinned to the floor that
# floor_check.py measured (assumes the arm's base sits parallel to the floor). Prints a comparison; with --save
# it writes cam_to_arm.json (the old one is kept as a backup). Restart tag_follow.py afterwards to load it.
# Usage: python -I refit_floor.py --base-height 0.175 [--save] [--samples f] [--floor f] [--calib f]
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_kinematics as kin  # noqa: E402
import tag_follow as tfm  # noqa: E402


def describe(label, r, floor):
    T = r["T_base_cam"]
    z_axis = T[:3, 2]
    up_err = ""
    if floor is not None:
        up = T[:3, :3] @ np.asarray(floor["up_cam"], float)
        up_err = f" | off the floor's tilt by {np.degrees(np.arccos(np.clip(up[2], -1, 1))):.1f} deg"
    offs = ", ".join(f"{kin.JOINTS[j]} {np.degrees(r['dq'][j]):+.1f}" for j in tfm.OFFSET_JOINTS)
    print(f"{label}\n   RMS {r['rms_px']:.2f} px over {len(r['used'])} samples, tag centres {r['err3d_mm_median']:.1f} mm "
          f"(median) | camera looks {-np.degrees(np.arcsin(z_axis[2])):+.1f} deg down, at "
          f"x {T[0, 3] * 100:.1f} y {T[1, 3] * 100:.1f} z {T[2, 3] * 100:.1f} cm{up_err}\n   corrections (deg): {offs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-height", type=float, required=True, help="floor to the bottom of the arm's base, m")
    ap.add_argument("--samples", default=str(tfm.SAMPLES_FILE))
    ap.add_argument("--floor", default=str(tfm.OUT / "floor.json"))
    ap.add_argument("--calib", default=str(tfm.CAM_TO_ARM))
    ap.add_argument("--up-sigma-deg", type=float, default=0.5)
    ap.add_argument("--z-sigma-m", type=float, default=0.005)
    ap.add_argument("--touches", default=None,
                    help='JSON list of {"q_deg": [...]} moments when the jaw tips touched the floor tags\' centres')
    ap.add_argument("--touch-sigma-m", type=float, default=0.007)
    ap.add_argument("--use", default="C", help="which fit --save writes: C, D or E")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    K, D, _ = tfm.load_camera(tfm.CAMERA_YAML)
    samples = json.loads(Path(a.samples).read_text())
    fl = json.loads(Path(a.floor).read_text())
    old = json.loads(Path(a.calib).read_text()) if Path(a.calib).exists() else {}
    cam_z = fl["camera_height_m"] - a.base_height
    print(f"{len(samples)} samples. Floor ({fl['date']}, {fl['source']}, {len(fl['tags'])} tags): camera "
          f"{fl['camera_height_m'] * 100:.1f} cm above it; base {a.base_height * 100:.1f} cm above it, so the camera "
          f"should be at z {cam_z * 100:.1f} cm in the arm frame")
    free = tfm.solve_cam_to_arm(samples, K, D)
    describe("A. no floor (what auto-calibrate saved)", free, fl)
    tilt = tfm.solve_cam_to_arm(samples, K, D, {"up_cam": fl["up_cam"], "up_sigma_deg": a.up_sigma_deg})
    describe("B. floor tilt", tilt, fl)
    both = tfm.solve_cam_to_arm(samples, K, D, {"up_cam": fl["up_cam"], "up_sigma_deg": a.up_sigma_deg,
                                                "cam_z_m": cam_z, "z_sigma_m": a.z_sigma_m})
    describe("C. floor tilt and camera height", both, fl)
    fits = {"C": both}
    if a.touches:
        touch_q = [np.radians(t["q_deg"][:5]) for t in json.loads(Path(a.touches).read_text())]
        # pair touches with tags by their left-right order (y), which no plausible calibration error flips
        T_bc = both["T_base_cam"]
        tags = sorted(fl["tags"], key=lambda tg: (T_bc @ np.append(tg["t_cam"], 1))[1])
        touch_q = sorted(touch_q, key=lambda qq: kin.tcp_pose(qq + both["dq"])[1, 3])
        if len(touch_q) != len(tags):
            print(f"{len(touch_q)} touches but {len(tags)} tags: pairing the outermost ones only")
        pairs = list(zip(touch_q, tags)) if len(touch_q) == len(tags) else []
        touches = [{"q": qq, "p_cam": tg["t_cam"], "sigma_m": a.touch_sigma_m} for qq, tg in pairs]
        print("touches paired with tags", [tg["id"] for _, tg in pairs])
        fl_prior = {"up_cam": fl["up_cam"], "up_sigma_deg": a.up_sigma_deg, "cam_z_m": cam_z, "z_sigma_m": a.z_sigma_m}
        fits["D"] = tfm.solve_cam_to_arm(samples, K, D, fl_prior, touches)
        describe("D. floor + touches", fits["D"], fl)
        fits["E"] = tfm.solve_cam_to_arm(samples, K, D, None, touches)
        describe("E. touches only (no floor)", fits["E"], fl)
        for name in ("A", "C", "D", "E"):
            r = {"A": free, "C": both}.get(name) or fits[name]
            errs = []
            for tch in touches:
                p = kin.tcp_pose(tch["q"] + r["dq"])[:3, 3]
                pc = r["T_base_cam"] @ np.append(tch["p_cam"], 1)
                errs.append(np.linalg.norm(p - pc[:3]) * 1000)
            tips_z = [kin.tcp_pose(tch["q"] + r["dq"])[2, 3] * 100 for tch in touches]
            print(f"   {name}: tips vs tags {np.round(errs).astype(int).tolist()} mm; tips' height "
                  f"{np.round(tips_z, 1).tolist()} cm (floor at {-a.base_height * 100:.1f})")
    if not a.save:
        print("(not saved; add --save [--use D] to write a fit to", a.calib + ")")
        return
    r = fits[a.use]
    data = {"T_base_cam": r["T_base_cam"].tolist(), "T_cam_base": r["T_cam_base"].tolist(),
            "T_gripper_tag": r["T_gripper_tag"].tolist(),
            "joint_offsets_deg": {kin.JOINTS[j]: round(float(np.degrees(r["dq"][j])), 2) for j in range(5)},
            "rms_px": round(r["rms_px"], 3), "median_3d_error_mm": round(r["err3d_mm_median"], 1),
            "samples_used": len(r["used"]), "samples_total": len(samples),
            "per_sample_px": [round(float(v), 2) for v in r["per_sample_px"]],
            "gripper_tag": samples[0].get("tag", tfm.GRIPPER_TAG), "tag_size_m": samples[0]["size"],
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "floor": {"up_cam": fl["up_cam"], "camera_height_m": fl["camera_height_m"],
                      "base_height_m": a.base_height, "floor_z_base_m": -a.base_height, "measured": fl["date"]}}
    for k in ("autocal_start_pose_deg", "repeatability_mm"):
        if k in old:
            data[k] = old[k]
    if Path(a.calib).exists():
        backup = Path(a.calib).with_name(f"cam_to_arm_before_floor_{time.strftime('%Y%m%d_%H%M%S')}.json")
        shutil.copy(a.calib, backup)
        print("old calibration kept as", backup)
    Path(a.calib).write_text(json.dumps(data, indent=2))
    print("saved", a.calib, "- restart tag_follow.py to load it")


if __name__ == "__main__":
    main()
