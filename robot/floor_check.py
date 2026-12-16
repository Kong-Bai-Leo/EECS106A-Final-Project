# Measure the floor from ArUco tags lying flat on it: how high the camera is above it and how the camera is
# tilted, compared with what the camera-to-arm calibration says (assuming the arm's base sits parallel to the
# floor). Read-only: the arm is not touched. Frames come from the running tag_follow.py (/frame.jpg) if it is
# up, else straight from the camera. The result is saved to ~/tagfollow/floor.json for the calibration refit.
# Usage: python -I floor_check.py [image.jpg]   (no image: 40 frames; saves /tmp/floor.jpg)
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tag_follow.py sits next to this file
import tag_follow as tfm  # noqa: E402

K, D, FOCUS = tfm.load_camera(tfm.CAMERA_YAML)
SIZES = tfm.load_tag_sizes(tfm.TAG_SIZES_YAML)
CAL = json.load(open(tfm.CAM_TO_ARM))
T_BC = np.array(CAL["T_base_cam"])
UP_CAL = T_BC[2, :3]          # the arm base's +z (up, if the base is level) in camera coordinates


def grab(n=40):
    try:                                       # tag_follow.py running: it owns the camera, so ask it
        frames, seen = [], set()
        t_end = time.time() + 10
        while len(frames) < n and time.time() < t_end:
            r = urllib.request.urlopen(f"http://localhost:{tfm.HTTP_PORT}/frame.jpg", timeout=2)
            body, seq = r.read(), r.headers.get("X-Frame-Seq")
            if seq not in seen:
                seen.add(seq)
                frames.append(cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR))
            time.sleep(0.03)
        if frames:
            return frames
    except OSError:
        pass
    path = os.path.realpath(tfm.DEVICE)
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, tfm.W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tfm.H)
    fd = os.open(path, os.O_RDWR)
    import fcntl
    import struct
    for cid, val in ((tfm.FOCUS_AUTO, 0), (tfm.FOCUS_ABSOLUTE, FOCUS), (tfm.ZOOM_ABSOLUTE, 100)):
        fcntl.ioctl(fd, tfm.VIDIOC_S_CTRL, struct.pack("Ii", cid, val))
    frames = []
    for i in range(n + 15):
        ok, f = cap.read()
        if ok and i >= 15:
            frames.append(f)
    cap.release()
    os.close(fd)
    return frames


def tilt_text(up):
    """Optical axis elevation and image roll for a given up direction (camera coordinates)."""
    return (f"camera looks {abs(np.degrees(np.arcsin(up[2]))):.1f} deg {'ABOVE' if up[2] > 0 else 'below'} level, "
            f"image tilted {abs(np.degrees(np.arcsin(up[0]))):.1f} deg "
            f"({'right side up' if up[0] < 0 else 'left side up'})")


def main():
    frames = [cv2.imread(sys.argv[1])] if len(sys.argv) > 1 else grab()
    # Tags on the floor are seen nearly edge-on from this low camera: loosen the detector for squashed tags,
    # and look again at a 3x enlarged picture for any tag the first pass missed.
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
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    seen = {}
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        found = {int(i): c for c, i in zip(corners, ids.ravel())} if ids is not None else {}
        big_c, big_ids, _ = det.detectMarkers(cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
        for c, i in zip(big_c if big_ids is not None else [], big_ids.ravel() if big_ids is not None else []):
            if int(i) not in found:
                c = cv2.cornerSubPix(gray, (c.reshape(4, 1, 2) / 3).astype(np.float32), (3, 3), (-1, -1),
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                found[int(i)] = c
        for i, c in found.items():
            if i == tfm.GRIPPER_TAG or i not in SIZES:
                continue
            obj = tfm.tag_corners_3d(SIZES[i])
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, c.reshape(4, 2), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            sols = sorted(((float(e), cv2.Rodrigues(r)[0][:, 2], t.ravel()) for r, t, e in
                           zip(rvecs, tvecs, np.ravel(errs))), key=lambda s: s[0])
            if sols:
                seen.setdefault(i, []).append((sols, c.reshape(4, 2)))
    img = frames[-1].copy()
    rare = {i: len(o) for i, o in seen.items() if len(o) < min(5, len(frames))}
    if rare:                                   # the loose settings can see a tag in noise once in a while
        print("ignored (seen in too few frames):", rare)
        seen = {i: o for i, o in seen.items() if i not in rare}
    if not seen:
        print(f"no floor tags seen in {len(frames)} frames")
        cv2.imwrite("/tmp/floor.jpg" if os.name != "nt" else "floor.jpg", img)
        return
    print(f"{len(frames)} frames. Calibration says: {tilt_text(UP_CAL)} (if the arm's base is level)")
    est = {}
    for i, obs in seen.items():
        t = np.median([o[0][0][2] for o in obs], axis=0)
        up = np.median(np.array([o[0][0][1] for o in obs]), axis=0)
        up /= np.linalg.norm(up)
        if up @ -t < 0:                                   # make it point to the camera's side of the floor
            up = -up
        est[i] = (t, up, float(-up @ t))
    if len(est) >= 3:            # keep the tags that agree on the floor (drops "tags" seen on boxes, walls...)
        mu = np.median([e[1] for e in est.values()], axis=0)
        mu /= np.linalg.norm(mu)
        mh = np.median([e[2] for e in est.values()])
        off = {i: (np.degrees(np.arccos(np.clip(e[1] @ mu, -1, 1))), abs(e[2] - mh)) for i, e in est.items()}
        bad = {i: o for i, o in off.items() if o[0] > 8 or o[1] > 0.02}
        for i, (a, dh) in bad.items():
            print(f"tag {i} ignored: not on the same floor as the others ({a:.0f} deg, {dh * 100:.1f} cm off)")
        seen = {i: o for i, o in seen.items() if i not in bad}
    centres, ups, per_tag = [], [], []
    for i, obs in sorted(seen.items()):
        t, up, _ = est[i]
        view = np.degrees(np.arccos(np.clip(up @ (-t / np.linalg.norm(t)), -1, 1)))
        alt = obs[-1][0][1] if len(obs[-1][0]) > 1 else None
        amb = f", other pose fits {alt[0] / max(obs[-1][0][0][0], 1e-9):.1f}x worse" if alt else ""
        h = -up @ t
        p_base = (T_BC @ np.append(t, 1))[:3]
        print(f"tag {i} ({SIZES[i] * 1000:.0f} mm, seen in {len(obs)} frames): {np.linalg.norm(t) * 100:.1f} cm away, "
              f"viewed {view:.0f} deg off its face{amb}")
        print(f"   from this tag alone: camera {h * 100:.1f} cm above the tag's surface; {tilt_text(up)}; "
              f"{np.degrees(np.arccos(np.clip(up @ UP_CAL, -1, 1))):.1f} deg from the calibration's 'up'")
        print(f"   tag centre in the arm frame (calibration): x {p_base[0] * 100:.1f}  y {p_base[1] * 100:.1f}  "
              f"z {p_base[2] * 100:.1f} cm")
        centres.append(t)
        ups.append(up)
        per_tag.append({"id": i, "size_m": SIZES[i], "frames": len(obs), "t_cam": t.tolist(), "up_cam": up.tolist(),
                        "camera_height_m": float(h), "view_deg": float(view)})
        cv2.aruco.drawDetectedMarkers(img, [obs[-1][1].reshape(1, 4, 2).astype(np.float32)], np.array([[i]]))
    result = {"date": time.strftime("%Y-%m-%d %H:%M"), "frames": len(frames), "tags": per_tag,
              "calibration_date": CAL.get("date")}
    up = np.mean(ups, axis=0)                              # all tags lie on one floor: average their normals
    up /= np.linalg.norm(up)
    result.update(up_cam=up.tolist(), camera_height_m=float(np.mean([-up @ t for t in centres])), source="tag normals")
    if len(centres) >= 3:
        c = np.array(centres)
        m = c.mean(0)
        up = np.linalg.svd(c - m)[2][2]
        up = up if up @ -m > 0 else -up
        fit = np.abs((c - m) @ up).max()
        print(f"plane through the {len(c)} tag centres (worst tag {fit * 1000:.1f} mm off it): camera "
              f"{-up @ m * 100:.1f} cm above it; {tilt_text(up)}; "
              f"{np.degrees(np.arccos(np.clip(up @ UP_CAL, -1, 1))):.1f} deg from the calibration's 'up'")
        agree = np.degrees(np.arccos(np.clip(up @ np.array(result["up_cam"]), -1, 1)))
        spread = np.linalg.svd(c - m)[1][1] / np.sqrt(len(c))   # how far the tags spread across their line
        print(f"   plane vs the tags' own tilt: {agree:.1f} deg apart; tags spread {spread * 100:.1f} cm off their "
              "common line")
        # A plane needs tags spread in both directions (three in a row can tip about the row) and a 4th tag to
        # check the fit; tag positions stay accurate at shallow views, their tilt less so: then prefer the plane.
        if len(c) >= 4 and spread > 0.03 and fit < 0.005 and agree < 3.0:
            result.update(up_cam=up.tolist(), camera_height_m=float(-up @ m), source="plane through tag centres",
                          plane_fit_mm=float(fit * 1000), plane_vs_normals_deg=float(agree))
    up = np.array(result["up_cam"])
    print(f"RESULT ({result['source']}): camera {result['camera_height_m'] * 100:.1f} cm above the floor tags; "
          f"{tilt_text(up)}")
    cam_z = T_BC[2, 3]
    print(f"calibration puts the camera {-cam_z * 100:.1f} cm below the arm's base, so the arm's base would be "
          f"{(result['camera_height_m'] - cam_z) * 100:.1f} cm above the tags (only as good as the calibration)")
    dst = (tfm.OUT if tfm.OUT.exists() else Path(".")) / "floor.json"
    dst.write_text(json.dumps(result, indent=1))
    print("saved", dst)
    cv2.imwrite("/tmp/floor.jpg" if os.name != "nt" else "floor.jpg", img)


if __name__ == "__main__":
    main()
