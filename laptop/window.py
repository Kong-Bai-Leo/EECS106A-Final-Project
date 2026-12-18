"""Drawing the demo's window: the camera picture with what was found on it, and a status panel below.

  red outline       the rag (yellow cross: its centre; yellow dots: its near edge on the floor)
  green X           the grasp point
  blue ring         the floor spot the arm reaches
  magenta dot       SAM's point, when SAM finds the rag close up
  cyan              the spill (dim orange boxes: other things Grounding DINO thought might be one)
  cyan ring         where the spill is remembered, when it isn't seen right now
  green ring        original grasp position during the return trip
"""
import math
import time

import cv2
import numpy as np

from floor import HEIGHT, WIDTH, odom_to_camera, polygon_centroid
from spill_finder import CHECK_EVERY_S, SPILL_BGR

RED, YELLOW, GREEN, BLUE, MAGENTA = (0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255)


def put(picture, text, org, scale=0.6):
    """White text with a black outline, readable on any background."""
    cv2.putText(picture, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(picture, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_rag(picture, rag, candidates, info):
    """A copy of the picture with the rag's outline, YOLOE's best candidates and an info line."""
    out = picture.copy()
    if rag is not None:
        outline = rag["outline"]
        o = outline.astype(np.int32)
        overlay = out.copy()
        cv2.fillPoly(overlay, [o], RED)
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
        cv2.polylines(out, [o], True, RED, 2)
        x0, y0, x1, y1 = map(int, rag["box"])
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 128, 0), 1)
        u, v = map(int, polygon_centroid(outline).tolist())
        cv2.drawMarker(out, (u, v), YELLOW, cv2.MARKER_CROSS, 18, 2)
        label = f"{rag['name']} {rag['score']:.2f}"
        cut_off = ((outline[:, 0] < 3).any() or (outline[:, 1] < 3).any() or (outline[:, 0] > WIDTH - 4).any()
                   or (outline[:, 1] > HEIGHT - 4).any())
        if cut_off:
            label += "  (cut off by the picture edge)"
        put(out, label, (x0, max(18, y0 - 8)))
    for i, (name, score, _) in enumerate(candidates[:4]):
        put(out, f"{name} {score:.2f}", (10, 48 + 20 * i), 0.5)
    put(out, info, (10, 22))
    return out


def draw_spill(out, spill, candidates, floor, label=True):
    """Mark the spill (filled cyan) and the other DINO boxes (dim) on a picture, in place."""
    for c in candidates:
        if c is not spill:
            x0, y0, x1, y1 = [int(round(v)) for v in c["box"]]
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 90, 160), 1)
    if spill is None:
        return out
    o = np.round(spill["outline"]).astype(np.int32)
    overlay = out.copy()
    cv2.fillPoly(overlay, [o], SPILL_BGR)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, dst=out)
    cv2.polylines(out, [o], True, SPILL_BGR, 2)
    x0, y0, x1, y1 = [int(round(v)) for v in spill["box"]]
    cv2.rectangle(out, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), SPILL_BGR, 1)
    u, v = np.round(floor.to_pixel(spill["centre_m"])).astype(int)
    cv2.drawMarker(out, (int(u), int(v)), RED, cv2.MARKER_CROSS, 14, 2)
    if label:
        forward, left = spill["centre_m"]
        put(out, f"SPILL {forward * 100:.0f} cm ahead {left * 100:+.0f} left", (max(x0, 0), max(y0 - 8, 14)), 0.45)
    return out


def draw_window(picture, rag, candidates, found, picker, info):
    """The whole window: the picture with everything on it, and the status panel."""
    pk, floor = picker, picker.floor
    out = draw_rag(picture, rag, candidates, info)
    if found is not None and found.get("edge_px") is not None:
        for p in found["edge_px"].astype(int):
            cv2.circle(out, tuple(p), 1, YELLOW, -1)
    spot_px = floor.to_pixel(pk.spot)
    cv2.circle(out, tuple(np.round(spot_px).astype(int)), 9, BLUE, 2)
    put(out, "arm reaches", (int(spot_px[0]) + 12, int(spot_px[1]) + 5), 0.45)
    if rag is not None and rag["name"] == "SAM" and pk.sam_point_px is not None:
        cv2.circle(out, tuple(np.round(pk.sam_point_px).astype(int)), 5, MAGENTA, -1)
    if found is not None and found.get("grasp") is not None:
        grasp_px = floor.to_pixel(found["grasp"])
        cv2.drawMarker(out, tuple(np.round(grasp_px).astype(int)), GREEN, cv2.MARKER_TILTED_CROSS, 16, 2)

    returning = not pk.spill_enabled and pk.rag_origin_odom is not None
    check = pk.spill_check if pk.spill_enabled else None
    fresh = check is not None and time.time() - check[0] < CHECK_EVERY_S + 2.0 and not pk.drive_status.get("moving")
    if fresh:
        draw_spill(out, check[1], check[2], floor)
    odom = pk.drive_status.get("odom")
    target = pk.rag_origin_odom if returning else pk.spill_odom
    remembered = odom_to_camera(odom, target) if target is not None and odom else None
    # Draw the remembered point only within the camera's view (+-25 deg): farther out the lens-distortion
    # model folds points back into the picture
    if (remembered is not None and remembered[0] > 0.08
            and abs(math.degrees(math.atan2(remembered[1], remembered[0]))) < 25
            and not (fresh and check[1] is not None)):
        u, v = np.round(floor.to_pixel(remembered)).astype(int)
        if 0 <= u < WIDTH and 0 <= v < HEIGHT:
            cv2.circle(out, (int(u), int(v)), 10, GREEN if returning else SPILL_BGR, 2)
            put(out, "rag origin" if returning else "spill (remembered)", (int(u) + 13, int(v) + 5), 0.45)
    return np.vstack([out, status_panel(pk, check, remembered, returning)])


def status_panel(pk, check, remembered, returning):
    lines = []
    if pk.next_step:
        lines.append(("NEXT: " + pk.next_step + "   [SPACE]", YELLOW))
    lines.append(("state: " + pk.state, (255, 255, 255)))
    m = pk.measured
    if m and m.get("seen"):
        g = m["grasp"]
        top = "" if pk.rag_height is None else f"   top {'>=' if pk.rag_height[1] else ''}{pk.rag_height[0] * 100:.0f} cm"
        lines.append((f"grasp point {g[0] * 100:.1f} cm ahead, {g[1] * 100:+.1f} cm left   (arm reaches "
                      f"{pk.spot[0] * 100:.1f}, {pk.spot[1] * 100:+.1f})   {m['found']}/{m['frames']} frames{top}",
                      (200, 255, 200)))
    if returning and remembered is not None:
        lines.append((f"rag origin (odom) {remembered[0] * 100:.1f} cm ahead, {remembered[1] * 100:+.1f} cm left", GREEN))
    elif pk.spill_enabled:
        mem = "" if remembered is None else f"   remembered: {remembered[0] * 100:.0f} cm ahead, {remembered[1] * 100:+.0f} left"
        if check is None:
            lines.append(("spill: not looked yet" + mem, (150, 150, 150)))
        elif check[1] is None:
            lines.append((f"spill: none seen ({time.time() - check[0]:.0f} s ago)" + mem, (150, 150, 150)))
        else:
            sp = check[1]
            lines.append((f"SPILL {sp['centre_m'][0] * 100:.0f} cm ahead, {sp['centre_m'][1] * 100:+.0f} cm left, "
                          f"{sp['area_m2'] * 1e4:.0f} cm2   (DINO {sp['score']:.2f}, {time.time() - check[0]:.0f} s ago)",
                          SPILL_BGR))
    wheels, arm = pk.drive_status, pk.arm_status
    if "error" in wheels:
        lines.append(("drive server: not answering", (80, 80, 255)))
    else:
        volts = wheels.get("battery_v")
        lines.append((f"wheels: {'MOVING' if wheels.get('moving') else 'stopped'}   battery {volts} V   "
                      f"{wheels.get('message', '')}",
                      (80, 80, 255) if volts is not None and volts < 11.0 else (220, 220, 220)))
    if "error" in arm:
        lines.append(("arm: not answering", (80, 80, 255)))
    else:
        q = arm.get("q_deg")
        lines.append((f"arm: {arm.get('mode')} {'torque on' if arm.get('torque') else 'limp'}  joints "
                      f"{[round(v) for v in q] if q else '?'}", (220, 220, 220)))
    lines.append(("SPACE next step   r measure again   a automatic   q stop", (150, 150, 150)))
    panel = np.zeros((151, WIDTH, 3), np.uint8)
    for k, (text, colour) in enumerate(lines):
        cv2.putText(panel, text[:95], (8, 20 + 21 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return panel
