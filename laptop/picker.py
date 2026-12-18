"""The demo's job, step by step: pick up the rag, wipe the spill, pick up the rag again and return it.

The Picker runs in its own thread. The main thread (demo.py) keeps looking at the camera pictures and hands it
what it sees: where the rag lies (self.results) and the latest spill check (note_spill). The picker waits for the
user's go-ahead before every step (SPACE in the window, or nothing in automatic mode).

  0. Start: nothing moves and nothing is measured until the first SPACE (or a). The user places the robot so
     the window shows both the rag and the spill. That first key also fixes where the spill is: its last
     sighting before the key, kept in odometry coordinates, so it stays known while the robot turns away to
     get the rag.
  1. Approach: with the arm folded, the robot turns and drives in small steps until the rag's grasp point sits
     on the floor spot the arm reaches, measuring again after every step. The last few centimetres go by
     wheel odometry: by then the rag's near edge has gone below the picture.
  2. Pick: the arm unfolds along its taught path (arm_path.py) to just above the rag's top, opens, goes straight
     down to half the rag's height (stopping early if the rag pushes back), closes and lifts straight up. High
     above the spot it turns 90 degrees aside before folding to keep the hanging rag away from the
     camera. Compare the spot with its pre-grasp appearance. Require two fresh batches with no rag
     detections and a drop in contrast before leaving. This cannot prove the grip. Recheck an uncertain
     view without moving. Retry a confirmed miss up to twice, lower each time.
  3. Go to the spill: turn back toward where the spill is remembered and drive until it sits on the reach spot.
     Close to it the robot no longer turns: it drives straight, and the arm's base (pan) turns to the spill.
  4. Wipe: the arm rises at the side, turns over the spill while high, lowers the rag to the height where the
     gripper closed on it in the pick, sweeps it left and right 4 times, opens and folds.
  5. Find the dropped rag again, repeat the checked pickup and drive back to the original grasp point in
     odometry coordinates. Lower and release the rag without wiping again. Skip this step with --holding,
     which starts after the original pickup.
"""
import math
import threading
import time
from collections import deque
from typing import NamedTuple

import numpy as np

from arm_path import ArmPath
from floor import CAMERA_AHEAD_M, camera_to_odom, odom_to_camera
from rag_finder import camera_covered, pickup_contrast
from recorder import outline_json
from robot_link import Arm, Failed, Stopped, Wheels, get_json

# approaching the rag
EDGE_SEEN_M = 0.115       # the rag's near edge must be at least this far ahead to be measured (closer, it is below
                          # the picture); the last move to the reach spot goes by odometry
TOL_FWD_M = 0.012         # lined up when the grasp point is this close to the reach spot (forward)...
TOL_LEFT_M = 0.03         # ...and sideways (the arm's pan takes up what is left sideways)
FAR_M = 0.35              # beyond this, go only 70 % of the way per step (floor distances are less sure far out)
MAX_STEP_M, MAX_TURN_DEG = 0.25, 30
MAX_ODOM_AGE_S = 0.5      # same freshness limit as drive_server.py
MEASURE_FRAMES, MEASURE_MIN = 6, 3   # a measurement looks at 6 fresh pictures and needs the rag in 3
MEASURE_TIMEOUT_S = 12.0
GUESS_DEPTH_M = 0.05      # SAM's point goes this far beyond the rag's last measured near edge

# picking it up
ARM_SPEED, LOWER_SPEED = 30, 10      # deg/s
TOP_DEFAULT_M = 0.08      # the rag's height if it was never seen whole (its top above the picture)
OPEN_ABOVE_M = 0.03       # the gripper opens this far above the rag's top, then goes straight down...
GRIP_FRACTIONS = (0.5, 0.25, 0.0)   # ...to this fraction of the rag's height on tries 1, 2, 3 (lower after a miss:
                          # the measured top can be a fold behind the grasp point, the cloth there thinner)
GRIP_MIN_M = 0.01         # but not lower than this, and closes there
GRIP_SQUEEZE_DEG = 8.5    # close this far past where the jaws touch (tag_follow.py allows 8.8): presses on the cloth
CARRY_TURN_SPEED = 20     # deg/s: carrying the rag up, aside and folding there
CARRY_TURN_Z = 0.27       # the raised arm turns aside with its jaw tips this high, before folding
LEFT_BEHIND_M = 0.12      # after a pick, a rag seen this close to the reach spot was not picked up
MAX_UNCERTAIN_CHECKS = 2
CLEAR_CHECKS = 2          # consecutive batches, each with independent evidence from the image
# Grayscale standard deviations for the textured towel and smooth test floor.
MIN_RAG_CONTRAST = 15.0
MAX_FLOOR_CONTRAST = 10.0

# the spill
SPILL_CONFIRM_M = 0.15    # a spill seen somewhere new counts once seen again within this distance...
SPILL_CONFIRM_S = 20.0    # ...and this many seconds
SPILL_FRESH_S = 15.0      # at the first go-ahead, the last sighting counts if this recent (and the robot not moved)
SPILL_JUMP_M = 0.40       # after the pick, a spill seen this far from where it is remembered is something else
SPILL_CLOSE_M = 0.40      # lined up with the spill this close (and seen), the last move goes by odometry
SPILL_TOL_FWD_M = 0.03    # at the spill: its centre this close to the reach spot (forward)...
SPILL_TOL_LEFT_M = 0.03   # ...and sideways
SPILL_MAX_TURN_DEG = 60   # turning back toward the remembered spill: at most this much per step
SPILL_ARM_M = 0.60        # this close to the spill (and at most SPILL_ARM_LEFT_M to the side) the robot no longer
SPILL_ARM_LEFT_M = 0.15   # turns: it drives straight until the spill is as far from the arm's pan axis as the
                          # reach spot, and the arm's base turns to it
START_SPILL_LOOKS = 4     # at the start, look this many times for the spill before going for the rag

# wiping
WIPE_CLOSER_M = 0.04      # the held rag comes down this much nearer the robot than the jaw tips (it hangs back toward
                          # the camera: on 2026-12-09 it landed on the spill's near edge), so the robot stops this
                          # much closer to the spill (--wipe-closer, in cm)
WIPE_Z = 0.02            # the rag is pressed down with the jaw tips where they closed on it in the pick; this
                          # high if the pick wasn't part of this run (--holding)
WIPE_HALF_DEG = 18.0      # each wipe sweeps the pan from this far one side of the spill to as far the other side
                          # (about 11 cm either side at the reach spot, 35 cm from the pan axis)
WIPES = 4
WIPE_SPEED = 25           # deg/s
RETURN_TOL_M = 0.015      # allowable odometry error at the calibrated rag landing point


class MeasureAgain(Exception):
    """The user pressed r while the arm was folded: look again before the next step."""


class RagFrame(NamedTuple):
    seq: int
    found: dict | None
    contrast: float | None


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def folded(angles):
    """The arm is folded at rest (lift and elbow tucked in)."""
    return angles is not None and angles[1] < -85 and angles[2] > 80


def describe(rel):
    return f"{rel[0] * 100:.0f} cm ahead, {rel[1] * 100:+.0f} cm left"


class Picker:
    def __init__(self, args, setup, floor, camera):
        self.args, self.setup, self.floor, self.camera = args, setup, floor, camera
        self.arm = Arm(args.robot, lambda: self.stop_requested, log)
        self.wheels = Wheels(args.drive, lambda: self.stop_requested)
        self.path = ArmPath(setup)
        self.spot = np.array(setup["spot"]["ground_m"], float)     # the floor spot the arm reaches [forward, left]
        # the arm's pan axis is this far behind the camera; the reach spot is self.reach from it
        self.pan_back = -float(setup["touch_deg"]["pan_axis_fwd_m"])
        self.reach = float(np.hypot(self.spot[0] + self.pan_back, self.spot[1]))
        # where the held rag comes down when the jaw tips go to the reach spot: nearer the robot
        self.rag_spot = self.spot - [args.wipe_closer / 100, 0.0]
        self.rag_reach = float(np.hypot(self.rag_spot[0] + self.pan_back, self.rag_spot[1]))

        # the user
        self.auto = args.auto                   # don't wait for SPACE
        self.go = threading.Event()             # SPACE pressed
        self.stop_requested = False             # q pressed
        self.measure_again = False              # r pressed
        self.next_step, self.state = None, "starting"
        self.phase = "start"                    # the part of the demo, for the recording

        # the robot, asked every 0.3 s (that also keeps tag_follow.py from holding the arm during moves)
        self.arm_status, self.drive_status = {}, {}

        # the rag
        self.results = deque(maxlen=50)         # RagFrame samples from the main thread
        self.lock = threading.Lock()
        self.measured = None                    # the last measurement
        self.measuring = False
        # SAM can follow a previous sighting or the known release point through measured wheel steps.
        self.rag_guess = self.spot + [0.03, 0.0]
        self.rag_seen = False
        self.sam_point_px = None                # SAM's last point, for the window
        self.rag_height = None                  # (the rag's height above the floor, only a lower bound?)
        self.holding = args.holding             # the rag is in the gripper
        self.closed_at = None                   # lift, elbow, wrist where the gripper closed on the rag
        self.rag_origin_odom = None             # first grasp point, fixed before the first reach

        # the spill
        self.spill_enabled = False              # set by demo.py when loaded, cleared after wiping
        self.spill_check = None                 # the latest check: (time, the spill or None, all candidates)
        self.spill_check_wanted = False         # asks the main thread for a check on the next picture
        self.spill_checked_time = 0.0           # time of the last check made with the robot still
        self.spill_check_count = 0
        self.spill_seen_time = 0.0              # ...and of the last one that saw the spill and remembered it
        self.spill_last_sighting = None         # (odometry x, y; time; odometry then)
        # where the spill's centre is, in odometry coordinates: from sightings with the wheels still and the arm
        # folded, so it stays known while the robot turns away from it
        self.spill_odom = np.array(args.spill_at, float) if args.spill_at else None
        self.spill_fixed = False                # fixed at the first go-ahead; refined again once the rag is held

        self.recorder = None                    # set by demo.py
        self.view = (None, None, None)          # the latest (rag, where it lies, window picture), from the main thread
        threading.Thread(target=self._ask_status_forever, daemon=True).start()

    def _ask_status_forever(self):
        while True:
            for name, url in (("arm_status", self.args.robot.rstrip("/") + "/status"),
                              ("drive_status", self.args.drive.rstrip("/") + "/status")):
                try:
                    setattr(self, name, get_json(url, 1.0))
                except Exception as e:
                    setattr(self, name, {"error": str(e)})
            time.sleep(0.3)

    # ---- the user

    def check_stop(self):
        if self.stop_requested:
            raise Stopped()

    def confirm(self, what, can_measure_again=False):
        """Show the next step and wait for SPACE (in automatic mode, go on at once). can_measure_again: the arm is
        folded, so r (measure again) may cancel this step."""
        self.check_stop()
        self.measure_again = False
        if not self.auto:
            self.next_step = what
            self.go.clear()
            while not self.go.wait(0.1):
                self.check_stop()
                if self.measure_again and can_measure_again:
                    self.next_step = None
                    raise MeasureAgain()
            self.next_step = None
        self.state = what
        self.fix_spill()

    # ---- recording

    def labels(self, rag=None, found=None):
        """What the picker knows right now, for the recording (see demo_runs/README.md)."""
        out = {"state": self.state, "next_step": self.next_step, "auto": self.auto, "holding_rag": self.holding,
               "odom": self.drive_status.get("odom"), "battery_v": self.drive_status.get("battery_v"),
               "arm_deg": self.arm_status.get("q_deg"), "arm_reaches_m": self.spot,
               "frames": "floor coordinates in metres: [forward, left] of the point on the floor under the camera"}
        if rag is not None:
            detectors = {"yolo": "YOLOE (text prompt)",
                         "sam_weak": "SAM 2.1, point inside YOLOE's weak outline",
                         "sam_pred": "SAM 2.1, point predicted from the last measurement and the moves since"}
            out["rag"] = {"detector": detectors.get(rag.get("src", "yolo"), rag.get("src")),
                          "name": rag["name"], "score": rag["score"], "box_px": rag.get("box"),
                          "outline_px": outline_json(rag.get("outline"))}
        if found is not None:
            out["rag_floor"] = {"grasp_m": found.get("grasp"), "near_edge_fwd_m": found.get("edge_fwd"),
                                "top_height_m": found.get("top_z"), "top_cut_by_picture": found.get("top_cut"),
                                "near_edge_below_picture": found.get("hidden")}
        m = self.measured
        if m and m.get("seen"):
            out["rag_measured"] = {"grasp_m": m["grasp"], "near_edge_fwd_m": m["edge_fwd"],
                                   "top_height_m": m.get("top_z"), "frames_found": m["found"], "frames": m["frames"]}
        if self.spill_check is not None:
            t, spill, candidates = self.spill_check
            check = {"age_s": time.time() - t, "found": spill is not None,
                     "detector": "Grounding DINO 'a puddle.' + SAM 2.1",
                     "candidates": [{"score": c["score"], "box_px": c["box"], "ok": c["ok"], "why_not": c["why"]}
                                    for c in candidates]}
            if spill is not None:
                check.update(score=spill["score"], box_px=spill["box"], outline_px=outline_json(spill["outline"]),
                             centre_m=spill["centre_m"], area_m2=spill["area_m2"])
            out["spill_check"] = check
        if self.rag_origin_odom is not None:
            out["rag_origin_odom_m"] = self.rag_origin_odom
        if self.spill_odom is not None:
            out["spill_remembered_odom_m"] = self.spill_odom
            odom = self.drive_status.get("odom")
            if odom:
                out["spill_remembered_now_m"] = odom_to_camera(odom, self.spill_odom)
        return out

    def record(self, kind, ok=None, outcome=""):
        """Record the latest picture and labels: a step of the current phase and how it went."""
        if self.recorder is not None:
            rag, found, window = self.view
            self.recorder.save(kind, self.camera.latest()[0], window, self.labels(rag, found), self.phase, ok, outcome)

    # ---- moving

    def move_arm(self, angles, speed):
        return self.arm.move(angles, speed, now=self.arm_status.get("q_deg"))

    def move_path(self, poses, speed, reached=None):
        """Follow a reach, lift, turn, fold or wipe with one gripper target throughout."""
        if not poses:
            return
        status = self.arm_status
        if "path_id" in status and status.get("q_deg") is not None:
            self.arm.move_path(poses, speed, status["q_deg"], reached)
        else:  # older tag_follow servers only accept a single pose at a time
            for i, pose in enumerate(poses, 1):
                self.move_arm(pose, speed)
                if reached is not None:
                    reached(i)

    def stationary_odom(self):
        """Read the base directly. The background poll can still describe the previous wheel step."""
        self.check_stop()
        status = self.wheels.status()
        odom, age = status.get("odom"), status.get("odom_age_s")
        if (status.get("moving") or not isinstance(age, (float, int)) or not 0 <= age <= MAX_ODOM_AGE_S
                or not isinstance(odom, dict)
                or not all(isinstance(odom.get(k), (float, int)) and math.isfinite(odom[k])
                           for k in ("x", "y", "yaw_deg"))):
            raise Failed("rag return requires fresh odometry with the wheels stopped")
        return odom

    def remember_rag_origin(self, grasp):
        """Freeze the last visible grasp point before the first pick, even if that pick moves the rag."""
        if not self.spill_enabled or self.rag_origin_odom is not None:
            return
        if not np.isfinite(grasp).all():
            raise Failed("invalid rag position")
        self.rag_origin_odom = camera_to_odom(self.stationary_odom(), grasp)
        self.record("rag_origin", True, f"original grasp point in odometry (m): {self.rag_origin_odom}")

    def drive_step(self, kind, amount):
        """Drive ("move", metres) or turn ("turn", degrees, + left), record it, and move SAM's guess along."""
        last = self.wheels.step(kind, amount)
        unit = "m" if kind == "move" else "deg"
        self.record(f"drive_{kind}", last["result"] == "done",
                    f"asked {amount:+.3f} {unit}, did {last['done']:+.3f} ({last['result']})")
        if last["result"] != "done":
            raise Failed(f"drive step: {last['result']}")
        self.move_rag_guess(kind, last["done"])
        return last

    def move_rag_guess(self, kind, done):
        """Move SAM's point the way the rag moved in front of the camera (done: metres driven or degrees turned)."""
        g = self.rag_guess
        if kind == "move":
            self.rag_guess = np.array([g[0] - done, g[1]])
        else:                                   # the robot turns about its wheels' axis, behind the camera; turning
            a, c = math.radians(done), CAMERA_AHEAD_M         # left (+) swings what is ahead to the right
            x, y = g[0] + c, g[1]
            self.rag_guess = np.array([x * math.cos(a) + y * math.sin(a) - c, -x * math.sin(a) + y * math.cos(a)])

    def turn_toward(self, point):
        """Degrees to turn (+ left) so that `point` [forward, left] comes onto the line ahead that runs through the
        reach spot. The robot turns about its wheels' axis, CAMERA_AHEAD_M behind the camera."""
        x, y = point[0] + CAMERA_AHEAD_M, point[1]
        r, bearing = math.hypot(x, y), math.atan2(y, x)
        return math.degrees(bearing - math.asin(float(np.clip(self.spot[1] / max(r, 1e-6), -1, 1))))

    # ---- measuring the rag

    def note_rag(self, seq, picture, found):
        """Count each usable camera exposure once, even if the Pi serves the same JPEG twice."""
        if not seq or picture is None or camera_covered(picture):
            return
        # Pair the detector result with pixels from that exact exposure, never camera.latest().
        contrast = pickup_contrast(picture, self.setup["spot"]["pixel"])
        with self.lock:
            if not self.results or seq > self.results[-1].seq:
                self.results.append(RagFrame(seq, found, contrast))

    def _rag_frames(self, count=MEASURE_FRAMES):
        """Only use frames captured after the robot settled, including frames with no detection."""
        time.sleep(0.6)
        # Enable the full detector before taking the sequence cutoff. Otherwise a
        # frame on which SAM was skipped between measurements could look clear.
        self.measuring = True
        try:
            first = self.camera.latest()[1].get("seq", 0)
            with self.lock:
                if self.results:
                    first = max(first, self.results[-1].seq)
                self.results.clear()
            got = []
            deadline = time.monotonic() + MEASURE_TIMEOUT_S
            while time.monotonic() < deadline:
                self.check_stop()
                with self.lock:
                    got = [frame for frame in self.results if frame.seq > first]
                if len(got) >= count:
                    break
                time.sleep(0.05)
        finally:
            self.measuring = False
        return got[:count]

    def measure(self):
        """Estimate the grasp point from fresh frames while approaching the rag."""
        got = [frame.found for frame in self._rag_frames()]
        if len(got) < MEASURE_MIN:
            # No camera feed must not trigger the automatic backup used for a lost rag.
            self.measured = None
            raise Failed(f"only {len(got)} usable camera frames during approach")
        return self._estimate_rag(got)

    def _estimate_rag(self, got):
        """Update the grasp point and the next SAM prompt from a stationary measurement."""
        ok = [f for f in got if f is not None and f.get("grasp") is not None]
        if any(f["src"] != "sam_pred" for f in ok):
            self.rag_seen = True                # seen for real: SAM may now follow it from predictions
        hidden = sum(f is not None and f.get("hidden") for f in got) > len(got) / 2
        if len(ok) < MEASURE_MIN:
            self.measured = None
            return {"seen": False, "hidden": hidden, "frames": len(got)}
        grasp = np.median([f["grasp"] for f in ok], axis=0)
        m = {"seen": True, "hidden": hidden, "grasp": grasp, "edge_fwd": float(np.median([f["edge_fwd"] for f in ok])),
             "frames": len(got), "found": len(ok), "spread_cm": float(np.ptp([f["grasp"][0] for f in ok]) * 100)}
        tops = [(f["top_z"], f["top_cut"]) for f in ok if f.get("top_z") is not None]
        if tops:
            m["top_z"] = float(np.median([z for z, _ in tops]))
            m["top_cut"] = sum(c for _, c in tops) > len(tops) / 2
            if not m["top_cut"]:
                self.rag_height = (m["top_z"], False)      # seen whole: the latest such measurement counts
            elif self.rag_height is None or self.rag_height[1]:
                self.rag_height = (max(m["top_z"], self.rag_height[0] if self.rag_height else 0.0), True)
        self.measured = m
        self.rag_guess = np.array([m["edge_fwd"] + GUESS_DEPTH_M, grasp[1]])
        return m

    # ---- remembering the spill

    def note_spill(self, spill, odom_before, t):
        """Called by the main thread after each spill check: remember where the spill lies (odometry coordinates)
        if the wheels were still during the check and the arm folded (nothing of it in the picture)."""
        odom_after, angles = self.drive_status.get("odom"), self.arm_status.get("q_deg")
        still = (odom_before is not None and odom_after is not None and not self.drive_status.get("moving")
                 and math.hypot(odom_after["x"] - odom_before["x"], odom_after["y"] - odom_before["y"]) < 0.005
                 and abs(odom_after["yaw_deg"] - odom_before["yaw_deg"]) < 1.0)
        if not (still and folded(angles)):
            return
        if spill is not None and self.spill_fixed and not self.holding:
            pass                                # fixed at the first go-ahead, until the rag is held
        elif spill is not None:
            where = camera_to_odom(odom_before, spill["centre_m"])
            jump = None if self.spill_odom is None else float(np.hypot(*(where - self.spill_odom)))
            # a spill seen once somewhere new must be seen there again before it counts (a hand passing in front
            # of the camera was once taken for a spill)
            previous, self.spill_last_sighting = self.spill_last_sighting, (where, t, odom_before)
            again = (previous is not None and t - previous[1] < SPILL_CONFIRM_S
                     and float(np.hypot(*(where - previous[0]))) < SPILL_CONFIRM_M)
            if not again and (jump is None or jump > SPILL_CONFIRM_M):
                log(f"spill seen once at odometry ({where[0]:.2f}, {where[1]:.2f}): it counts when seen there again")
            elif jump is not None and jump > SPILL_JUMP_M and self.holding:
                log(f"spill seen at odometry ({where[0]:.2f}, {where[1]:.2f}), {jump * 100:.0f} cm from where it was "
                    f"remembered ({self.spill_odom[0]:.2f}, {self.spill_odom[1]:.2f}): ignored")
            else:
                if jump is None or jump > 0.05:
                    log(f"spill remembered at odometry ({where[0]:.2f}, {where[1]:.2f})")
                self.spill_odom, self.spill_seen_time = where, t
        self.spill_checked_time = t
        self.spill_check_count += 1

    def fix_spill(self, final=False):
        """At the first go-ahead (SPACE or a) the spill is where it was last seen before it. It isn't moved on the
        way to the rag (sightings while turning and driving put it in the wrong place); once the rag is held, new
        sightings refine it again for the last few centimetres.
        final=False: if there is no recent sighting from where the robot stands, forget the old one (run() then
        looks again and calls this with final=True)."""
        if self.spill_fixed or not self.spill_enabled or self.holding:
            return
        odom, last = self.drive_status.get("odom"), self.spill_last_sighting
        if self.args.spill_at:
            pass                                # given on the command line
        elif (last is not None and odom is not None and time.time() - last[1] < SPILL_FRESH_S
              and math.hypot(odom["x"] - last[2]["x"], odom["y"] - last[2]["y"]) < 0.03
              and abs((odom["yaw_deg"] - last[2]["yaw_deg"] + 180) % 360 - 180) < 3.0):
            self.spill_odom, self.spill_seen_time = last[0], last[1]
        elif not final:
            log("no recent spill sighting from where the robot stands: looking for it now")
            self.spill_odom = None
            return
        self.spill_fixed = True
        if self.spill_odom is None or odom is None:
            log("spill fixed at the first go-ahead: none seen yet (it will be looked for after the pick)")
            self.record("spill_fixed", False, "no spill seen before the first go-ahead: looked for after the pick")
            return
        rel = odom_to_camera(odom, self.spill_odom)
        log(f"spill fixed at the first go-ahead: odometry ({self.spill_odom[0]:.2f}, {self.spill_odom[1]:.2f}), "
            f"{rel[0] * 100:.0f} cm ahead, {rel[1] * 100:+.0f} cm left")
        self.record("spill_fixed", True, f"spill position fixed (last sighting before the go-ahead): {describe(rel)}")

    def where_is_spill(self):
        """(the spill's centre [forward, left] now, seen now?): after a fresh check by the camera (the robot is
        still), or else where it is remembered, moved along with the odometry since."""
        time.sleep(0.6)
        t = time.time()
        self.spill_check_wanted = True
        while self.spill_checked_time <= t and time.time() - t < 20:
            self.check_stop()
            time.sleep(0.05)
        odom = self.drive_status.get("odom")
        if self.spill_odom is None or odom is None:
            return None, False
        return odom_to_camera(odom, self.spill_odom), self.spill_seen_time > t

    # ---- the whole job

    def run(self):
        try:
            self.state = "waiting for the first detections"
            t0 = time.time()
            while len(self.results) < 10:                  # camera pictures coming in and YOLOE warmed up
                self.check_stop()
                if time.time() - t0 > 60:
                    raise Failed("no camera frames from the robot")
                time.sleep(0.2)
            self.state = "checking the robot"
            if "error" in self.arm_status:
                raise Failed(f"tag_follow.py not answering: {self.arm_status['error']}")
            if "error" in self.drive_status or self.drive_status.get("odom_age_s") is None:
                raise Failed("drive server not running or no odometry (run drive_start.sh on the robot)")
            if not folded(self.arm_status.get("q_deg")):
                raise Failed("fold the arm to rest first ('Go to rest' on the robot's page)")
            # the user places the robot now, watching the window: nothing is measured or moved before this key
            self.confirm("place the robot so it sees the rag and the spill, then SPACE starts (a: no more asking)")
            if self.spill_enabled and self.spill_odom is None:
                self.look_for_spill_at_start()
            self.fix_spill(final=True)
            if not self.holding and not self.get_rag():
                return
            if not self.spill_enabled:
                self.state = (f"DONE: holding the rag, arm folded and turned {self.args.carry_pan:+.0f} deg aside "
                              "(torque on). 'Go to rest' on the robot's page lets go.")
                return
            self.phase = "go to the spill"
            rel = self.go_to_spill()
            self.phase = "wipe the spill"
            self.wipe(rel)
            self.spill_enabled = False
            if self.rag_origin_odom is not None:
                self.phase = "find the rag after wiping"
                dropped_at = camera_to_odom(self.stationary_odom(), rel)
                # The released cloth can fill the image. Give SAM a new point to look at,
                # but measure a fresh outline before reaching and discard the old fold height.
                self.measured = self.rag_height = self.closed_at = self.sam_point_px = None
                self.rag_guess = np.array(rel, float)
                self.rag_seen = True
                if not self.get_rag(dropped_at):
                    return
                self.phase = "return the rag"
                target = self.go_to_rag_origin()
                self.phase = "place the rag at its origin"
                self.place_rag(target, wipe=False)
                result = "released the rag at the estimated original position"
            else:
                result = "dropped the rag there"
            self.phase = "done"
            self.state = f"DONE: wiped the spill {WIPES} times, {result}, arm at rest"
            self.record("done", True, self.state)
        except Stopped:
            self.state = "STOPPED (q). Wheels stopped; the arm holds where it is."
            self.record("stopped", False, self.state)
        except Failed as e:
            self.state = f"STOPPED: {e}"
            self.record("stopped", False, str(e))
        except Exception as e:
            self.state = f"STOPPED (error): {e!r}"
            self.record("stopped", False, f"error: {e!r}")
        finally:
            self.next_step = None
            try:
                self.wheels.stop(1.0)
            except Exception:
                pass

    def look_for_spill_at_start(self):
        """No recent sighting at the first key: look a few more times (one check can miss: the coke scored 0.34-0.47,
        just over the 0.32 needed). The first check is slow while the GPU warms up."""
        self.state = "looking for the spill from the start (both rag and spill should be in view)"
        t0, n0 = time.time(), self.spill_check_count
        while (self.spill_odom is None and self.spill_check_count - n0 < START_SPILL_LOOKS
               and time.time() - t0 < 180):
            self.check_stop()
            time.sleep(0.2)
        if self.spill_odom is None:
            log("no spill seen from the start pose: it will be looked for again after the pick")
        rel = (odom_to_camera(self.drive_status["odom"], self.spill_odom) if self.spill_odom is not None else None)
        self.record("start_spill_look", self.spill_odom is not None,
                    "no spill seen" if rel is None else f"spill remembered: {describe(rel)}")

    # ---- 1. approach the rag

    def get_rag(self, dropped_at=None):
        """Both pickups need fresh measurements, their own retry count and the same clearance check."""
        attempt = 1
        while attempt <= 3:
            self.phase = "approach the rag" if dropped_at is None else "find the rag after wiping"
            m = self.approach(dropped_at)
            self.phase = f"pick the rag (try {attempt})" if dropped_at is None else f"pick after wiping (try {attempt})"
            try:
                self.holding = self.pick(m, attempt)
            except MeasureAgain:
                continue
            if self.holding:
                return True
            if attempt < 3:
                self.confirm("missed. Measure again and retry")
            attempt += 1
        self.state = "gave up after 3 tries" if dropped_at is None else "gave up after 3 post-wipe pickup attempts"
        self.record("gave_up", False, self.state)
        return False

    def approach(self, dropped_at=None):
        """Turn and drive until the rag's grasp point is on the reach spot. Returns the last measurement."""
        steps, misses, seen_once = 0, 0, False
        while steps < 20:
            self.state = "measuring"
            m = self.measure()
            if m["seen"]:
                outcome = (f"rag seen in {m['found']}/{m['frames']} frames: grasp point {m['grasp'][0] * 100:.0f} cm "
                           f"ahead, {m['grasp'][1] * 100:+.0f} cm left, near edge {m['edge_fwd'] * 100:.0f} cm"
                           + (f", top {m['top_z'] * 100:.0f} cm" if m.get("top_z") else ""))
            else:
                outcome = f"rag not found ({m['frames']} frames looked at)"
            self.record("rag_measure", bool(m["seen"]), outcome)
            try:
                if dropped_at is not None:
                    expected = odom_to_camera(self.stationary_odom(), dropped_at)
                    if m["hidden"]:
                        # On release the near edge can be below the camera. Allow a short retreat,
                        # even when the clipped outline gives no usable grasp point yet.
                        if expected[0] > self.spot[0] + 0.04:
                            raise Failed("rag still clipped after backing away from the spill")
                        self.confirm("rag below the picture after wiping: back up 8 cm", can_measure_again=True)
                        self.drive_step("move", -0.08)
                        steps += 1
                        continue
                    if m["seen"] and not math.dist(m["grasp"], expected) <= LEFT_BEHIND_M:
                        raise Failed("detected rag too far from the release point")
                if not m["seen"]:
                    misses += 1
                    if misses < 3:
                        continue                             # look again before doing anything
                    if dropped_at is not None:
                        raise Failed("rag not found after wiping")
                    misses = 0
                    if not seen_once:                        # never seen: wait for the user to put it in view
                        self.confirm("no rag in view: put the rag (and the spill) in front of the robot, then SPACE "
                                     "looks again", can_measure_again=True)
                        continue
                    steps += 1
                    self.confirm("rag lost: back up 10 cm", can_measure_again=True)
                    self.drive_step("move", -0.10)
                    continue
                misses, seen_once = 0, True
                steps += 1
                if m["hidden"]:
                    self.confirm("rag's near edge is below the picture: back up 8 cm", can_measure_again=True)
                    self.drive_step("move", -0.08)
                    continue
                grasp = m["grasp"]
                off_fwd, off_left = grasp[0] - self.spot[0], grasp[1] - self.spot[1]
                turn = float(np.clip(self.turn_toward(grasp), -MAX_TURN_DEG, MAX_TURN_DEG))
                if abs(off_left) >= TOL_LEFT_M and abs(turn) >= 1.0:
                    self.confirm(f"turn {'left' if turn > 0 else 'right'} {abs(turn):.0f} deg "
                                 f"(grasp point {off_left * 100:+.1f} cm sideways)", can_measure_again=True)
                    self.drive_step("turn", turn)
                    continue
                if abs(off_fwd) < TOL_FWD_M:
                    self.remember_rag_origin(grasp)
                    return m
                if m["edge_fwd"] - off_fwd < EDGE_SEEN_M:    # lined up, the near edge would be below the picture
                    if m["edge_fwd"] <= EDGE_SEEN_M + 0.04:  # measured as close as it can be: finish by odometry
                        self.confirm(f"last move: forward {off_fwd * 100:.1f} cm by wheel odometry (the rag's near "
                                     "edge goes out of view)", can_measure_again=True)
                        self.remember_rag_origin(grasp)       # grasp belongs to the pre-move camera frame
                        self.drive_step("move", float(np.clip(off_fwd, -MAX_STEP_M, MAX_STEP_M)))
                        return {**m, "blind_m": off_fwd}
                    step = m["edge_fwd"] - (EDGE_SEEN_M + 0.02)   # get close with the edge still in view, measure again
                    step *= 0.7 if grasp[0] > FAR_M else 1.0
                else:
                    step = off_fwd * (0.7 if grasp[0] > FAR_M else 1.0)
                step = float(np.clip(step, -MAX_STEP_M, MAX_STEP_M))
                self.confirm(f"drive {'forward' if step > 0 else 'back'} {abs(step) * 100:.0f} cm "
                             f"(grasp point {grasp[0] * 100:.0f} cm ahead, arm reaches {self.spot[0] * 100:.0f})",
                             can_measure_again=True)
                self.drive_step("move", step)
            except MeasureAgain:
                continue
        raise Failed("did not line up in 20 steps")

    # ---- 2. pick it up

    def _pickup_reference(self):
        """Sample the cloth after the final wheel step, before the arm enters the image."""
        self.state = "checking the pickup view before reaching"
        frames = self._rag_frames(MEASURE_MIN)
        self.check_stop()
        contrast = [f.contrast for f in frames if f.contrast is not None]
        if len(contrast) < MEASURE_MIN or min(contrast) < MIN_RAG_CONTRAST:
            raise Failed("unreliable pickup reference. Check the camera, lighting and rag")
        return float(np.median(contrast))

    def pick(self, m, attempt):
        """Reach down, close the jaws, lift and fold aside. Return the camera's pickup check."""
        S = self.setup
        closed, opened = S["gripper_deg"]["closed"], S["gripper_deg"]["open"]
        squeeze = closed - GRIP_SQUEEZE_DEG
        touch = S["touch_deg"]["pose"]
        off_left = float(m["grasp"][1] - self.spot[1])
        pan = float(np.clip(touch[0] + S["touch_deg"]["pan_per_m_left"] * off_left, -40, 40))
        roll = touch[4]
        # open above the rag's top, close partway down it (between its top and the floor)
        top, cut = self.rag_height if self.rag_height else (TOP_DEFAULT_M, True)
        top = float(np.clip(top, 0.03, 0.15))
        fraction = self.args.grip_fractions[min(attempt, len(self.args.grip_fractions)) - 1]
        z_open, z_grip = top + OPEN_ABOVE_M, max(GRIP_MIN_M, fraction * top)
        i_open, at_open = self.path.at_height(z_open)
        i_grip, at_grip = self.path.at_height(z_grip)
        out = self.path.points[:i_open + 1] + [at_open]                   # from rest to above the rag
        down = self.path.points[i_open + 1:i_grip + 1] + [at_grip]        # straight down into it
        log(f"pick: rag top {top * 100:.1f} cm{' (at least: never seen whole)' if cut else ''}; open at "
            f"{z_open * 100:.1f} cm {np.round(at_open, 1).tolist()}, close at {z_grip * 100:.1f} cm "
            f"{np.round(at_grip, 1).tolist()}")

        def pose(lift_elbow_wrist, gripper):
            return [pan, *[float(v) for v in lift_elbow_wrist], roll, gripper]

        self.confirm(f"try {attempt}: unfold the arm over the rag (pan {pan:+.0f} deg, open {z_open * 100:.0f} cm "
                     f"up: rag {'at least ' if cut else ''}{top * 100:.0f} cm tall)", can_measure_again=True)
        reference = self._pickup_reference()
        angles = self.arm_status.get("q_deg")
        if angles is not None and abs(angles[0] - pan) > 5:      # still turned aside after an earlier try
            self.state = "turning the folded arm to the front"
            self.move_path([[pan, *S["rest_deg"][1:5], closed]], CARRY_TURN_SPEED)
        self.move_path([pose(p, closed) for p in out], ARM_SPEED)
        self.state = "opening the gripper"
        self.move_arm(pose(at_open, opened), 40)
        self.record_arm(f"try{attempt}_1_open", f"gripper open {z_open * 100:.0f} cm above the floor, over the rag")

        self.confirm(f"lower the open gripper straight down to {z_grip * 100:.0f} cm ({fraction:.0%} of the rag's "
                     "height)")
        touched = False
        for p in down:
            lag = self.arm.lower(pose(p, opened), LOWER_SPEED)
            if lag is not None:
                self.state = f"gripper met the rag (joints {lag:.0f} deg behind): closing there"
                touched = True
                break
        time.sleep(0.5)
        self.record_arm(f"try{attempt}_3_bottom", "the rag pushed back: stopped on it" if touched else
                        f"down to {z_grip * 100:.0f} cm above the floor")

        self.confirm("close the gripper" + (" (it was pushed back early: stopped there)" if touched else
                                            f" ({z_grip * 100:.0f} cm above the floor)"))
        here = self.arm.status()["cmd_deg"]
        self.closed_at = [float(v) for v in here[1:4]]           # the wipe presses the rag down to here
        self.move_arm([*here[:5], squeeze], 40)
        time.sleep(1.0)
        status = self.arm.status()
        grip = status["q_deg"][5]
        self.record_arm(f"try{attempt}_4_closed", f"gripper closed at {grip:.0f} deg (squeezing), jaw tips "
                        f"{self.path.tip_height(self.closed_at) * 100:.1f} cm above the floor")
        log(f"closed at joints {status['q_deg']}: gripper {grip:.1f} deg (closed is {closed}; a squeezed towel reads "
            "about the same as nothing)")

        self.state = f"gripper closed ({grip:.0f} deg): lifting straight up"
        self.move_path([pose(p, squeeze) for p in [*reversed(down[:-1]), at_open]], 15)
        self.record_arm(f"try{attempt}_5_lifted", "lifted straight up")
        # Turn aside while the arm is still raised over the spot, and only then fold: folding first swung the
        # hanging towel back over the camera, where it caught and was pulled out of the gripper. Folded and
        # turned aside, the rag hangs beside the robot (the wheels allow any pan while the arm is folded).
        carry = self.args.carry_pan
        i_turn, at_turn = self.path.at_height(max(CARRY_TURN_Z, z_open))
        self.state = "lifting the rag high above the spot"
        lift = [*self.path.points[i_open:i_turn:-1], at_turn]
        self.move_path([pose(p, squeeze) for p in lift], CARRY_TURN_SPEED)
        self.state = f"turning the raised arm {carry:+.0f} deg aside, then folding it there"
        self.move_path([[carry, *at_turn, roll, squeeze]], CARRY_TURN_SPEED)
        fold = [[carry, *p, roll, squeeze] for p in self.path.points[i_turn::-1]]
        self.move_path([*fold, [carry, *S["rest_deg"][1:5], squeeze]], CARRY_TURN_SPEED)
        self.record_arm(f"try{attempt}_6_aside", f"arm folded and turned {carry:+.0f} deg aside")

        time.sleep(0.5)
        return self.check_pickup(reference)

    def check_pickup(self, reference):
        """Return True for a clear spot, False for a miss. An unknown result must not start either motion."""
        self.measured = None
        clear = uncertain = 0
        # A dark fold and its shadow should disappear together. The absolute limit also
        # rejects a towel pushed to one side that still leaves contrast in the patch.
        floor_limit = min(MAX_FLOOR_CONTRAST, reference / 2)
        while uncertain < MAX_UNCERTAIN_CHECKS:
            self.state = f"checking the pickup spot ({clear}/{CLEAR_CHECKS} clear, {uncertain} uncertain)"
            samples = self._rag_frames()
            self.check_stop()
            frames = [f.found for f in samples]
            smooth = sum(f.contrast is not None and f.contrast <= floor_limit for f in samples)
            detected = [f for f in frames if f is not None]
            located = [f for f in detected if f["grasp"] is not None]
            near = sum(math.dist(f["grasp"], self.spot) < LEFT_BEHIND_M for f in located)
            clipped = sum(f["hidden"] for f in detected)
            evidence = (f"{len(frames)}/{MEASURE_FRAMES} frames, {len(detected)} detections, "
                        f"{near} near, {clipped} clipped, {smooth} floor-like, "
                        f"contrast limit {floor_limit:.1f} from {reference:.1f}")

            if len(frames) == MEASURE_FRAMES and all(f.contrast is not None for f in samples):
                if not detected and smooth == MEASURE_FRAMES:
                    clear += 1
                    if clear < CLEAR_CHECKS:
                        self.record("pick_confirm", None, f"confirming clear spot ({evidence})")
                        continue
                    self.state = "pickup spot looks clear"
                    self.record("pick_result", True, f"{self.state} ({evidence})")
                    return True
                # Count actual sightings near the spot. Two clusters far to either side
                # can have a median at the spot even if no frame puts the rag there.
                at_spot = near >= MEASURE_MIN and near > len(detected) / 2
                edge_hidden = len(located) >= MEASURE_MIN and clipped > len(frames) / 2
                # A detection over a smooth, empty-looking patch is contradictory.
                # Do not reach again while the gripper could still be holding the rag.
                if smooth == 0 and (at_spot or edge_hidden):
                    self._estimate_rag(frames)
                    self.state = "missed the rag at the pickup spot"
                    self.record("pick_result", False, f"{self.state} ({evidence})")
                    return False

            clear = 0
            uncertain += 1
            self.state = f"pickup uncertain ({evidence})"
            log(self.state)
            self.record("pick_check", None, self.state)
        raise Failed("pickup uncertain after rechecking the floor. Check the camera and gripper")

    def record_arm(self, name, outcome):
        self.record("arm_" + name, True, outcome)

    # ---- 3. go to the spill

    def go_to_spill(self):
        """Turn back to the remembered spill and drive until its centre is where the held rag comes down (the reach
        spot, less --wipe-closer). Returns where it is then ([forward, left])."""
        for _ in range(25):
            self.state = "looking for the spill"
            rel, seen = self.where_is_spill()
            if rel is None:                              # never seen: wait for it to be put in view
                self.record("spill_look", False, "no spill seen yet")
                try:
                    self.confirm("no spill seen: put the spill in view (it must be seen twice), then SPACE looks "
                                 "again", can_measure_again=True)
                except MeasureAgain:
                    pass
                continue
            self.record("spill_look", seen, f"spill seen {describe(rel)}" if seen else
                        f"spill not in view: going by where it was remembered ({describe(rel)})")
            where = f"spill {'seen' if seen else 'remembered'} {rel[0] * 100:.0f} cm ahead, {rel[1] * 100:+.0f} left"
            try:
                if math.hypot(*rel) < SPILL_ARM_M and abs(rel[1]) <= SPILL_ARM_LEFT_M:
                    # close: straight on only, the arm's pan takes up the sideways offset
                    off_fwd = rel[0] + self.pan_back - math.sqrt(self.rag_reach ** 2 - rel[1] ** 2)
                    if abs(off_fwd) < SPILL_TOL_FWD_M:
                        return rel
                    if (seen or rel[0] <= SPILL_CLOSE_M) and abs(off_fwd) <= MAX_STEP_M:
                        # measured (or as close as it gets) and one step away: finish by odometry
                        self.confirm(f"last move to the spill: {'forward' if off_fwd > 0 else 'back'} "
                                     f"{abs(off_fwd) * 100:.1f} cm, no turning (the arm turns to it; {where})",
                                     can_measure_again=True)
                        self.drive_step("move", float(np.clip(off_fwd, -MAX_STEP_M, MAX_STEP_M)))
                        rel, seen = self.where_is_spill()
                        return rel
                    step = float(np.clip(off_fwd, -MAX_STEP_M, MAX_STEP_M))
                    self.confirm(f"drive {'forward' if step > 0 else 'back'} {abs(step) * 100:.0f} cm toward the "
                                 f"spill, no turning ({where})", can_measure_again=True)
                    self.drive_step("move", step)
                    continue
                off_fwd, off_left = rel[0] - self.rag_spot[0], rel[1] - self.rag_spot[1]
                turn = float(np.clip(self.turn_toward(rel), -SPILL_MAX_TURN_DEG, SPILL_MAX_TURN_DEG))
                if abs(off_left) >= SPILL_TOL_LEFT_M and abs(turn) >= 1.0:
                    self.confirm(f"turn {'left' if turn > 0 else 'right'} {abs(turn):.0f} deg toward the spill "
                                 f"({where})", can_measure_again=True)
                    self.drive_step("turn", turn)
                    continue
                if abs(off_fwd) < SPILL_TOL_FWD_M:
                    return rel
                if seen and rel[0] <= SPILL_CLOSE_M:          # close and measured: finish by odometry
                    self.confirm(f"last move to the spill: {'forward' if off_fwd > 0 else 'back'} "
                                 f"{abs(off_fwd) * 100:.1f} cm by wheel odometry ({where})", can_measure_again=True)
                    self.drive_step("move", float(np.clip(off_fwd, -MAX_STEP_M, MAX_STEP_M)))
                    rel, seen = self.where_is_spill()
                    return rel
                step = float(np.clip(off_fwd * (0.7 if rel[0] > FAR_M else 1.0), -MAX_STEP_M, MAX_STEP_M))
                self.confirm(f"drive {'forward' if step > 0 else 'back'} {abs(step) * 100:.0f} cm toward the spill "
                             f"({where})", can_measure_again=True)
                self.drive_step("move", step)
            except MeasureAgain:
                continue
        raise Failed("did not reach the spill in 25 steps")

    # ---- 4 and 5. wipe and return the rag

    def wipe(self, rel):
        self.place_rag(rel, wipe=True)

    def rag_origin_relative(self):
        if self.rag_origin_odom is None:
            raise Failed("no original rag position recorded")
        return odom_to_camera(self.stationary_odom(), self.rag_origin_odom)

    def go_to_rag_origin(self):
        """Align the held rag with the empty pickup spot, using measured base motion after every step."""
        if not self.holding:
            raise Failed("cannot return without a checked pickup")
        for _ in range(25):
            rel = self.rag_origin_relative()
            if math.dist(rel, self.rag_spot) <= RETURN_TOL_M:
                return rel
            off_fwd, off_left = rel - self.rag_spot
            turn = (self.turn_toward(rel) + 180) % 360 - 180
            try:
                # Even with almost no sideways error the target may be behind the axle.
                if rel[0] + CAMERA_AHEAD_M < -TOL_FWD_M or (abs(off_left) >= 0.01 and abs(turn) >= 1.0):
                    step = float(np.clip(turn, -MAX_TURN_DEG, MAX_TURN_DEG))
                    self.confirm(f"turn {step:+.1f} deg toward the original rag position", can_measure_again=True)
                    self.drive_step("turn", step)
                else:
                    step = float(np.clip(off_fwd, -MAX_STEP_M, MAX_STEP_M))
                    self.confirm(f"move {step * 100:+.1f} cm to return the rag", can_measure_again=True)
                    self.drive_step("move", step)
            except MeasureAgain:
                continue
        raise Failed("did not reach the original rag position in 25 steps")

    def check_return_position(self):
        # A manual confirmation can come long after the base stopped.
        if math.dist(self.rag_origin_relative(), self.rag_spot) > RETURN_TOL_M:
            raise Failed("original rag position no longer in reach")

    def place_rag(self, rel, *, wipe):
        """Lower the rag at its calibrated landing point. Only the spill gets a sweep."""
        S = self.setup
        closed, opened = S["gripper_deg"]["closed"], S["gripper_deg"]["open"]
        squeeze = closed - GRIP_SQUEEZE_DEG
        touch = S["touch_deg"]["pose"]
        roll = touch[4]
        # The arm turns about its axis behind the camera (positive pan is to the right).
        turn_to = (math.atan2(rel[1], rel[0] + self.pan_back)
                   - math.atan2(self.rag_spot[1], self.rag_spot[0] + self.pan_back))
        pan = float(np.clip(touch[0] - math.degrees(turn_to), -40, 40))
        carry = float((self.arm_status.get("q_deg") or [self.args.carry_pan])[0])    # where the arm is turned now
        i_turn, at_turn = self.path.at_height(CARRY_TURN_Z)
        if self.closed_at is not None:                    # the jaw tips as high as where they closed on the rag
            at_wipe = np.array(self.closed_at, float)
            z_wipe, how = self.path.tip_height(at_wipe), "where the gripper closed on the rag"
            i_wipe = self.path.at_height(z_wipe)[0]
        else:
            z_wipe, how = WIPE_Z, "default: the pick wasn't part of this run"
            i_wipe, at_wipe = self.path.at_height(WIPE_Z)
        target = "the spill" if wipe else "the original rag position"
        action = "wipe" if wipe else "return"
        log(f"{action}: {target} {describe(rel)}, pan {pan:+.1f} deg, down to {z_wipe * 100:.1f} cm ({how})")
        self.confirm(f"{action}: raise the rag at the side, turn it over {target} (pan {pan:+.0f} deg), lower it")
        if not wipe:
            self.check_return_position()
        # the reverse of putting it away: up at the side, turn while high, then down (the rag never passes the camera)
        self.state = "raising the rag at the side"
        rise = [*self.path.points[:i_turn + 1], at_turn]
        self.move_path([[carry, *p, roll, squeeze] for p in rise], CARRY_TURN_SPEED)
        self.state = f"turning the raised rag over {target} (pan {pan:+.0f} deg)"
        self.move_path([[pan, *at_turn, roll, squeeze]], CARRY_TURN_SPEED)
        self.state = f"lowering the rag onto {target} (jaw tips {z_wipe * 100:.1f} cm up, as in the pick)"
        descent = [*self.path.points[i_turn + 1:i_wipe + 1], at_wipe]
        self.move_path([[pan, *p, roll, squeeze] for p in descent], LOWER_SPEED)
        time.sleep(0.5)
        self.record_arm(f"{action}_1_down", f"rag lowered onto {target} (pan {pan:+.0f} deg, jaw tips "
                        f"{z_wipe * 100:.1f} cm up: {how})")

        lift_elbow_wrist = [float(v) for v in at_wipe]

        def at_pan(p, gripper=squeeze):
            return [p, *lift_elbow_wrist, roll, gripper]

        if wipe:
            self.state = "wiping: to one side of the spill"
            ends = [pan + (-1 if k % 2 == 0 else 1) * WIPE_HALF_DEG for k in range(WIPES + 1)]

            def reached(i):
                # The first edge sets up the stroke. Returning to center adds no wipe.
                if 2 <= i <= len(ends):
                    self.record(f"wipe_{i - 1}", True,
                                f"sweep {i - 1}/{WIPES}: pan {ends[i - 2]:+.0f} -> {ends[i - 1]:+.0f} deg")
                if i <= WIPES:
                    self.state = f"wiping {i}/{WIPES}"

            self.move_path([at_pan(a) for a in [*ends, pan]], WIPE_SPEED, reached)
            self.record_arm("wipe_2_done", f"{WIPES} wipes done")
            self.phase = "drop the rag after wiping"
            self.confirm(f"{WIPES} wipes done: drop the rag and fold the arm")
        else:
            self.confirm("release the rag at its original position and fold the arm to rest")
            self.check_return_position()
        self.state = "dropping the rag"
        self.move_arm(at_pan(pan, opened), 40)
        self.rag_seen = False
        self.holding = False
        time.sleep(0.8)
        self.record("dropped" if wipe else "rag_returned", True, f"gripper opened over {target}")
        self.state = "lifting the open gripper out of the rag and folding the arm"
        self.move_path([[pan, *p, roll, opened] for p in self.path.points[i_wipe::-1]], ARM_SPEED)
        self.move_path([[0.0, *S["rest_deg"][1:5], closed]], ARM_SPEED)
        if wipe and self.rag_origin_odom is not None:
            self.record_arm("wipe_3_folded", "arm folded for the next pickup")
            return
        self.arm.rest()                                  # tag_follow's rest mode: the torque goes off once there
        self.record_arm(f"{action}_3_rest", "arm at rest, gripper closed, torque off")
