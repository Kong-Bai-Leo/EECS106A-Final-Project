"""The rag-pick and spill-wipe demo. Runs on the laptop; start it with start_picker.sh in the project folder.

The robot is placed so its camera sees a rag and a spill. On SPACE it picks up the rag, drives to the spill,
wipes it 4 times, releases the rag, picks it up again and takes it back to its original floor position.
picker.py has the steps. This file loads the models,
looks at every camera picture and shows the window.

Window keys: SPACE does the next step (shown in yellow), a = automatic from now on, r = measure the rag again
(while the arm is folded), q = stop everything (the wheels stop, the arm holds where it is).

Every run is recorded in demo_runs/<date_time>/ (see demo_runs/README.md).

    python laptop/demo.py [--auto] [--no-spill] [--no-record] [--robot http://<ip>:8080 --drive http://<ip>:8081]
"""
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from floor import REPO, Floor, load_camera
from picker import GRIP_FRACTIONS, WIPE_CLOSER_M, Picker, log
from rag_finder import RagFinder, Yoloe, place_on_floor
from recorder import Recorder, jsonable
from robot_link import CameraFeed, robot_ip
from sam import Sam
from spill_finder import CHECK_EVERY_S, SpillFinder, summary
from window import draw_window

SETUP_FILE = Path(__file__).resolve().parent / "pick_setup.json"
WINDOW = "pick the rag (SPACE next step, r measure again, a automatic, q stop)"


def numbers(text):
    return [float(v) for v in text.split(",")]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=f"http://{robot_ip()}:8080", help="the arm and camera server (tag_follow.py)")
    ap.add_argument("--drive", default=f"http://{robot_ip()}:8081", help="the wheels server (drive_server.py)")
    ap.add_argument("--auto", action="store_true", help="don't wait for SPACE before each step")
    ap.add_argument("--prompt", default="blanket", help='YOLOE\'s prompt for the rag: "blanket" finds the towel near '
                    'and far; "rag" fails close up')
    ap.add_argument("--model", default="yoloe-11l-seg.pt", help="YOLOE's weights (in laptop/models)")
    ap.add_argument("--conf", type=float, default=0.03,
                    help="YOLOE's lowest score; weak detections only tell SAM where to look (the rag scored 0.034 "
                         "at 50 cm)")
    ap.add_argument("--device", default=None, help="cuda:0 or cpu (default: the GPU if there is one)")
    ap.add_argument("--grip-fractions", type=numbers, default=list(GRIP_FRACTIONS),
                    help="where the gripper closes on tries 1, 2, 3, as a fraction of the rag's height "
                         "(default 0.5,0.25,0)")
    ap.add_argument("--carry-pan", type=float, default=90.0,
                    help="pan (deg) of the folded arm holding the rag, so the rag hangs beside the robot, not in "
                         "front of the camera (+: to the robot's right)")
    ap.add_argument("--wipe-closer", type=float, default=WIPE_CLOSER_M * 100,
                    help="cm: the held rag comes down this much nearer the robot than the jaw tips, so the robot "
                         f"stops this much closer to the spill (default {WIPE_CLOSER_M * 100:.0f}; more if the rag "
                         "still lands in front of the spill, less if beyond it)")
    ap.add_argument("--record-dir", default=None, help="where to record the run (default: demo_runs/<date_time>)")
    ap.add_argument("--no-record", action="store_true", help="don't record the run")
    ap.add_argument("--no-spill", action="store_true", help="don't look for the spill; stop after the pick")
    ap.add_argument("--holding", action="store_true", help="start with the rag already held. Stop after wiping "
                    "because the original pickup position is unknown")
    ap.add_argument("--spill-at", type=numbers, default=None,
                    help="x,y: where the spill is in odometry coordinates (as logged), when it's out of view")
    return ap.parse_args()


def main():
    args = parse_args()
    setup = json.loads(SETUP_FILE.read_text())
    K, D = load_camera()
    floor = Floor(setup, K, D)
    yoloe = Yoloe(args.model, args.prompt, args.conf, args.device)
    print(f"YOLOE ready on {yoloe.device}, looking for {yoloe.names}")
    t0 = time.time()
    sam = Sam(yoloe.device)
    print(f"SAM 2.1 ready in {time.time() - t0:.1f} s")
    rag_finder = RagFinder(yoloe, sam, floor)
    spill_finder = None
    if not args.no_spill:
        t0 = time.time()
        spill_finder = SpillFinder(floor, sam, yoloe.device)
        print(f"Grounding DINO ready in {time.time() - t0:.1f} s (spill: {spill_finder.prompt!r})")

    camera = CameraFeed(args.robot)
    picker = Picker(args, setup, floor, camera)
    picker.spill_enabled = spill_finder is not None
    if not args.no_record:
        folder = Path(args.record_dir) if args.record_dir else REPO / "demo_runs" / time.strftime("%Y-%m-%d_%H%M%S")
        picker.recorder = Recorder(folder)
        run_info = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "setup": setup,
                    "camera_K": K, "camera_D": D, "horizon_row": spill_finder.horizon if spill_finder else None}
        (folder / "run.json").write_text(json.dumps(jsonable(run_info), indent=1), encoding="utf-8")
        print(f"recording pictures and labels in {folder}")
    threading.Thread(target=picker.run, daemon=True).start()
    watch(camera, picker, rag_finder, spill_finder, args.prompt)
    print("final state:", picker.state)
    cv2.destroyAllWindows()


def watch(camera, picker, rag_finder, spill_finder, prompt):
    """The main loop: for every new camera picture, find the rag (and every few seconds the spill), tell the
    picker, draw the window, record, and handle the keys. Returns when q is pressed."""
    pk = picker
    last_count, fps, fps_time, fps_count, spill_time = 0, 0.0, time.time(), 0, 0.0
    last_spill_said, last_said = None, None
    record_kind = None                 # something worth recording happened on this picture
    while True:
        picture, meta, count, _ = camera.latest()
        if picture is None or count == last_count:
            key = cv2.waitKey(10) & 0xFF
        else:
            last_count = count
            t1 = time.time()
            guess = pk.rag_guess if pk.rag_seen else None
            rag, candidates, sam_point = rag_finder.find(picture, pk.holding, pk.measuring, guess)
            if sam_point is not None:
                pk.sam_point_px = sam_point
            ms = (time.time() - t1) * 1000

            if (spill_finder is not None and pk.spill_enabled and not pk.measuring and not pk.drive_status.get("moving")
                    and (pk.spill_check_wanted or time.time() - spill_time > CHECK_EVERY_S)):
                pk.spill_check_wanted = False
                odom_before = pk.drive_status.get("odom")
                not_spill = rag["outline"] if rag is not None and not pk.holding else None
                spill, spill_candidates = spill_finder(picture, exclude=not_spill)
                spill_time = time.time()
                pk.spill_check = (spill_time, spill, spill_candidates)
                pk.note_spill(spill, odom_before, spill_time)
                said = None if spill is None else tuple(np.round(spill["centre_m"] * 20).astype(int))  # 5 cm steps
                if said != last_spill_said:
                    last_spill_said = said
                    log("spill: " + summary(spill))
                    record_kind = "spill_seen" if spill is not None else "spill_none"

            found = place_on_floor(rag, pk.floor)
            pk.note_rag(meta.get("seq", 0), picture, found)
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps, fps_count, fps_time = fps_count / (time.time() - fps_time), 0, time.time()

            said = (pk.state, pk.next_step, pk.measured.get("found") if pk.measured else None)
            if said != last_said:                    # a running account of the steps, on the console
                last_said = said
                record_kind = record_kind or "step"
                log(console_line(pk))

            info = f"{prompt} | {ms:.0f} ms | {fps:.1f} fps | frame {meta.get('seq', '?')}"
            shown = draw_window(picture, rag, candidates, found, pk, info)
            pk.view = (rag, found, shown)
            if pk.recorder is not None:
                pk.recorder.window_every_second(shown)
                if record_kind:
                    ok = {"spill_seen": True, "spill_none": False}.get(record_kind)
                    outcome = (summary(pk.spill_check[1]) if record_kind.startswith("spill") and pk.spill_check
                               else pk.state + (f" | NEXT: {pk.next_step}" if pk.next_step else ""))
                    pk.recorder.save(record_kind, picture, shown, pk.labels(rag, found), pk.phase, ok, outcome)
            record_kind = None
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            pk.go.set()
        elif key == ord("a"):
            pk.auto = True
            pk.go.set()
        elif key == ord("r"):
            pk.measure_again = True
        elif key in (ord("q"), 27):                  # q or Esc
            pk.stop_requested = True
            try:
                pk.wheels.stop(1.0)
            except Exception:
                pass
            time.sleep(0.5)
            return


def console_line(pk):
    m = pk.measured
    line = f"state: {pk.state}" + (f" | NEXT: {pk.next_step}" if pk.next_step else "")
    if m and m.get("seen"):
        line += (f" | measured grasp {m['grasp'][0] * 100:.1f} ahead {m['grasp'][1] * 100:+.1f} left, edge "
                 f"{m['edge_fwd'] * 100:.1f}, {m['found']}/{m['frames']}")
    if m and m.get("top_z"):
        line += f", top {m['top_z'] * 100:.1f}{' (cut)' if m['top_cut'] else ''}"
    return line


if __name__ == "__main__":
    main()
