"""See what the demo's detectors find, without moving anything: the rag (YOLOE, red) and the spill (Grounding DINO
+ SAM, cyan), with where each lies on the floor. Handy for checking the lighting, the prompts and the setup.

    python laptop/look.py                          live from the robot (q quits, s saves to laptop/saved/)
    python laptop/look.py --image a.jpg b.jpg      pictures from files: writes a_look.jpg, b_look.jpg next to them
    python laptop/look.py --no-spill               the rag only (faster)
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from floor import WIDTH, Floor, load_camera
from rag_finder import YOLO_TRUST, Yoloe, place_on_floor
from robot_link import CameraFeed, robot_ip
from sam import Sam
from spill_finder import SpillFinder, summary
from window import draw_rag, draw_spill, put

HERE = Path(__file__).resolve().parent


def look(picture, yoloe, spill_finder, floor, info):
    """(the picture with everything drawn on it, a one-line summary)."""
    rag, candidates = yoloe(picture)
    found = place_on_floor(rag, floor)
    out = draw_rag(picture, rag, candidates, info)
    words = []
    if found is not None and found.get("grasp") is not None:
        g = found["grasp"]
        words.append(f"rag ({rag['score']:.2f}{', weak' if rag['score'] < YOLO_TRUST else ''}): grasp point "
                     f"{g[0] * 100:.0f} cm ahead, {g[1] * 100:+.0f} cm left")
    else:
        words.append("no rag" if rag is None else f"rag ({rag['score']:.2f}), near edge not seen")
    if spill_finder is not None:
        horizon = int(round(spill_finder.horizon))
        cv2.line(out, (0, horizon), (WIDTH - 1, horizon), (120, 120, 120), 1)
        spill, spill_candidates = spill_finder(picture, exclude=rag["outline"] if rag is not None else None)
        draw_spill(out, spill, spill_candidates, floor)
        words.append(summary(spill))
    line = "; ".join(words)
    put(out, line, (10, out.shape[0] - 12), 0.45)
    return out, line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=f"http://{robot_ip()}:8080", help="tag_follow.py's address")
    ap.add_argument("--image", nargs="*", help="pictures from files instead of the robot")
    ap.add_argument("--prompt", default="blanket", help="YOLOE's prompt for the rag")
    ap.add_argument("--conf", type=float, default=0.03)
    ap.add_argument("--no-spill", action="store_true", help="don't look for the spill")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    setup = json.loads((HERE / "pick_setup.json").read_text())
    floor = Floor(setup, *load_camera())
    yoloe = Yoloe("yoloe-11l-seg.pt", args.prompt, args.conf, args.device)
    spill_finder = None if args.no_spill else SpillFinder(floor, Sam(yoloe.device), yoloe.device)
    print(f"ready on {yoloe.device}")

    if args.image:
        for path in args.image:
            picture = cv2.imread(path)
            if picture is None:
                print(f"{path}: can't read it")
                continue
            t0 = time.time()
            out, line = look(picture, yoloe, spill_finder, floor, Path(path).name)
            print(f"{path}: {line}  ({(time.time() - t0) * 1000:.0f} ms)")
            cv2.imwrite(str(Path(path).with_name(Path(path).stem + "_look.jpg")), out)
        return

    camera = CameraFeed(args.robot)
    last_count = 0
    print(f"pictures from {args.robot}/frame.jpg (q quits, s saves)")
    while True:
        picture, meta, count, error = camera.latest()
        if picture is None or count == last_count:
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
            continue
        last_count = count
        t0 = time.time()
        out, line = look(picture, yoloe, spill_finder, floor, "")
        ms = (time.time() - t0) * 1000
        put(out, f"{ms:.0f} ms | frame {meta.get('seq', '?')}", (10, 22))
        print(time.strftime("%H:%M:%S ") + line, flush=True)
        cv2.imshow("look (q quits, s saves)", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            folder = HERE / "saved"
            folder.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(folder / f"{stamp}_raw.jpg"), picture)
            cv2.imwrite(str(folder / f"{stamp}_look.jpg"), out)
            print("saved", folder / f"{stamp}_raw.jpg")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
