"""Recording every run, so it can be explained and shown later (a web page). See demo_runs/README.md.

At every step (a state change, a new spill sighting, each arm step of the pick and the wipe) the recorder keeps:
the camera picture (*_raw.jpg), the window with its drawings and a caption bar (*_window.jpg), and the labels
(*.json: the step, its result, the rag's and the spill's outlines and floor positions, odometry, arm joints,
battery). events.jsonl gets one line per step, and window/ gets the window once a second (a time-lapse).
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

RESULT_WORDS = {True: "SUCCESS", False: "FAILED", None: "in progress"}


def jsonable(value):
    """numpy values -> plain JSON values (floats rounded to 4 decimals: 0.1 mm, or 0.0001 pixels)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def outline_json(outline):
    """An outline, simplified to within 1 pixel (fewer points in the JSON)."""
    if outline is None or len(outline) < 3:
        return None
    simple = cv2.approxPolyDP(np.round(np.asarray(outline)).astype(np.int32).reshape(-1, 1, 2), 1.0, True)
    return simple.reshape(-1, 2).tolist()


def with_caption(window, stage, kind, result, outcome):
    """The window picture with a caption bar on top: stage, step, result and what came of it."""
    colour = {"SUCCESS": (80, 200, 80), "FAILED": (60, 60, 230)}.get(result, (170, 170, 170))
    bar = np.zeros((48, window.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{stage}  |  {kind}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{result}: {outcome}"[:100], (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, window])


class Recorder:
    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "window").mkdir(exist_ok=True)
        self.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.count, self.lock, self.window_time = 0, threading.Lock(), 0.0

    def save(self, kind, picture, window, labels, stage="", ok=None, outcome=""):
        """Keep one moment. kind: what happened ("drive_turn", "arm_try1_4_closed", ...); stage: the part of the
        demo; ok: True succeeded, False failed, None in progress (or not a pass/fail step); outcome: what came
        of it, in words. All four go into the file names, the JSON and the caption."""
        result = RESULT_WORDS[ok]
        with self.lock:
            self.count += 1
            stage_slug = "".join(ch if ch.isalnum() else "_" for ch in stage.lower()).strip("_")[:30]
            stem = f"{self.count:04d}_{time.strftime('%H%M%S')}_{stage_slug}_{kind}_{result.replace(' ', '_')}"
            record = {"n": self.count, "time": round(time.time(), 2), "clock": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "stage": stage, "kind": kind, "result": result, "ok": ok, "outcome": outcome}
            if picture is not None:
                cv2.imwrite(str(self.dir / "frames" / f"{stem}_raw.jpg"), picture)
                record["raw"] = f"frames/{stem}_raw.jpg"
            if window is not None:
                cv2.imwrite(str(self.dir / "frames" / f"{stem}_window.jpg"),
                            with_caption(window, stage, kind, result, outcome))
                record["window"] = f"frames/{stem}_window.jpg"
            record.update(jsonable(labels))
            (self.dir / "frames" / f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            short = {k: v for k, v in record.items() if k not in ("rag", "spill_check")}
            for k in ("rag", "spill_check"):                 # events.jsonl leaves out the long outlines
                if isinstance(record.get(k), dict):
                    short[k] = {a: b for a, b in record[k].items() if "outline" not in a and a != "candidates"}
            self.events.write(json.dumps(short) + "\n")
            self.events.flush()

    def window_every_second(self, window):
        if time.time() - self.window_time >= 1.0:
            self.window_time = time.time()
            cv2.imwrite(str(self.dir / "window" / f"{time.strftime('%H%M%S')}.jpg"), window)
