"""Check the demo on the laptop alone, against a recorded run, and compare what it does with another run.

    python laptop/tests/replay_test.py run <recorded run dir> <out dir> [--robot-clock-off S] [--wifi-hiccups] [demo options]
    python laptop/tests/replay_test.py compare <out dir A> <out dir B>

run: starts a fake robot (fake_robot.py) that replays the recorded run, then the demo (laptop/demo.py) against it:
automatic (--auto), with its window switched off. It stops 3 s after the demo says DONE, STOPPED or gave up (or
after 10 minutes). <out dir> gets commands.jsonl (every command the demo sent to the robot), demo_output.txt (its
console) and record/ (its own recording of the run).
--robot-clock-off S sets the fake robot's clock S seconds off the laptop's (negative: behind), as the real robot's is
after a restart with no internet. --wifi-hiccups makes every 15th status reply 1.5 s late.

compare: lists the commands of two such runs side by side and says whether they match (drive steps within 2 mm
or 0.5 deg, arm poses within 0.5 deg). A change to the code that shouldn't change the robot's behaviour should
match a run made before the change.

Needs the GPU free (quit the real demo first) and demo_runs/<run>/ with its pictures. Run it in the sam3 conda
environment.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / "demo.py"
sys.path.insert(0, str(HERE))
from fake_robot import FakeRobot  # noqa: E402

# Runs the demo with its window switched off: cv2.imshow does nothing and no key is ever pressed.
HEADLESS = r'''
import os, runpy, sys, time
import cv2
cv2.imshow = lambda *a, **k: None
cv2.destroyAllWindows = lambda *a, **k: None
def wait_key(delay=0):
    time.sleep(max(delay, 1) / 1000.0)
    return -1
cv2.waitKey = wait_key
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
'''
END_WORDS = ("state: DONE", "state: STOPPED", "gave up", "Traceback")
SHOW_WORDS = ("spill fixed", "pick: rag top", "wipe:", "after the pick", "ready")


def run(run_dir, out_dir, extra):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock_off_s, hiccups = 0.0, False
    while extra and extra[0] in ("--robot-clock-off", "--wifi-hiccups"):
        if extra[0] == "--wifi-hiccups":
            hiccups, extra = True, extra[1:]
        else:
            clock_off_s, extra = float(extra[1]), extra[2:]
    FakeRobot(run_dir, out / "commands.jsonl", clock_off_s=clock_off_s, hiccups=hiccups)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="1", PYTHONUNBUFFERED="1")
    env.pop("SSL_CERT_FILE", None)
    cmd = [sys.executable, "-c", HEADLESS, str(DEMO), "--auto", "--robot", "http://127.0.0.1:18080",
           "--drive", "http://127.0.0.1:18081", "--record-dir", str(out / "record"), *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(line) for line in proc.stdout], daemon=True).start()
    t0, end = time.time(), None
    with open(out / "demo_output.txt", "w", encoding="utf-8") as log:
        while proc.poll() is None or not lines.empty():
            if (end and time.time() - end > 3) or time.time() - t0 > 600:
                break
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                continue
            log.write(line)
            log.flush()
            if any(w in line for w in END_WORDS):
                end = end or time.time()
            if any(w in line for w in END_WORDS + SHOW_WORDS):
                print(f"[{time.time() - t0:5.0f} s] {line.rstrip()}", flush=True)
    proc.kill()
    proc.wait()
    print(f"finished after {time.time() - t0:.0f} s; commands in {out / 'commands.jsonl'}")


def commands(out_dir):
    """The commands of a run, without their times."""
    rows = [json.loads(line) for line in open(Path(out_dir) / "commands.jsonl", encoding="utf-8")]
    return [{k: v for k, v in r.items() if k != "t"} for r in rows]


def same(a, b):
    if a["cmd"] != b["cmd"]:
        return False
    if a["cmd"] in ("move", "turn"):
        return abs(a["asked"] - b["asked"]) <= (0.002 if a["cmd"] == "move" else 0.5)
    if a["cmd"] == "pose":
        return a["speed"] == b["speed"] and max(abs(x - y) for x, y in zip(a["target"], b["target"])) <= 0.5
    if a["cmd"] == "path":
        return (a["speed"] == b["speed"] and len(a["targets"]) == len(b["targets"])
                and all(abs(x - y) <= 0.5 for p, q in zip(a["targets"], b["targets"]) for x, y in zip(p, q)))
    return True


def compare(dir_a, dir_b):
    a, b = commands(dir_a), commands(dir_b)
    differences = 0
    for i in range(max(len(a), len(b))):
        ca, cb = (a[i] if i < len(a) else None), (b[i] if i < len(b) else None)
        ok = ca is not None and cb is not None and same(ca, cb)
        differences += not ok
        print(f"{i + 1:3d} {'  ' if ok else '!='} {json.dumps(ca):60.60s}  {json.dumps(cb)}")
    print(f"{len(a)} and {len(b)} commands; " + ("they match" if not differences else f"{differences} differ"))
    return differences == 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    else:
        print(__doc__)
