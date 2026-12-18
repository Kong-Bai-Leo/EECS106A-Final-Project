# Demo runs

Pictures and labels from the rag-pick and spill-wipe demo (`laptop/demo.py`), kept for a web page that
explains and shows how it works.

## One folder per run: `<date>_<time>/`

The demo writes these automatically (`--no-record` turns it off, `--record-dir` puts them elsewhere).

| File | What it is |
|---|---|
| `run.json` | The run's settings: command-line options, the floor and arm setup (`pick_setup.json`), the camera intrinsics, the horizon row |
| `events.jsonl` | One line per recorded moment: time, stage, step, result, outcome, odometry, arm joints, battery, picture file names (the outlines are left out here) |
| `frames/NNNN_HHMMSS_<stage>_<step>_<RESULT>_raw.jpg` | The camera picture as it was |
| `frames/..._window.jpg` | The picker's window at that moment (rag outline in red, spill in cyan, the spot the arm reaches, the status panel), with a caption bar on top: stage, step, result and outcome |
| `frames/....json` | All labels for that moment (below) |
| `window/HHMMSS.jpg` | The window once a second, for a time-lapse |

### Stages

The December hardware recordings end after the initial pickup, wipe and release. The current full sequence continues through a second pickup and return, tested in simulation.

`start` → `approach the rag` → `pick the rag (try N)` → `go to the spill` → `wipe the spill` → `drop the rag after wiping` → `find the rag after wiping` → `pick after wiping (try N)` → `return the rag` → `place the rag at its origin` → `done`

The `rag_origin` event saves the first grasp location. The `dropped` and `rag_returned` events record the gripper opening over the spill and the estimated origin, respectively.

At the first go-ahead (SPACE or `a`), a `spill_fixed` picture records where the spill is remembered. That is the
last sighting before the go-ahead, and it isn't changed until the rag is held. The wipe pictures (`wipe_1_down`)
say how high the jaws are: as high as where they closed on the rag in the pick (`try1_4_closed`).

### Results

- `SUCCESS` (`"ok": true`): the step worked. Examples: the rag was measured, a drive step finished, the gripper closed, the rag left the floor, the spill was seen, a wipe was made.
- `FAILED` (`"ok": false`): the step did not work. Examples: the rag was not found, the spill was not in view (the robot then goes by where it remembered it), the pick missed, the run stopped.
- `in progress` (`"ok": null`): a state change that is not pass or fail, such as "measuring" or "NEXT: turn right 16 deg".

`outcome` says what came of the step, in words, for example `rag seen in 6/6 frames: grasp point 73 cm ahead, -23 cm left, near edge 64 cm, top 10 cm`.

### Labels in each `frames/*.json`

- `state`, `next_step`, `auto`, `holding_rag`: what the picker was doing.
- `odom`: the robot's wheel odometry (x, y in metres, yaw in degrees). `battery_v`. `arm_deg`: the arm's 6 joint angles.
- `rag`: the rag in the picture.
  - `detector`: YOLOE with the text prompt "blanket"; or SAM 2.1 with a point (inside YOLOE's weak outline, or predicted from the last measurement).
  - `score`, `box_px`, `outline_px` (simplified to within 1 pixel).
- `rag_floor` / `rag_measured`: the rag on the floor.
  - `grasp_m`: the grasp point, 10 cm inside its near edge, in the middle.
  - `near_edge_fwd_m`, `top_height_m`.
  - Floor positions are `[forward, left]` in metres from the point on the floor under the camera.
- `rag_origin_odom_m` stores the initial grasp point as odometry x and y in metres for the current run.
- `spill_check`: the latest spill check.
  - `detector`: Grounding DINO with the prompt "a puddle." for the box, then SAM 2.1 for the outline.
  - `found`, `score`, `box_px`, `outline_px`, `centre_m`, `area_m2`.
  - `candidates`: every box with `ok` / `why_not`.
- `spill_remembered_odom_m` / `spill_remembered_now_m`: where the spill is remembered, in odometry coordinates, and relative to the robot now.

## Older folders (before the recorder existed)

- `2026-12-07_earlier/`
  - `spill_detection/`: the coke spill frames, with Grounding DINO boxes and SAM outlines.
  - `rag_detection/`: frames where the rag was lost, the phantom floor-board outline, and the bright view wrongly taken for a covered camera.
  - `arm_steps/`: camera frames at each arm step of the picks, with the arm's joint angles in the file name.
- `2026-12-07_1905_holding_to_spill/window/`: the window once a second while waiting to go to the spill (the run was not finished: the battery ran out).
