# A TurtleBot that wipes up spills

EECS 106A final project. A TurtleBot3 with an SO-101 arm and a webcam finds a rag and a spill on the floor. It
picks up the rag, drives to the spill, wipes it four times, drops the rag on it and folds its arm. No tags or
markers are used: the rag and the spill are found by vision models from text prompts ("blanket", "a puddle.").

The heavy lifting (the vision models) runs on a laptop with a GPU. The robot's Raspberry Pi only streams its
camera and moves the arm and wheels when the laptop asks.

## How it works

1. **Start.** You place the robot so its camera sees both the rag and the spill, then press SPACE. That moment
   fixes where the spill is. Its position is kept in wheel-odometry coordinates, so the robot knows where it is
   even after turning away to get the rag.
2. **Find the rag.** YOLOE (prompt "blanket") outlines the rag. The lower edge of the outline is where the rag
   meets the floor. The floor plane is known from a one-time setup, so every pixel below the horizon maps to a
   point on the floor. That gives the rag's position, and the grasp point is 10 cm beyond the near edge.
   Close up, the rag fills the picture and YOLOE loses it. SAM 2.1 then outlines it from a point predicted from
   the last measurement and the robot's moves since.
3. **Approach.** With the arm folded, the robot turns and drives in small measured steps until the grasp point
   sits on the floor spot the arm can reach. It measures again after every step.
4. **Pick.** The arm unfolds along a path taught by hand. It opens above the rag, goes straight down to half the
   rag's height (stopping early if the rag pushes back) and closes. Then it lifts the rag straight up, turns it
   90 degrees aside while high, and folds. The controller checks six fresh camera frames. If the rag is still at
   the pickup spot, it tries a lower grasp (up to three grasps total). If the view is incomplete or ambiguous,
   it checks once more without moving, then stops if still uncertain. A clear spot cannot prove a secure grip.
5. **Go to the spill.** Grounding DINO (prompt "a puddle.") boxes the spill and SAM outlines it. The robot turns
   back toward the remembered spill and drives up to it. Close to it, the robot only drives straight and the arm's
   base turns toward the spill instead. It drives 4 cm further than the gripper's reach would need: the hanging rag
   comes down that much nearer the robot than the gripper (`--wipe-closer`).
6. **Wipe.** The arm raises the rag at the side, swings it over the spill and presses it down to the height where
   it gripped the rag. It sweeps left and right 4 times, opens (the rag stays on the spill) and folds to rest.

Safety interlocks: the wheels refuse to move unless the arm is folded, and the arm refuses to move while the wheels
turn. If the laptop stops talking to the arm for 3 s, the arm holds still.

## Hardware

| Part | Notes |
|---|---|
| TurtleBot3 Burger | Raspberry Pi 4 (Ubuntu, user `ember`), OpenCR board, 3S LiPo. No LiDAR. |
| SO-101 arm | 6 Feetech STS3215 servos on a Waveshare bus adapter, with its own 3S LiPo. |
| Logitech C922 webcam | About 5.5 cm above the floor, looking forward. 640 x 480. Autofocus off (the calibration depends on it). |
| Laptop | Windows, NVIDIA GPU (an RTX 3050 with 6 GB is enough), Git Bash, conda. |

## Quick start

All commands run in **Git Bash** in the project folder.

1. **Charge the batteries** before a full run. The wheels lose odometry near 11.0 V. Never charge a battery while
   it powers the robot.
2. **Switch the robot on** and wait about a minute for it to join the Wi-Fi.
3. **Find the robot** (needed when its address may have changed, e.g. in the lab):
   ```bash
   ./connect_robot.sh          # joins zumynet if needed, finds the robot, saves its address, logs in over SSH
   ./connect_robot.sh --find   # only finds it and saves its address
   ```
   The first time on zumynet it asks for the Wi-Fi password, which is in the setup doc. The robot's login password
   is also in the setup doc.
4. **Start the demo:**
   ```bash
   ./start_picker.sh           # or: ./start_picker.sh --auto   (no SPACE needed between steps)
   ```
   If the robot's servers aren't running yet (after a reboot), this starts them over SSH. It asks for the robot's
   password. It also prints the battery voltage, then loads the models (about a minute) and opens the window.
5. **Place the robot** so the window shows both the rag (red outline) and the spill (cyan). Then press **SPACE**
   in the window. Nothing moves before that.
6. **Between tries**, quit the demo (q), put the rag back, and run
   ```bash
   ./tuck_arm.sh
   ```
   It opens the gripper (letting go of anything in it), closes it and folds the arm to rest with the torque off.
   It doesn't move the wheels: you place the robot yourself.
7. **Shut down** before unplugging the robot's power: `ssh ember@<robot ip>`, then `sudo shutdown now`.

### Window keys

| Key | What it does |
|---|---|
| SPACE | Do the next step (shown in yellow at the bottom) |
| a | Automatic from now on (no more SPACE) |
| r | Measure the rag again (while the arm is folded) |
| q / Esc | Stop everything: the wheels stop, the arm holds where it is |

### Useful options (`./start_picker.sh <options>`)

| Option | What it does |
|---|---|
| `--auto` | Don't wait for SPACE before each step |
| `--no-spill` | Only pick up the rag, then stop (holding it) |
| `--holding` | The rag is already held (arm folded, turned aside): go straight to the spill |
| `--spill-at X,Y` | Where the spill is, in odometry coordinates (as logged), when it's out of view |
| `--no-record` | Don't record the run |
| `--grip-fractions 0.5,0.25,0` | Where the gripper closes on tries 1, 2, 3, as a fraction of the rag's height |
| `--wipe-closer 4` | How many cm nearer the robot the held rag comes down than the gripper's tips; the robot stops that much closer to the spill. Raise it if the rag lands in front of the spill, lower it if beyond |

`python laptop/demo.py --help` lists them all.

## Repository layout

```
start_picker.sh        start the demo (starts the robot's servers first if needed)
tuck_arm.sh            open and close the gripper, fold the arm to rest
connect_robot.sh       join the lab Wi-Fi, find the robot by its MAC address, log in

laptop/                the demo, runs on the laptop (sam3 conda environment)
  demo.py              entry point: loads the models, watches the camera, draws the window, handles the keys
  picker.py            the job step by step: approach, pick, go to the spill, wipe
  rag_finder.py        YOLOE + SAM for the rag; its near edge, grasp point and height on the floor
  spill_finder.py      Grounding DINO + SAM for the spill; its centre and area on the floor
  sam.py               SAM 2.1: outline from a point or a box
  floor.py             pixels <-> floor positions; camera <-> odometry coordinates
  arm_path.py          the taught arm path and the jaw-tip height along it
  robot_link.py        talking to the robot's two servers (camera, arm, wheels)
  recorder.py          recording each run into demo_runs/
  window.py            drawing the window
  tuck_arm.py          used by tuck_arm.sh
  find_python.sh       finds the conda environment's python (used by the scripts)
  look.py              see what the detectors find, without moving anything
  teach_reach_spot.py  teach the floor spot the arm reaches (setup)
  pick_setup.json      the floor plane, the reach spot, the taught path, gripper and rest angles
  setup_backups/       earlier pick_setup.json files
  models/              YOLOE's weights (not in git)
  tests/               pickup tests, offline controller simulation with Swift playback, recorded-run replay

robot/                 runs on the robot, in ~/tagfollow
  tag_follow.py        port 8080: camera pictures, arm state and arm moves; also a web page for the
                       camera-to-arm calibration and an ArUco tag-following mode
  drive_server.py      port 8081: measured wheel steps, odometry, battery (runs in a ROS 2 container)
  drive_start.sh       starts the TurtleBot3 bringup and drive_server.py in the container tb3drive
  drive_stop.sh        stops them
  start_on_robot.sh    starts whatever isn't running (start_picker.sh sends it over SSH)
  so101_kinematics.py  the arm's forward and inverse kinematics (the laptop uses it too)
  floor_check.py       measures the floor plane from tags lying on the floor (setup)
  refit_floor.py       refits the camera-to-arm calibration to the measured floor
  cam_to_arm.json, calib_samples.json   the camera-to-arm calibration and its samples

cameras/calibration/   the webcam's calibration (c922_640x480.yaml) and the tool that made it (camcal.py)
cameras/calibration_prints/   the checkerboard and ArUco tags to print, and their sizes
demo_runs/             pictures and labels of every run (see demo_runs/README.md)
docs/                  the project website

arm/src, cameras/src, turtlebot/src   the team's ROS 2 packages (LeRobot bridge, usb_cam, bringup)
```

## Setup (once, or when the camera or the arm is moved on the robot)

The demo needs four things measured. Each is done again only if what it depends on changes.

1. **Camera calibration** (the lens): `cameras/calibration/camcal.py` runs on the robot and serves a page at
   `http://<robot ip>:8080` that walks you through it with the printed checkerboard. The result is
   `cameras/calibration/c922_640x480.yaml`. It is only valid with autofocus off at the fixed focus it chose.
2. **Floor plane** (how high the camera is and how it tilts): lay a few printed ArUco tags flat on the floor in
   view and run `python -I floor_check.py` on the robot. It writes `~/tagfollow/floor.json`. Copy its
   `up_cam` and `camera_height_m` into the `floor` section of `laptop/pick_setup.json`.
3. **Reach spot and arm path** (where the arm's jaws touch the floor, and the path down to it): see
   `python laptop/teach_reach_spot.py --help`. You put a floor tag where the arm reaches, record while you move
   the limp arm by hand until the jaw tips touch it, then `apply` writes `laptop/pick_setup.json`. The old file is
   kept in `laptop/setup_backups/`.
4. **Arm calibration** (LeRobot's servo calibration): stored on the robot in
   `~/.cache/huggingface/lerobot/calibration/robots/so_follower/ember_arm.json`.

The camera-to-arm calibration on tag_follow.py's page (with a tag taped on the gripper) is used by the tag-following
mode, not by this demo. The demo uses the taught reach spot instead: at the floor, the calibration was 3-4 cm off.

### The laptop

- A conda environment named `sam3` with PyTorch for CUDA, `transformers`, `ultralytics` and OpenCV. It was built
  with Python 3.12, torch 2.10 (CUDA 12.8), transformers 5.27, ultralytics 8.4 and opencv-python 5.1:
  ```bash
  conda create -n sam3 python=3.12
  conda activate sam3
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install transformers ultralytics opencv-python pillow
  ```
  The scripts find the environment through conda (or in `~/anaconda3`, `~/miniconda3`). Set `CONDA_ENV` to use an
  environment with another name, or `PY` to point at a python directly.
- The models download once from the internet (YOLOE into `laptop/models/`, SAM 2.1 and Grounding DINO into the
  Hugging Face cache). After that, `start_picker.sh` runs fully offline, as needed on zumynet (no internet).

### The robot

- The robot's code lives in `~/tagfollow` (a copy of `robot/`, plus `c922_640x480.yaml` and
  `aruco_tag_sizes.yaml`). After changing a file in `robot/`, copy it over and restart the server it belongs to,
  for example:
  ```bash
  scp robot/tag_follow.py ember@<robot ip>:~/tagfollow/
  ```
  Don't copy `cam_to_arm.json` or `calib_samples.json` over the robot's own: tag_follow.py writes them there.
- `tag_follow.py` runs in `~/arm-venv` (LeRobot's environment). `drive_server.py` runs in the Docker container
  `tb3drive` (image `tb3-humble`, `ROS_DOMAIN_ID=31`).

## Recording

Every run is recorded in `demo_runs/<date_time>/`. At each step it saves the camera picture, the window (with a
caption: stage, step, SUCCESS / FAILED / in progress) and the labels as JSON: the rag's and the spill's outlines,
floor positions, odometry, arm joints and battery. It also saves a time-lapse of the window. `demo_runs/README.md`
describes the format. `demo_runs/2026-12-07_202502` is a complete successful run.

## Testing without the robot

### Offline controller simulation

We followed the EECS 106A HW10 workflow of running repeatable tests and replaying the resulting motion
in Swift. The simulator runs the project's pickup and drive code on a laptop. It uses the starting pose
and target positions from [a December 9 run](demo_runs/2026-12-09_215409/events.jsonl), a simulated
base, ideal arm servos and scripted detections. It needs no ROS installation, GPU or robot connection.

Run these commands from the repository root in a Python 3.11 environment. Skip the first line if NumPy
and OpenCV are already installed.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88
python -m unittest discover -s laptop/tests
python laptop/tests/turtlebot_swift.py
```

The seven scenarios cover a clear pickup spot, one miss, a brief camera outage, a persistent outage,
a repeated frame, three misses and lost odometry. Each checks the controller's decisions and motion
commands. The simulation does not run the vision models or measure cloth contact or liquid removal.

For 3D playback, use the HW10 environment with OpenCV installed or add Swift to the environment above.

```bash
python -m pip install "roboticstoolbox-python[swift]==1.4.2" swift-sim==2.1.0
python laptop/tests/turtlebot_swift.py --view
```

Choose a scenario in the **Test** menu. Green marks the pickup target and blue marks the spill.
Use `--check-viewer` instead of `--view` to check all seven animations without opening a browser.

### Recorded camera frames

- **See the detectors on saved pictures** (or live, without moving anything):
  ```bash
  python laptop/look.py --image demo_runs/2026-12-07_202502/frames/0001_*_raw.jpg
  python laptop/look.py              # live from the robot; q quits, s saves
  ```
- **Replay a recorded run.** `laptop/tests/fake_robot.py` pretends to be the robot. It serves the recorded
  picture taken nearest to where the fake robot is, and moves the way the real wheels did. The demo runs against
  it automatically with no window, and every command it sends is logged:
  ```bash
  python laptop/tests/replay_test.py run demo_runs/2026-12-07_202502 /tmp/replay_new
  python laptop/tests/replay_test.py compare /tmp/replay_before /tmp/replay_new
  ```
  A change that shouldn't change the robot's behaviour should send the same commands as a replay made before it.
  Quit the real demo first: both need the GPU.

## Troubleshooting

| Problem | What to do |
|---|---|
| `connect_robot.sh` doesn't find the robot | Is it on, and on the same Wi-Fi? It finds the robot by its MAC address. Give it a minute after switching on. |
| `start_picker.sh` says the servers don't answer | Look at `~/tagfollow/tag_follow.log`, `drive.log` and `bringup.log` on the robot. A low battery (under about 11 V) makes the wheel board drop out. |
| "fold the arm to rest first" | Run `./tuck_arm.sh`. |
| The camera isn't found | The robot's USB bus can reset (the camera, the arm adapter and the wheel board drop off together). Restart the robot. |
| The rag isn't found | Check with `python laptop/look.py`. The rag must be in view at the start; the robot waits for it. |
| The spill isn't found | It must be seen twice from the same place, with Grounding DINO at least 0.32 sure (the coke spill scored 0.34-0.50). Check with `python laptop/look.py`. |
| A Python error about `SSL_CERT_FILE` | Conda's base environment sets it to a missing file; `start_picker.sh` unsets it. |
