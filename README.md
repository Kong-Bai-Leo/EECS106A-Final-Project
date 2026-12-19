# Cleaning TurtleBot: a TurtleBot that wipes up spills

**Project website: <https://kong-bai-leo.github.io/EECS106A-Final-Project/>** (videos, design, results and the team)

EECS 106A final project, Team 30, Fall 2026. A TurtleBot3 with an SO-101 arm and a webcam finds a rag and a spill on the floor.
It picks up the rag, drives to the spill, wipes it four times and releases the rag. The full controller then
picks the rag up again and takes it back to its original position. We tested this last part in simulation only.
The vision models use text prompts ("blanket", "a puddle.").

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
   sits on the floor spot the arm can reach. The controller saves the last visible grasp point in wheel
   odometry coordinates before the first reach or final blind step. Retries leave this point unchanged.
4. **Pick.** The camera samples the cloth before each reach. The arm unfolds along a path taught by hand,
   closes halfway down the fold (earlier if the rag pushes back), lifts straight up, turns 90 degrees aside
   and folds. The controller checks the pickup spot in batches of six fresh frames. It retries lower on a
   confirmed miss, up to three attempts per pickup. To leave, it needs two consecutive batches with no detections
   and a drop in image contrast. It stays still while checking and stops after two inconclusive batches.
   A clear pickup spot cannot prove a secure grip.
5. **Go to the spill.** Grounding DINO (prompt "a puddle.") boxes the spill and SAM outlines it. The robot turns
   back toward the remembered spill and drives up to it. Close to it, the robot only drives straight and the arm's
   base turns toward the spill instead. It drives 4 cm further than the gripper's reach would need: the hanging rag
   comes down that much nearer the robot than the gripper (`--wipe-closer`).
6. **Wipe.** The arm raises the rag at the side, swings it over the spill and presses it down to the height where
   it gripped the rag. It sweeps left and right four times, opens and folds.
7. **Pick up the rag again.** The controller gives SAM the release location as a starting point and looks
   for the cloth in fresh images. If the near edge is cut off, the base can back up 8 cm for another look.
   The controller checks that the new grasp point lies within 12 cm of the release location, estimates the
   new fold height and repeats the pickup checks. It stops if it cannot locate the rag or verify the pickup.
8. **Return the rag.** The controller uses fresh wheel odometry after each turn or drive step to line up
   the hanging cloth with the original grasp point. The window shows the target in green. The controller
   checks the estimated position before lowering and again before opening the jaws, then folds to rest.
   The 1.5 cm tolerance applies to the odometry estimate. Wheel slip or a change in how the rag hangs can
   shift the actual landing point. The controller does not restore the cloth's orientation or avoid obstacles.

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
   in the window. Leave the route clear for the return trip. Use SPACE for each step during hardware checks.
6. **Between tries**, quit the demo (q), reset the rag if necessary, and run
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
| `--holding` | Start with the rag in hand. The controller has no original pickup point and stops after wiping and releasing the cloth. |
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
  picker.py            approach, pick, go to the spill, wipe, pick again and return the rag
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
  arm_trajectory.py    joint velocity ramps shared by the arm server and the simulator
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
  scp robot/tag_follow.py robot/arm_trajectory.py robot/drive_server.py ember@<robot ip>:~/tagfollow/
  ```
  Don't copy `cam_to_arm.json` or `calib_samples.json` over the robot's own: tag_follow.py writes them there.
- `tag_follow.py` runs in `~/arm-venv` (LeRobot's environment). `drive_server.py` runs in the Docker container
  `tb3drive` (image `tb3-humble`, `ROS_DOMAIN_ID=31`).

## Recording

Every run is recorded in `demo_runs/<date_time>/`. At each step it saves the camera picture, the window (with a
caption: stage, step, SUCCESS / FAILED / in progress) and the labels as JSON: the rag's and the spill's outlines,
floor positions, odometry, arm joints and battery. It also saves a time-lapse of the window. `demo_runs/README.md`
describes the format. The recorded hardware runs predate the second pickup and return.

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
python laptop/tests/turtlebot_swift.py --sweep-misses
```

The 23 scenarios cover both pickups, retries, a shifted rag, a return target behind the robot,
missing or contradictory detections, camera failures and lost odometry. The simulator reuses C922
snapshots from [events 35, 49 and 68](demo_runs/2026-12-09_215409/events.jsonl)
to show the cloth before reaching, the missed grasp and the clear spot. It assigns simulated frame
numbers and controls the detector output separately. These tests exercise decisions and motion commands.
They do not run the vision models or measure cloth contact, wiping pressure or liquid removal.
The simulator estimates both drop points from the simulated base pose, arm pan and calibrated cloth
offset. The reported drop error measures the distance from the second drop to the initial grasp point.

**Missed detections.** With the first grasp scripted to miss, `--sweep-misses` suppresses the first
0 through 12 detector outputs after the lift. The raw view still shows the rag. With up to nine missed
detections the controller sees the rag in at least three frames of one batch, retries lower, then wipes
after the retry and returns the rag. With 10–12 misses it stops before driving to the spill. The run fails if
the controller leaves on the first attempt. Measuring pickup probability would require repeated physical trials.

**Image check.** We use the grayscale standard deviation in a 320 × 150 pixel patch around the taught
pickup point, extending 30 pixels above and 120 below it. Three pre-grasp samples must each reach 15.
After the lift, each clear frame must have contrast at most 10 and at most half the pre-grasp median.
The check rejects blank and poorly exposed patches. These thresholds reflect our folded towel and
the smooth floors in the recordings. Patterned flooring or a low-contrast cloth may cause extra stops.

For 3D playback, use the HW10 environment with OpenCV installed or add Swift to the environment above.

```bash
python -m pip install "roboticstoolbox-python[swift]==1.4.2" swift-sim==2.1.0
python laptop/tests/turtlebot_swift.py --view
```

Choose a scenario in the **Test** menu. Green marks the original pickup and return point. Blue marks the spill.
Use `--check-viewer` to check all 23 animations without opening a browser.

**Arm motion comparison.** Run these from the repository root. The first command reports the
same clear-spot scenario twice. The next two replay the original and smoothed motion at real speed.

```bash
python laptop/tests/compare_trajectories.py
python laptop/tests/turtlebot_swift.py --view --speed 1 --legacy-arm
python laptop/tests/turtlebot_swift.py --view --speed 1
```

The picker sends a sequence of taught poses in one request when the arm server supports paths.
Older servers still receive one pose at a time. Each joint keeps moving through waypoints in the
same direction and slows to zero before reversing. A 0.30 s quintic velocity ramp smooths each
transition. The controller keeps separate actions for contact sensing during pickup, gripping,
visual checks and release. The wheel server blocks driving until the path finishes.

The comparison calculates speed, acceleration and jerk by successive finite differences at the
midpoints of the recorded time intervals. Arm metrics cover the five motion joints over the full
run. Pan metrics cover the wipe from first contact height through recentering. The original
simulator moves each joint independently toward each pose. The hardware uses coordinated linear
steps for single poses. These numbers describe ideal simulated commands only. The smooth paths
have not been tested on the physical robot.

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
