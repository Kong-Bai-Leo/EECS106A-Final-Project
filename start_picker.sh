#!/usr/bin/env bash
# Start the rag-pick and spill-wipe demo (laptop/demo.py). Run it in Git Bash from anywhere:
#     ./start_picker.sh            (extra options go to demo.py, e.g. ./start_picker.sh --auto)
#
# 1. Checks that the robot's servers answer: tag_follow.py (camera + arm, port 8080) and the drive server
#    (wheels, port 8081). After the robot was switched on they aren't running: this script then starts them over
#    SSH (robot/start_on_robot.sh), and SSH asks for the robot's password.
# 2. Starts the picker. Its window shows the camera: the rag outlined in red, the spill in cyan. Nothing moves
#    until you press SPACE in that window, so place the robot first (rag and spill both in view).
#    Keys in the window: SPACE = next step, a = automatic from now on, r = measure again, q = stop.
# 3. Every run is recorded (pictures + labels) in demo_runs/<date_time>/; see demo_runs/README.md.
#
# The robot's address comes from .robot_ip (saved by connect_robot.sh); if the robot doesn't answer there, this
# script looks for it on the Wi-Fi (connect_robot.sh --find).
# Settings (environment variables): ROBOT (its address), CONDA_ENV (the conda environment, default sam3), or
# PY (a python to use instead).
set -u
cd "$(dirname "$0")" || exit 1
ROBOT=${ROBOT:-$([ -f .robot_ip ] && tr -d ' \r\n' < .robot_ip)}
ROBOT=${ROBOT:-192.168.1.18}
. laptop/find_python.sh
# The models are already downloaded: no internet needed (the lab's zumynet has none). Without these, loading
# SAM asks Hugging Face for file lists first.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1
# conda's base environment can set SSL_CERT_FILE to a file that doesn't exist, which crashes anything that
# opens an https connection
if [ -n "${SSL_CERT_FILE:-}" ] && [ ! -f "$(cygpath -u "$SSL_CERT_FILE" 2>/dev/null || echo "$SSL_CERT_FILE")" ]; then
  unset SSL_CERT_FILE
fi

[ -n "${PY:-}" ] || { echo "Can't find the conda environment $CONDA_ENV (see README.md). Set PY to its python."; exit 1; }
arm_up() { curl -s -m 3 "http://$ROBOT:8080/status" > /dev/null; }
drive_up() {
  curl -s -m 3 "http://$ROBOT:8081/status" | "$PY" -c 'import json, sys; s = json.load(sys.stdin); sys.exit(0 if s.get("odom_age_s") is not None and s["odom_age_s"] < 1 else 1)' 2>/dev/null
}

if ! arm_up || ! drive_up; then
  if ! ping -n 2 -w 1000 "$ROBOT" 2>/dev/null | grep -q "TTL="; then
    echo "The robot doesn't answer at $ROBOT: looking for it."
    ./connect_robot.sh --find || exit 1
    ROBOT=$(tr -d ' \r\n' < .robot_ip)
  fi
  echo "Starting the robot's servers over SSH. Enter the robot's password when asked."
  # one connection: copy the script to /tmp on the robot, then run it there (with no input from this terminal)
  ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new -o HostKeyAlias=ember-turtlebot "ember@$ROBOT" \
    'cat > /tmp/start_on_robot.sh && bash /tmp/start_on_robot.sh < /dev/null' < robot/start_on_robot.sh \
    || { echo "Starting the robot's servers failed (see above)."; exit 1; }
  sleep 2
  arm_up && drive_up || { echo "The robot's servers still don't answer."; exit 1; }
fi

# battery: the wheel board drops out near 11.0 V (odometry is lost mid-run)
curl -s -m 3 "http://$ROBOT:8081/status" | "$PY" -c '
import json, sys
v = json.load(sys.stdin).get("battery_v")
if v is None:
    print("battery: unknown")
elif v < 11.1:
    print(f"battery: {v:.2f} V  LOW: charge it before a full run (the wheels lose odometry near 11.0 V)")
else:
    print(f"battery: {v:.2f} V")'

echo "Starting the picker (loading the models takes about a minute). Place the robot, then press SPACE in its window."
exec "$PY" -u laptop/demo.py --robot "http://$ROBOT:8080" --drive "http://$ROBOT:8081" "$@"
