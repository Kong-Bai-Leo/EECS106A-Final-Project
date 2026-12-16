#!/usr/bin/env bash
# Tuck the arm: open the gripper (lets go of anything in it), close it again, fold the arm to its rest pose,
# torque off. Run it in Git Bash from anywhere:   ./tuck_arm.sh
# Quit the picker first (q in its window), since both would move the arm. Needs tag_follow.py running on the
# robot (start_picker.sh starts it). The wheels are not moved.
# The robot's address comes from .robot_ip (saved by connect_robot.sh or start_picker.sh).
# Settings (environment variables): ROBOT (its address), PY (a python; it needs no packages).
set -u
cd "$(dirname "$0")" || exit 1
ROBOT=${ROBOT:-$([ -f .robot_ip ] && tr -d ' \r\n' < .robot_ip)}
ROBOT=${ROBOT:-192.168.1.18}
. laptop/find_python.sh                       # the demo's python, else any python
PY=${PY:-$(command -v python || command -v python3)}
[ -n "$PY" ] || { echo "Can't find a python. Set PY to one."; exit 1; }
exec "$PY" -u laptop/tuck_arm.py --robot "http://$ROBOT:8080"
