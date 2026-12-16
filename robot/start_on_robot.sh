#!/bin/bash
# On the robot: start whatever the demo needs that isn't running yet, and leave running servers alone.
#   tag_follow.py    camera frames and arm moves, port 8080
#   drive_server.py  wheels and odometry, port 8081 (through drive_start.sh: bringup + server in a container)
# start_picker.sh (on the laptop) sends this script over SSH when either server doesn't answer.
# The files must already be in ~/tagfollow on the robot.
CAM=/dev/v4l/by-id/usb-046d_C922_Pro_Stream_Webcam_2F4A9C2F-video-index0
cd ~/tagfollow || { echo "no ~/tagfollow folder on the robot"; exit 1; }

if curl -s -m 2 localhost:8080/status > /dev/null; then
  echo "arm/camera server (tag_follow.py) already running"
else
  pkill -f "python.*camcal.py"                 # the camera calibration tool would hold the camera
  [ -e "$CAM" ] || { echo "camera not found at $CAM; cameras seen:"; ls /dev/v4l/by-id/; exit 1; }
  echo "starting the arm/camera server (tag_follow.py)..."
  setsid nohup ~/arm-venv/bin/python -I ~/tagfollow/tag_follow.py > ~/tagfollow/tag_follow.log 2>&1 < /dev/null &
  for i in $(seq 1 40); do
    sleep 1
    curl -s -m 1 localhost:8080/status > /dev/null && break
  done
  if curl -s -m 2 localhost:8080/status > /dev/null; then
    echo "arm/camera server up after $i s"
  else
    echo "the arm/camera server did not start. tag_follow.log:"
    tail -20 ~/tagfollow/tag_follow.log
    exit 1
  fi
fi

if curl -s -m 2 localhost:8081/status | python3 -c 'import json, sys; s = json.load(sys.stdin); sys.exit(0 if s["odom_age_s"] is not None and s["odom_age_s"] < 1 else 1)' 2>/dev/null; then
  echo "drive server already running"
else
  echo "starting the drive server (bringup + drive_server.py, up to 40 s)..."
  bash ~/tagfollow/drive_start.sh || exit 1
fi
