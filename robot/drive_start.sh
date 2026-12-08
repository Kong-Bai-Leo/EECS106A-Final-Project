#!/bin/bash
# On the robot: start the TurtleBot3 bringup and drive_server.py (port 8081) in a background container,
# tb3drive (ROS_DOMAIN_ID 31). drive_server.py must be in ~/tagfollow. Stop with drive_stop.sh.
# The battery logger is stopped first: it reads the OpenCR over the same serial port as the bringup.
OPENCR=/dev/serial/by-id/usb-ROBOTIS_OpenCR_Virtual_ComPort_in_FS_Mode_FFFFFFFEFFFF-if00
pkill -f powerlog.py && echo "battery logger stopped (the bringup reports the battery now)"
if docker ps -a --format '{{.Names}}' | grep -qx tb3drive; then docker rm -f tb3drive > /dev/null; fi
docker run -d --name tb3drive --net=host --ipc=host --privileged -v /dev:/dev -v "$HOME/tagfollow:/work" \
  -e ROS_DOMAIN_ID=31 -e LDS_MODEL=LDS-01 -e TURTLEBOT3_MODEL=burger tb3-humble \
  bash -c "source /opt/ros/humble/setup.bash; (ros2 launch turtlebot3_bringup robot.launch.py usb_port:=$OPENCR > /work/bringup.log 2>&1 &); exec python3 -u /work/drive_server.py > /work/drive.log 2>&1" > /dev/null
for i in $(seq 1 40); do
  sleep 1
  if curl -s -m 1 localhost:8081/status | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s["odom_age_s"] is not None and s["odom_age_s"] < 1 else 1)' 2>/dev/null; then
    echo "drive server up after $i s: $(curl -s localhost:8081/status)"
    exit 0
  fi
done
echo "no odometry after 40 s. bringup.log:"
tail -25 "$HOME/tagfollow/bringup.log"
echo "drive.log:"
tail -10 "$HOME/tagfollow/drive.log"
exit 1
