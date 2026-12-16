#!/bin/bash
# On the robot: stop the wheels, drive_server.py and the bringup, then restart the battery logger.
curl -s -m 2 localhost:8081/stop > /dev/null
docker stop -t 5 tb3drive > /dev/null 2>&1 && docker rm tb3drive > /dev/null 2>&1 && echo "drive container stopped"
if [ -f "$HOME/powerlog/powerlog.py" ] && ! pgrep -f powerlog.py > /dev/null; then
  (setsid nohup python3 "$HOME/powerlog/powerlog.py" > "$HOME/powerlog/powerlog.err" 2>&1 < /dev/null &)
  echo "battery logger restarted"
fi
