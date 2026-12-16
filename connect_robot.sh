#!/usr/bin/env bash
# Connect to the robot from this Windows laptop, in Git Bash:
#     ./connect_robot.sh          join the lab Wi-Fi if needed, find the robot, save its address, log in (SSH)
#     ./connect_robot.sh --find   only find the robot and save its address (start_picker.sh does this itself)
#
# From "Robot -- Connect & Install (v3)", Part 1: the robot (Pi host "ubuntu", user ember) joins by itself
#   zumynet   (lab, no internet)   it was last at 192.168.1.202
#   NETGEAR77 (dorm)               it was last at 192.168.1.18
#   Rao       (phone hotspot)
# Addresses come from the router and can change, so the robot is found by its Wi-Fi MAC address (other
# groups' Raspberry Pis on the lab network have similar ones). Its address is saved in .robot_ip next to this
# script; start_picker.sh and tuck_arm.sh read it.
# The first time on zumynet it asks for the Wi-Fi's password (in the setup doc) and saves it in Windows.
# Settings (environment variables): WIFI (the network to join, default zumynet).
set -u
cd "$(dirname "$0")" || exit 1
MAC=d8-3a-dd-58-33-01                 # the robot's Wi-Fi MAC, written as Windows' arp shows it
WIFI=${WIFI:-zumynet}
FIND_ONLY=0
[ "${1:-}" = "--find" ] && FIND_ONLY=1

ssid() { netsh wlan show interfaces | tr -d '\r' | sed -n 's/^ *SSID *: *//p' | head -1; }
alive() { ping -n 2 -w 800 "$1" 2>/dev/null | grep -q "TTL="; }
laptop_ip() {    # this laptop's address on its Wi-Fi adapter
  ipconfig | tr -d '\r' | awk '/adapter .*:$/ {w = ($0 ~ /Wireless LAN adapter/)}
    w && /IPv4 Address/ {sub(/.*: */, ""); sub(/\(Preferred\)/, ""); print; exit}'
}
# Windows' address table of the Wi-Fi adapter only: a VPN adapter (the Berkeley VPN) lists every address too,
# all with one made-up MAC, so the whole table has two entries for the robot's address
wifi_arp() {
  if [ -n "$ME" ]; then arp -a -N "$ME"; else arp -a; fi | tr -d '\r'
}
is_robot() {
  alive "$1" && wifi_arp | awk -v ip="$1" -v mac="$MAC" '$1 == ip && tolower($2) == mac {f = 1} END {exit !f}'
}

# ---- 1. the Wi-Fi: one the robot joins
NET=$(ssid)
case "$NET" in
  zumynet|NETGEAR77|Rao) ;;
  *)
    echo "This laptop is on '${NET:-no Wi-Fi}', which the robot doesn't join. Joining $WIFI..."
    if ! netsh wlan show profiles | tr -d '\r' | grep -q ": $WIFI$"; then
      read -r -s -p "Password of the Wi-Fi $WIFI (in the setup doc): " PW; echo
      PW=$(printf '%s' "$PW" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')
      XML=$(mktemp --suffix=.xml)
      cat > "$XML" <<EOF
<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
  <name>$WIFI</name>
  <SSIDConfig><SSID><name>$WIFI</name></SSID></SSIDConfig>
  <connectionType>ESS</connectionType>
  <connectionMode>manual</connectionMode>
  <MSM><security>
    <authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption><useOneX>false</useOneX></authEncryption>
    <sharedKey><keyType>passPhrase</keyType><protected>false</protected><keyMaterial>$PW</keyMaterial></sharedKey>
  </security></MSM>
</WLANProfile>
EOF
      netsh wlan add profile filename="$(cygpath -w "$XML")" user=current > /dev/null
      rm -f "$XML"
      unset PW
    fi
    netsh wlan connect name="$WIFI" > /dev/null
    for _ in $(seq 1 20); do
      sleep 1
      [ "$(ssid)" = "$WIFI" ] && break
    done
    if [ "$(ssid)" != "$WIFI" ]; then
      echo "Could not join $WIFI (wrong password, or it isn't in range). Join it from the Windows Wi-Fi menu and"
      echo "run this again. To forget the saved password: netsh wlan delete profile name=$WIFI"
      exit 1
    fi
    sleep 4                                            # the router gives this laptop an address
    NET=$WIFI
    ;;
esac
ME=$(laptop_ip)
echo "Wi-Fi: $NET (this laptop: ${ME:-no address yet})"

# ---- 2. the robot: where it was last, then a sweep of this network
case "$NET" in
  zumynet) LAST="192.168.1.202 192.168.1.18" ;;
  *) LAST="192.168.1.18 192.168.1.202" ;;
esac
SAVED=$([ -f .robot_ip ] && tr -d ' \r\n' < .robot_ip)
IP=""
for c in $SAVED $LAST; do
  if is_robot "$c"; then
    IP=$c
    break
  fi
done
if [ -z "$IP" ]; then
  [ -n "$ME" ] || { echo "This laptop has no address on the Wi-Fi."; exit 1; }
  NETP=${ME%.*}
  echo "Not at its last addresses: looking for it on $NETP.1-254 (about 30 s)..."
  for start in 1 65 129 193; do                        # ping everything (fills Windows' address table)
    for i in $(seq "$start" $((start + 63))); do
      [ "$i" -le 254 ] && ping -n 1 -w 600 "$NETP.$i" > /dev/null 2>&1 &
    done
    wait
  done
  for c in $(wifi_arp | awk -v mac="$MAC" 'tolower($2) == mac {print $1}'); do
    if is_robot "$c"; then
      IP=$c
      break
    fi
  done
fi
if [ -z "$IP" ]; then
  echo "The robot isn't on $NET. Is it switched on (it takes about 2 minutes to boot)?"
  echo "If it is on none of its networks: start a hotspot named Rao (see the setup doc), then run this again."
  exit 1
fi
echo "$IP" > .robot_ip
echo "Robot found at $IP (saved in .robot_ip for start_picker.sh and tuck_arm.sh)."
[ "$FIND_ONLY" = 1 ] && exit 0

# ---- 3. log in. HostKeyAlias: the robot's key is remembered under one name, whatever address it has.
echo "Logging in as ember@$IP. The password is in the setup doc. 'exit' logs out."
exec ssh -o StrictHostKeyChecking=accept-new -o HostKeyAlias=ember-turtlebot "ember@$IP"
