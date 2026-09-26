#!/usr/bin/env bash
# One-shot: enp2s0 static IP → scp autonomy nav → rebuild on Jetson (wired 192.168.123.18)
set -euo pipefail

PASS="${GO2_SUDO_PASS:-caiyuanqiangzuyijiaqin886778}"
IFACE="${GO2_WIRE_IFACE:-enp2s0}"
PC_IP="${GO2_WIRE_PC_IP:-192.168.123.99}"
DOG_HOST="${GO2_JETSON_HOST:-192.168.123.18}"
DOG_USER="${GO2_JETSON_USER:-unitree}"
DOG="${DOG_USER}@${DOG_HOST}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new)
SCP=(scp -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new)

ensure_ip() {
  if ip -4 addr show "$IFACE" 2>/dev/null | grep -q "${PC_IP}/"; then
    return 0
  fi
  printf '%s\n' "$PASS" | sudo -S -p '' bash -c \
    "ip link set ${IFACE} up; ip addr flush dev ${IFACE}; ip addr add ${PC_IP}/24 dev ${IFACE}; ip link set ${IFACE} up"
}

echo "[wire] ensure ${IFACE}=${PC_IP}/24"
ensure_ip
ip -4 -br addr show "$IFACE"
ping -c 1 -W 2 "$DOG_HOST" >/dev/null
echo "[wire] ping ${DOG_HOST} OK"

echo "[wire] inspect dog ~/go2_deploy"
"${SSH[@]}" "$DOG" 'hostname; uname -m; wc -l ~/go2_deploy/include/param/cfg.hpp ~/go2_deploy/include/user_controller.hpp; pgrep -ax go2_deploy || echo no-agent'

echo "[wire] stop agent if running"
"${SSH[@]}" "$DOG" 'pkill -x go2_deploy 2>/dev/null || true; sleep 1; mkdir -p ~/go2_deploy_upload_tmp ~/go2_deploy_bak_nav ~/go2_deploy/params/autonomy_paths; pgrep -x go2_deploy || echo STOPPED'

echo "[wire] upload autonomy nav sources from ${SRC}"
"${SCP[@]}" \
  "$SRC/include/nav_autonomy_planner.hpp" \
  "$SRC/include/nav_planner.hpp" \
  "$SRC/include/nav_sensors.hpp" \
  "$SRC/params/nav_config.yaml" \
  "$SRC/include/param/cfg.hpp" \
  "$SRC/include/user_controller.hpp" \
  "$DOG:~/go2_deploy_upload_tmp/"

"${SCP[@]}" -r \
  "$SRC/params/autonomy_paths/startPaths.ply" \
  "$SRC/params/autonomy_paths/pathList.ply" \
  "$SRC/params/autonomy_paths/correspondences.txt" \
  "$DOG:~/go2_deploy/params/autonomy_paths/"

echo "[wire] install into ~/go2_deploy"
"${SSH[@]}" "$DOG" '
set -e
cp -a ~/go2_deploy/include/nav_planner.hpp ~/go2_deploy/include/nav_sensors.hpp ~/go2_deploy/params/nav_config.yaml ~/go2_deploy_bak_nav/ || true
cp -a ~/go2_deploy/include/param/cfg.hpp ~/go2_deploy/include/user_controller.hpp ~/go2_deploy_bak_nav/ || true
cp ~/go2_deploy_upload_tmp/nav_autonomy_planner.hpp ~/go2_deploy/include/
cp ~/go2_deploy_upload_tmp/nav_planner.hpp ~/go2_deploy/include/
cp ~/go2_deploy_upload_tmp/nav_sensors.hpp ~/go2_deploy/include/
cp ~/go2_deploy_upload_tmp/cfg.hpp ~/go2_deploy/include/param/
cp ~/go2_deploy_upload_tmp/user_controller.hpp ~/go2_deploy/include/
cp ~/go2_deploy_upload_tmp/nav_config.yaml ~/go2_deploy/params/
grep -E "path_folder|nav_speed|autonomy" ~/go2_deploy/params/nav_config.yaml | head -8
test -f ~/go2_deploy/include/nav_autonomy_planner.hpp
test -f ~/go2_deploy/params/autonomy_paths/correspondences.txt
test "$(grep -c AutonomyNavPlanner ~/go2_deploy/include/user_controller.hpp)" -ge 1
echo FILES_OK
'

echo "[wire] rebuild on Jetson (may take a few minutes)"
"${SSH[@]}" "$DOG" '
set -e
cd ~/go2_deploy/build
cmake --build . -j"$(nproc)" --target go2_deploy
ls -l go2_deploy
grep -a path_folder ../params/nav_config.yaml | head -3
echo BUILD_OK
'

echo "[wire] done. Start with: cd ~/go2_deploy && bash run_real.sh agent eth0"
echo "      or from PC: GO2_JETSON_HOST=${DOG_HOST} bash /home/dell/genesis/go2_agent_cmd.sh start"
