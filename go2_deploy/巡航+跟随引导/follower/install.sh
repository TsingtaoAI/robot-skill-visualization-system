#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
ROOT=$(pwd -P)
case "$ROOT" in *:*|*" "*) echo "解压路径请避免空格和冒号"; exit 2;; esac
test "$(uname -m)" = aarch64 || { echo "仅适用于 Jetson Linux ARM64"; exit 2; }
test "$(id -un)" = unitree || { echo "请用机载 unitree 普通账号安装"; exit 2; }
/usr/bin/python3 -I -c "import sys; assert sys.version_info[:2]==(3,8), 'need system Python 3.8'"
if [ -e robot/runtime/trajectory_active.json ] || [ -f robot/.installed ]; then
  echo "目录已经使用，请解压到新目录。复查时执行 bash check.sh"
  exit 2
fi
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --system-gpu ]; }; then
  echo "bash install.sh [--system-gpu]"
  exit 2
fi
# The compact edition defaults to the existing system-GPU installation path.
# Optional archive files are checked again by tools/gpu.py before use.
if [ "$#" -eq 0 ]; then
  shopt -s nullglob
  packed=(deps/jetson-libs/lib*.gz)
  shopt -u nullglob
  if [ "${#packed[@]}" -eq 0 ]; then
    set -- --system-gpu
  elif [ "${#packed[@]}" -ne 11 ]; then
    echo "Incomplete optional Jetson library set. Verify the add-on before installing." >&2
    exit 2
  fi
fi
if [ "$#" -eq 1 ]; then
  echo "Compact edition: using Jetson system inference libraries."
else
  echo "Compact edition: using optional private inference libraries."
fi
echo "1/4 核对完整性"
sha256sum --check --quiet SHA256SUMS
unset PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p robot/runtime /home/unitree/nav_thesis_sec/person_runtime /home/unitree/nav_thesis_sec/slam2d_ws/live_sessions
echo "2/4 解压私有运行环境"
tar -xzf deps/python-aarch64.tar.gz -C robot
tar -xzf deps/gate-arm64.tar.gz -C robot
chmod u+x robot/native/infer robot/native/rgbd_capture
if [ "$#" -eq 0 ]; then
  /usr/bin/python3 -I -B tools/gpu.py
fi
echo "3/4 安装离线 wheel"
robot/python/bin/python3 -I -B -m pip install --no-index --no-cache-dir --no-compile --disable-pip-version-check --no-deps --quiet --force-reinstall deps/py311-arm64/*.whl
echo "4/4 离线自检"
bash check.sh
touch robot/.installed
echo "安装完成。请按 README 配置前置 D435i。当前运动关闭。"

