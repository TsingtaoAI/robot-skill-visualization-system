#!/usr/bin/env bash
# Compile only. No sudo, service startup, camera access or robot commands.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "usage: bash ops/build_native.sh STAGING_DIRECTORY UNITREE_SDK2_PREFIX" >&2
  exit 2
fi
staged=$(realpath -- "$1")
sdk=$(realpath -- "$2")
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
test "$(uname -m)" = aarch64
test -f "$staged/slam2d_ws/sec_camera/capture.py"
test -f "$staged/person_runtime/camera.env"
test -f "$sdk/include/unitree/robot/go2/video/video_client.hpp"
cd "$root"
for util in g++ pkg-config; do command -v "$util" >/dev/null; done
pkg-config --exists opencv4 realsense2
scratch=$(mktemp -d "$staged/.build.XXXXXXXX")
cuda=/usr/local/cuda
common=(-std=c++17 -O2 -pthread)
read -r -a cv <<<"$(pkg-config --cflags --libs opencv4)"
read -r -a rs <<<"$(pkg-config --cflags --libs realsense2)"
gpu=(-I"$cuda/include" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lnvinfer -lcudart)
third="$sdk/thirdparty"
libpaths="$sdk/lib:$sdk/lib/aarch64:$third/lib/aarch64:/home/unitree/cyclonedds_ws/install/cyclonedds/lib"
g++ "${common[@]}" sec_console/camera_sample.cpp \
  -I"$sdk/include" -I"$third/include" -I"$third/include/ddscxx" -I"$sdk/include/ddscxx" \
  -L"$sdk/lib" -L"$sdk/lib/aarch64" -L"$third/lib/aarch64" \
  -L/home/unitree/cyclonedds_ws/install/cyclonedds/lib -Wl,-rpath,"$libpaths" \
  -lunitree_sdk2 -lddscxx -lddsc -o "$scratch/camera_sample"
g++ "${common[@]}" sec_person/robot/worker.cpp "${cv[@]}" "${rs[@]}" "${gpu[@]}" -o "$scratch/worker"
g++ "${common[@]}" sec_person/robot/image_worker.cpp "${cv[@]}" "${gpu[@]}" -o "$scratch/image_worker"
for app in worker image_worker camera_sample; do
  deps=$(ldd "$scratch/$app")
  if grep -q 'not found' <<<"$deps"; then echo "$deps" >&2; exit 1; fi
done
install -m 0755 "$scratch/camera_sample" "$staged/slam2d_ws/sec_camera/"
install -m 0755 "$scratch/worker" "$scratch/image_worker" "$staged/person_runtime/"
echo "Native binaries compiled and linked in the staging directory."

