#!/usr/bin/env bash
# Full Sim2Sim stack for go2_deploy (Ubuntu 22.04 x86_64, CPU LibTorch).
#
# Usage:
#   bash setup_env.sh              # install everything + compile
#   bash setup_env.sh --deps-only  # install deps, skip compile
#
# After success, run simulation with:  bash run_sim.sh wtw
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="${HOME}"
LIBTORCH_DIR="${HOME_DIR}/libtorch"
UNITREE_SRC="${HOME_DIR}/unitree_sdk2"
UNITREE_PREFIX="/opt/unitree_robotics"
MUJOCO_SRC="${HOME_DIR}/mujoco"
UNITREE_MUJOCO_SRC="${HOME_DIR}/unitree_mujoco"
NPROC="$(nproc)"
DO_BUILD=1

for arg in "$@"; do
  case "$arg" in
    --deps-only) DO_BUILD=0 ;;
    --build) DO_BUILD=1 ;;  # default; kept for compatibility
    *) echo "Unknown arg: $arg (use --deps-only to skip compile)"; exit 1 ;;
  esac
done

have_unitree_cmake() {
  [[ -f "${UNITREE_PREFIX}/lib/cmake/unitree_sdk2/unitree_sdk2Config.cmake" ]] \
    || [[ -f "${UNITREE_PREFIX}/lib/cmake/unitree_sdk2/unitree_sdk2-config.cmake" ]]
}

echo "=============================================="
echo " go2_deploy full env (sim today, real tomorrow)"
echo "=============================================="

echo
echo "==> [1/6] apt packages"
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git wget unzip \
  libyaml-cpp-dev \
  libeigen3-dev \
  libboost-all-dev \
  libspdlog-dev \
  libfmt-dev \
  libglfw3-dev libxinerama-dev libxcursor-dev libxi-dev \
  libgl1-mesa-dev libglu1-mesa-dev \
  libopencv-dev \
  libboost-program-options-dev

echo
echo "==> [2/6] LibTorch (CPU) -> ${LIBTORCH_DIR}"
if [[ ! -d "${LIBTORCH_DIR}" ]]; then
  TMP="$(mktemp -d)"
  cd "${TMP}"
  wget -O libtorch.zip \
    "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.8.0%2Bcpu.zip"
  unzip -q libtorch.zip
  mv libtorch "${LIBTORCH_DIR}"
  # MUST leave TMP before deleting it, otherwise later git/cd fails with
  # "Unable to read current working directory"
  cd "${ROOT}"
  rm -rf "${TMP}"
else
  echo "    skip: already exists"
fi
cd "${ROOT}"

clone_github() {
  # clone_github <github_https_url> <dest_dir>
  local url="$1"
  local dest="$2"
  local mirrors=(
    "${url}"
    "https://ghproxy.net/${url}"
    "https://mirror.ghproxy.com/${url}"
    "https://gitclone.com/github.com/${url#https://github.com/}"
  )
  local m
  for m in "${mirrors[@]}"; do
    echo "    trying: ${m}"
    if git clone --depth 1 "${m}" "${dest}"; then
      return 0
    fi
    rm -rf "${dest}"
    sleep 1
  done
  # last resort: zipball (prefer codeload; more reliable than git RPC in China)
  local repo_path="${url#https://github.com/}"
  repo_path="${repo_path%.git}"
  local zip_urls=(
    "https://codeload.github.com/${repo_path}/zip/refs/heads/main"
    "https://codeload.github.com/${repo_path}/zip/refs/heads/master"
    "https://ghproxy.net/https://codeload.github.com/${repo_path}/zip/refs/heads/main"
    "https://ghproxy.net/https://codeload.github.com/${repo_path}/zip/refs/heads/master"
  )
  local TMPZIP
  TMPZIP="$(mktemp -d)"
  cd "${TMPZIP}"
  for m in "${zip_urls[@]}"; do
    echo "    trying zip: ${m}"
    if wget -O repo.zip --timeout=90 "${m}" && unzip -q repo.zip; then
      local extracted
      extracted="$(find . -mindepth 1 -maxdepth 1 -type d | head -1)"
      mv "${extracted}" "${dest}"
      cd "${ROOT}"
      rm -rf "${TMPZIP}"
      return 0
    fi
    rm -f repo.zip
  done
  cd "${ROOT}"
  rm -rf "${TMPZIP}"
  echo "ERROR: cannot download ${url} (network/TLS). Try VPN or manual zip."
  return 1
}

echo
echo "==> [3/6] unitree_sdk2 -> ${UNITREE_PREFIX}"
if ! have_unitree_cmake; then
  # remove incomplete clone from a previous failed run
  if [[ -d "${UNITREE_SRC}" && ! -d "${UNITREE_SRC}/.git" ]]; then
    rm -rf "${UNITREE_SRC}"
  fi
  if [[ -d "${UNITREE_SRC}/.git" ]] && [[ ! -f "${UNITREE_SRC}/CMakeLists.txt" ]]; then
    rm -rf "${UNITREE_SRC}"
  fi
  if [[ ! -d "${UNITREE_SRC}" ]]; then
    clone_github "https://github.com/unitreerobotics/unitree_sdk2.git" "${UNITREE_SRC}"
  fi
  mkdir -p "${UNITREE_SRC}/build"
  cd "${UNITREE_SRC}/build"
  cmake .. -DCMAKE_INSTALL_PREFIX="${UNITREE_PREFIX}"
  sudo make install -j"${NPROC}"
else
  echo "    skip: already installed"
fi
cd "${ROOT}"

# Prefer GCC>=10 for MuJoCo (abseil). Default system gcc may still be 9.
if [[ -x /usr/bin/g++-11 && -x /usr/bin/gcc-11 ]]; then
  export CC=/usr/bin/gcc-11
  export CXX=/usr/bin/g++-11
elif [[ -x /usr/bin/g++-12 && -x /usr/bin/gcc-12 ]]; then
  export CC=/usr/bin/gcc-12
  export CXX=/usr/bin/g++-12
fi
echo "    C/C++ compiler: ${CC:-gcc} / ${CXX:-g++}"

echo
echo "==> [4/6] MuJoCo (system install)"
if [[ ! -f /usr/local/include/mujoco/mujoco.h ]]; then
  if [[ ! -d "${MUJOCO_SRC}" ]]; then
    clone_github "https://github.com/google-deepmind/mujoco.git" "${MUJOCO_SRC}"
  fi
  # wipe failed / GCC9 build tree
  rm -rf "${MUJOCO_SRC}/build"
  mkdir -p "${MUJOCO_SRC}/build"
  cd "${MUJOCO_SRC}/build"
  cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC:-gcc}" \
    -DCMAKE_CXX_COMPILER="${CXX:-g++}"
  make -j"${NPROC}"
  sudo make install
  sudo ldconfig
else
  echo "    skip: /usr/local/include/mujoco already present"
fi
cd "${ROOT}"

echo
echo "==> [5/6] unitree_mujoco (physics sim) -> ${UNITREE_MUJOCO_SRC}"
if [[ ! -d "${UNITREE_MUJOCO_SRC}" ]]; then
  clone_github "https://github.com/lupinjia/unitree_mujoco.git" "${UNITREE_MUJOCO_SRC}"
fi
mkdir -p "${UNITREE_MUJOCO_SRC}/simulate/build"
cd "${UNITREE_MUJOCO_SRC}/simulate/build"
cmake .. \
  -DCMAKE_C_COMPILER="${CC:-gcc}" \
  -DCMAKE_CXX_COMPILER="${CXX:-g++}"
make -j"${NPROC}"
cd "${ROOT}"

if [[ "${DO_BUILD}" -eq 1 ]]; then
  echo
  echo "==> [6/6] compile go2_deploy"
  mkdir -p "${ROOT}/build"
  cd "${ROOT}/build"
  cmake .. -DCMAKE_PREFIX_PATH="${LIBTORCH_DIR}" \
    -DCMAKE_C_COMPILER="${CC:-gcc}" \
    -DCMAKE_CXX_COMPILER="${CXX:-g++}"
  make -j"${NPROC}"
else
  echo
  echo "==> [6/6] skip go2_deploy compile (--deps-only)"
fi

echo
echo "=============================================="
echo " DONE"
echo "=============================================="
echo
echo "【今天 · 仿真 Sim2Sim】"
echo "  方式 A（推荐）:"
echo "    cd ${ROOT} && bash run_sim.sh wtw"
echo "    # 或: bash run_sim.sh ts"
echo "    # 或: bash run_sim.sh simple_rl"
echo
echo "  方式 B（两个终端手动）:"
echo "    # 终端1"
echo "    cd ${UNITREE_MUJOCO_SRC}/simulate/build && ./unitree_mujoco"
echo "    # 终端2"
echo "    cd ${ROOT}/build && ./go2_deploy wtw"
echo
echo "  摇杆: L1+R1=Sit  L1+R2=Stand  L1+A=Ctrl  L1+Y=Stop"
echo
echo "【明天 · 真机】"
echo "    ifconfig   # 记下网口名，例如 eth0"
echo "    cd ${ROOT}/build && ./go2_deploy wtw eth0"
echo
