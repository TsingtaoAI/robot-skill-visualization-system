#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
ROOT=$(pwd -P)
R="$ROOT/robot"
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD CYCLONEDDS_URI CYCLONEDDS_HOME
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$R/runtime/selftest-cache"
mkdir -p "$XDG_CACHE_HOME"
(
  cd "$R/gate"
  export LD_LIBRARY_PATH="$R/dds/lib:$R/libs" PYTHONPATH="$R/gate:$R/py38"
  /usr/bin/python3 -S -B - <<'PY'
import numpy, cyclonedds, unitree_sdk2py
from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_,LowState_
from unitree_sdk2py.go2.sport.sport_client import SportClient
from sec_slam2d import nav_gate, onboard_guest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pathlib
root=pathlib.Path.cwd().parent
for mod in (numpy,cyclonedds,unitree_sdk2py,nav_gate):
    pathlib.Path(mod.__file__).resolve().relative_to(root)
print('SDK / DDS imports OK. No DDS initialization.')
PY
)
(
  cd "$R"
  python/bin/python3 -I -B -m pip check
  python/bin/python3 -E -s -B -m unittest test_core test_control test_cv_predictor test_paper_runtime test_preview_datagrams
  python/bin/python3 -E -s -B "$ROOT/tools/check_native.py"
)
/usr/bin/python3 -I -B serve.py --check
echo "离线验证通过。未打开相机，未连接运动接口。"

