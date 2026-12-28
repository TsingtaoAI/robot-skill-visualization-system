# Installation and commissioning

[Overview](../README.md) · [Source map](SOURCE_MAP.md) · [Field checks](FIELD_CHECKS.md)

This procedure covers a **fresh installation** on a compatible Go2. The commands use Bash. Run each block on the named host and check the result before proceeding. The example assumes both hosts have an extracted copy at `~/Go2-Studio`. Keep the nested Jetson ZIP intact.

> **Existing installation**  
> Stop active tasks and have the operator confirm the Go2 is stationary. Back up the workstation data, service files, robot applications, maps and local configuration. If the target directories or user services already exist, review them with the system owner before switching versions. The steps below deliberately avoid overwriting a running installation.

## 1. Check the equipment

| Component | Reference environment |
| --- | --- |
| Workstation | Ubuntu x86-64, CPython 3.11 with venv and pip, OpenSSH client, systemd user session, modern browser |
| Onboard computer | Jetson Orin Nano 8GB, Ubuntu 20.04 aarch64, L4T 35.3.1, glibc 2.31, system Python 3.8. Preserve the system interpreter. |
| Inference | CUDA 11.4, TensorRT 8.5.2, cuDNN 8.6, TBB and matching JetPack drivers. An engine built on another platform may need rebuilding. |
| ROS and navigation | ROS 2 Foxy, Cyclone DDS, `rmw_cyclonedds_cpp`, `pointcloud_to_laserscan`, SLAM Toolbox, Nav2 AMCL, planner, controller, recoveries, costmaps, lifecycle support, NavFn and DWB |
| Robot and sensors | Go2 with compatible firmware and motion access, Unitree SDK2 for C++ and Python, body network on `eth0`, LiDAR, built-in front camera and USB RealSense D435i |
| Build tools | G++ with C++17, GCC, pkg-config, OpenCV 4, librealsense2, CUDA and TensorRT headers and libraries. Jetson Python must import ROS messages, NumPy, SciPy, PyYAML and OpenCV. |
| Audio | USB speaker, ALSA `aplay` and `amixer`. The receiver expects `plughw:MCP01,0`. Confirm the device and mixer names before playback. |

The hardware interface uses DDS domain 0. Local mapping and navigation use ROS domain 164. Paths under `/home/unitree`, `/opt/ros/foxy` and `/home/unitree/cyclonedds_ws/install` are part of this build. A different account, ROS distribution or interface name requires a deployment review.

### Included in the compact edition

| Location | What it supplies |
| --- | --- |
| `external/Go2-Follow-Jetson-ARM64-compact.zip` | 500,265,154 bytes. The pinned Jetson following runtime, model weights, ONNX files, TensorRT engines, private Python environment, solver, native tools, RealSense runtime and license notices. Reception reuses its vision models. |
| `external/workstation/` | 21 hashed Linux wheels matching `requirements-workstation.lock`. The directory includes alternate compatible Pillow builds. |
| `external/voice/` | 14 hashed wheels for the independent Piper environment, matched to `requirements-voice.lock`. |

The compact edition uses the inference libraries already installed on the Jetson. It retains all application modules and models. Install the base OS, ROS, drivers and SDK development environment separately. Allow at least 10 GB for the Jetson following package alone, with additional space for this delivery, builds, maps and logs.

### Supplied by the site

- The actual Jetson private IPv4 address, D435i serial number, verified SSH host fingerprint and authorized workstation login key.
- For speech, the matching files `zh_CN-huayan-medium.onnx` and `zh_CN-huayan-medium.onnx.json`. Obtain them through an authorized channel. These files are supplied separately.
- For cloud-assisted tasks, an approved Qwen endpoint, a compatible vision model and service credentials. Confirm the organization's image-handling policy before enabling these requests.
- Site maps, visitor registrations, waypoints and the appropriate local operating procedures.

## 2. Verify the extracted folder

Run on each host before configuration. First compare the outer ZIP's SHA-256 with the value received from the sender through a trusted channel. The inner manifest checks individual extracted files.

```bash
cd ~/Go2-Studio
python3 -B ops/verify_delivery.py
```

Expect an `OK` result. Keep a clean copy for future comparisons. The verifier reports changed or missing files listed in the manifest and ignores new local files. The compact ZIP contains no Git history, so the Git-index audit in `ops/check_tree.py` is unnecessary here.

## 3. Prepare the Jetson

Log in as `unitree`. Confirm that the system and development files are present. Use the camera's actual serial number, including any leading zeros.

```bash
cd ~/Go2-Studio
ARCHIVE="$PWD/external/Go2-Follow-Jetson-ARM64-compact.zip"
read -rp 'D435i serial > ' GO2_SERIAL
read -rp 'Absolute Unitree SDK2 directory > ' SDK_ROOT
uname -m
/usr/bin/python3 -V
source /opt/ros/foxy/setup.bash
source /home/unitree/cyclonedds_ws/install/local_setup.bash
/usr/bin/python3 -c 'import rclpy, numpy, scipy, yaml, cv2, unitree_sdk2py'
pkg-config --modversion opencv4 realsense2
test -f "$SDK_ROOT/include/unitree/robot/go2/video/video_client.hpp"
aplay -l
/usr/bin/python3 -B ops/assets.py check "$ARCHIVE"
```

Expect `aarch64`, Python 3.8 and a verified archive. Correct any missing imports, headers or libraries before compiling. The runtime archive is tied to the following source in this release.

### Stage and compile

```bash
cd ~/Go2-Studio
/usr/bin/python3 -B ops/assets.py jetson "$ARCHIVE"
/usr/bin/python3 -B ops/stage_robot.py --serial "$GO2_SERIAL" --target "$HOME/go2-staging" --follow "$HOME/Go2-Follow"
bash ops/build_native.sh "$HOME/go2-staging" "$SDK_ROOT"
```

The first command extracts `~/Go2-Follow` and verifies the archived files. The staging script prepares `slam2d_ws` and `person_runtime` with the application modules, camera serial and two engines. The compiler builds `camera_sample`, `worker` and `image_worker` and checks their shared libraries.

### Choose the runtime libraries

**Standard installation.** If the Jetson has the listed CUDA, TensorRT, cuDNN and TBB libraries, skip the optional archive. The `bash install.sh` command below selects the system libraries automatically. Use `bash install.sh --system-gpu` to select them explicitly.

**Optional private libraries for following.** If a compatible Jetson needs application-local copies, request `Go2-Studio-v1.0.0-rc.1-jetson-libs.zip` from the sender. The archive supplies 11 files for the following process. The JetPack drivers, headers and system libraries required by the native build must still be available. A different JetPack version may require rebuilding the engines.

Copy the optional ZIP into the `unitree` home directory. Check its SHA-256 against `bbbb7a56c72a24d81420e111eea2e54692f1bbcc1c6a98633c2f61bcbd1cb0d3`. On a fresh deployment, run the following block **after** `ops/assets.py jetson` and **before** the first `bash install.sh`. Stop if any check fails.

```bash
(
  cd "$HOME" &&
  unzip -n Go2-Studio-v1.0.0-rc.1-jetson-libs.zip &&
  sha256sum --check Go2-Studio-Library-Notices/SHA256SUMS
)
```

When all 11 files are present, the installer verifies and extracts the private copies under `~/Go2-Follow/robot/native/jetson`. A partial set stops installation. Keep the included license notices with the archive.

### Place the application and install the runtime

For a new installation, put the core tree in place **before** running the following installer. The installer creates a shared session directory. If the move fails, do not run the next command.

```bash
test ! -e "$HOME/nav_thesis_sec" && mv -T -n "$HOME/go2-staging" "$HOME/nav_thesis_sec"
test -x "$HOME/nav_thesis_sec/person_runtime/worker"
test -x "$HOME/nav_thesis_sec/slam2d_ws/sec_camera/camera_sample"
(cd "$HOME/Go2-Follow" && bash install.sh)
```

Use the installer in the extracted `~/Go2-Follow` tree. The source subdirectory `follower/` holds code and manifests for review. The runtime contains the compiled libraries required by the installer.

### Start the on-demand observer

Check for a previously installed service with the same name. On a clean system, run the following as the normal user.

```bash
cd ~/Go2-Studio
mkdir -p ~/.config/systemd/user
cp -n ops/go2-observer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start go2-observer.service
systemctl --user status go2-observer.service --no-pager
test -S "$HOME/nav_thesis_sec/person_runtime/observer.sock"
```

The service owns the local observation socket and opens the rear camera on demand. Check the socket and user session after a reboot. This procedure starts services for this session and does not configure unattended operation.

## 4. Prepare the Ubuntu workstation

The two environments below keep the main application and speech service independent. The full delivery supplies wheels for Linux x86-64 and CPython 3.11. Do not install these on the Jetson.

```bash
cd ~/Go2-Studio
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links=external/workstation --require-hashes -r requirements-workstation.lock
.venv/bin/python -m pip check
python3.11 -m venv sec_voice/.venv
sec_voice/.venv/bin/python -m pip install --no-index --find-links=external/voice --require-hashes -r requirements-voice.lock
sec_voice/.venv/bin/python -m pip check
mkdir -p sec_voice/voices
.venv/bin/python -B ops/assets.py workstation external/Go2-Follow-Jetson-ARM64-compact.zip
```

Both dependency checks should report no broken requirements. The extraction command places the OSNet registration model in `_person_runtime/`. Copy the two authorized voice files into `sec_voice/voices/` before testing speech.

### Configure the connection

Use a plain absolute installation path without spaces. Enter the same camera serial used on the Jetson.

```bash
cd ~/Go2-Studio
read -rp 'Jetson private IPv4 > ' GO2_IP
read -rp 'D435i serial > ' GO2_SERIAL
.venv/bin/python -B ops/configure.py --ip "$GO2_IP" --serial "$GO2_SERIAL"
```

1. Add the exact `Include` line printed by the command at the top of the workstation's `~/.ssh/config`, ahead of other `Host` rules. Resolve any pre-existing `sec-go2` alias first.
2. Have the device administrator authorize the login key for `unitree`. Verify the Jetson fingerprint out of band and register the trusted host key under the alias `sec-go2`. The generated configuration uses strict host-key checking and batch mode.
3. Confirm that the alias points to the intended Jetson. If the checks fail, correct the connection before starting services.

```bash
ssh -G sec-go2 | grep -E '^(hostname|user|hostkeyalias) '
ssh -o BatchMode=yes sec-go2 'test -d /home/unitree/nav_thesis_sec/slam2d_ws && test -S /home/unitree/nav_thesis_sec/person_runtime/observer.sock'
```

The configuration script generates local console, voice, inspection and VLM settings, a private web token and seven service definitions. It preserves existing configuration. Review any conflicting units before installing them. Change addresses from the connection page only when no task is active.

### Open the console

```bash
cd ~/Go2-Studio
mkdir -p ~/.config/systemd/user
cp -n sec_console/data/systemd/go2-* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start go2-workstation.target
systemctl --user list-units 'go2-*'
```

On the workstation, open `sec_console/data/server.json` privately and use the complete `url` value in a browser. The URL contains a local access token. Do not forward it, paste it into a ticket or include it in screenshots.

| Local port | Purpose |
| --- | --- |
| 8902 | Console, maps, navigation, logs and `/follow` |
| 8903 | Built-in front camera |
| 8904 and 8906 | Voice service and Piper engine |
| 8905 | Inspection |
| 8910 | Registration, recognition, reception and guidance |
| 8912 | Live LiDAR viewer |
| 8918 | Motor temperature dashboard on the workstation loopback address |

The console binds to the workstation's loopback address by default. The robot connection is independent of the browser's URL. The three-dimensional LiDAR display visualizes live data while navigation uses a two-dimensional occupancy grid.

## 5. Commission the cameras

### Reception and guidance

Mount the D435i toward the rear. Test the built-in front camera and rear RGB-D observation separately, with the robot stationary. Verify front-camera confirmation, rear identity handover, depth and invalid-depth handling. Configure the registration and inspection cloud services separately. The registration service uses a compatible HTTPS endpoint, while the inspection client appends its multimodal route to the configured native API base.

### Person following

Stop reception, guidance, navigation and localization. Confirm the camera and motion controller are free. Mount the D435i horizontally facing forward. Measure its physical offsets against the robot body. The supplied template assumes approximately 0.30 m forward offset. Binding the camera intrinsics cannot verify the mounting direction.

On the Jetson, verify the runtime and register the actual serial. The serial command leaves motion disabled.

```bash
cd ~/Go2-Follow
bash check.sh
LD_LIBRARY_PATH="$PWD/robot/libs" /usr/bin/python3 -I -B tools/list_cameras.py
read -rp 'Forward-facing D435i serial > ' GO2_SERIAL
robot/python/bin/python3 -E -s -B tools/setup_camera.py --serial "$GO2_SERIAL"
```

![The actual following panel in its idle state. The observation button is available while the movement buttons are disabled.](figures/follow.png)

*Idle view. The left panel controls observation. The right panel controls following motion.*

In the main console open **人物跟随** and choose **启动观察**. With a consenting participant about two metres ahead, select their box. Check that the box follows the correct person, the displayed depth is credible and left and right agree with the scene. Choose **结束观察** and wait for camera release. Then bind the intrinsics from that completed session.

```bash
cd ~/Go2-Follow
robot/python/bin/python3 -E -s -B tools/setup_camera.py --bind
bash check.sh
```

**Stop here for stationary acceptance.** The next step grants persistent permission for motion. Only a trained operator at the robot should perform it after completing the stationary checks, confirming the forward mount and clearing a level test area. Keep the physical remote ready.

For a supervised motion test, use `robot/python/bin/python3 -E -s -B tools/setup_camera.py --bind --front-confirmed --enable-motion` from `~/Go2-Follow`. If the tool requires a fresh observation, repeat the stationary observation and finish it before binding. Open the console, select the person again, verify the depth, and use **开始跟随** only when ready for movement.

To end the test, request **停止跟随**, verify that the robot has stopped, then choose **结束观察**. Restore observation-only operation with `robot/python/bin/python3 -E -s -B tools/setup_camera.py --disable-motion`. Repeat the calibration checks after a mount change.

## 6. Shutdown and rollback

First request a task stop. Have the on-site operator confirm a stationary robot and take control. If the interface is unresponsive, use the physical remote. Then run `systemctl --user stop go2-workstation.target` on the workstation and `systemctl --user stop go2-observer.service` on the Jetson. These commands stop services after the robot has stopped.

For a rollback, preserve the diagnostics, restore the matching application, units, settings and compatible site data from backup, and reload the user service definitions. Recheck the SSH identity, camera direction, observation and stationary localization before any motion. Keep site records and credentials outside the delivery archive.
