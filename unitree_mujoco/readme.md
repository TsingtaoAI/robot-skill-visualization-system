
# Introdution

The architecture is the same as the original [unitree_sdk2](https://github.com/unitreerobotics/unitree_mujoco)

## Additional Dependencies

- [opencv 4.12.0](https://github.com/opencv/opencv/tree/4.12.0)
- [mujoco 3.2.7](https://github.com/google-deepmind/mujoco/tree/3.2.7)

## Features

- Add support for Yahboom USB wireless joystick and betop USB joystick (C++)

  Added joystick mapping code (simulate/src/physics_joystick.h) according to the proxy of [Yahboom USB Wireless Joystick](https://yahboom.com/study_module/PS2) and betop USB joystick

  Change the `joystick_type` in `simulate/config.yaml` to other values if you want to use joystick of other types

- **Keyboard → wireless_remote** (no USB pad required)

  Set `joystick_type: "keyboard"` (default) or `use_joystick: 0`. Focus the MuJoCo window:

  | Key | Equivalent |
  |-----|------------|
  | Enter | START |
  | Q | L1 (hold) |
  | Q+Z | Sit (L1+R1) |
  | Q+X | Stand (L1+R2) |
  | Q+C | Ctrl (L1+A) |
  | Q+V | Stop (L1+Y) |
  | WASD | linear vel |
  | J/L | yaw |

  Space still pauses/resumes MuJoCo (not used for START).

- Add support for depth image accessing through both Python and C++ API

  Through calling mujoco API and adding camera element in `go2.xml` we can obtain the depth image from mujoco.

  The processed depth image is published to a dds topic named "rt/depthimage" using cyclonedds.

- Press `Enter` to track base_link of the robot, press `Esc` to use free camera

## Demo

![](https://github.com/lupinjia/demo_imgs/blob/master/unitree_mujoco_demo.gif)