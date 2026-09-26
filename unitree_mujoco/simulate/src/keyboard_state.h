#pragma once

#include <atomic>
#include <iostream>
#include <GLFW/glfw3.h>

// Shared keyboard → Unitree wireless_remote mapping.
// MuJoCo window must be focused. Updated from GLFW key callback (press/release).
//
// Layout (go2_deploy equivalents):
//   Enter     → START
//   Q         → L1 (hold as modifier)
//   Z         → R1   (with Q: Sit)
//   X         → R2   (with Q: Stand)
//   C         → A    (with Q: Ctrl)
//   V         → Y    (with Q: Stop)
//   W/S       → ly   (forward / back)
//   A/D       → lx   (left / right)
//   J/L       → rx   (yaw)
//
// Note: Space is NOT mapped (MuJoCo uses it to pause/run).

namespace unitree_keyboard
{

struct State
{
  std::atomic<bool> start{false};
  std::atomic<bool> l1{false};
  std::atomic<bool> r1{false};
  std::atomic<bool> r2{false};
  std::atomic<bool> a{false};
  std::atomic<bool> y{false};
  std::atomic<bool> w{false};
  std::atomic<bool> s{false};
  std::atomic<bool> a_strafe{false};
  std::atomic<bool> d{false};
  std::atomic<bool> j{false};
  std::atomic<bool> l{false};
  std::atomic<bool> gait_next{false}; // '1' → R1 alone (WTW gait+)
  std::atomic<bool> gait_prev{false}; // '2' → R2 alone (WTW gait-)
  std::atomic<bool> b{false};         // 'B' → B (nav start/stop)
  std::atomic<bool> x{false};         // 'G' → X (nav set goal)
  std::atomic<bool> up{false};
  std::atomic<bool> down{false};
  std::atomic<bool> left{false};
  std::atomic<bool> right{false};
};

inline State &global()
{
  static State s;
  return s;
}

inline bool IsControlKey(int key)
{
  switch (key)
  {
  case GLFW_KEY_ENTER:
  case GLFW_KEY_KP_ENTER:
  case GLFW_KEY_Q:
  case GLFW_KEY_Z:
  case GLFW_KEY_X:
  case GLFW_KEY_C:
  case GLFW_KEY_V:
  case GLFW_KEY_W:
  case GLFW_KEY_S:
  case GLFW_KEY_A:
  case GLFW_KEY_D:
  case GLFW_KEY_J:
  case GLFW_KEY_L:
  case GLFW_KEY_1:
  case GLFW_KEY_2:
  case GLFW_KEY_B:
  case GLFW_KEY_G:
  case GLFW_KEY_UP:
  case GLFW_KEY_DOWN:
  case GLFW_KEY_LEFT:
  case GLFW_KEY_RIGHT:
    return true;
  default:
    return false;
  }
}

inline void HandleGlfwKey(int key, int act)
{
  const bool pressed = (act != GLFW_RELEASE);
  auto &s = global();
  switch (key)
  {
  case GLFW_KEY_ENTER:
  case GLFW_KEY_KP_ENTER:
    s.start = pressed;
    break;
  case GLFW_KEY_Q:
    s.l1 = pressed;
    break;
  case GLFW_KEY_Z:
    s.r1 = pressed;
    break;
  case GLFW_KEY_X:
    s.r2 = pressed;
    break;
  case GLFW_KEY_C:
    s.a = pressed;
    break;
  case GLFW_KEY_V:
    s.y = pressed;
    break;
  case GLFW_KEY_W:
    s.w = pressed;
    break;
  case GLFW_KEY_S:
    s.s = pressed;
    break;
  case GLFW_KEY_A:
    s.a_strafe = pressed;
    break;
  case GLFW_KEY_D:
    s.d = pressed;
    break;
  case GLFW_KEY_J:
    s.j = pressed;
    break;
  case GLFW_KEY_L:
    s.l = pressed;
    break;
  case GLFW_KEY_1:
    s.gait_next = pressed;
    break;
  case GLFW_KEY_2:
    s.gait_prev = pressed;
    break;
  case GLFW_KEY_B:
    s.b = pressed;
    break;
  case GLFW_KEY_G:
    s.x = pressed;
    break;
  case GLFW_KEY_UP:
    s.up = pressed;
    break;
  case GLFW_KEY_DOWN:
    s.down = pressed;
    break;
  case GLFW_KEY_LEFT:
    s.left = pressed;
    break;
  case GLFW_KEY_RIGHT:
    s.right = pressed;
    break;
  default:
    break;
  }
}

inline void PrintHelp()
{
  std::cout
      << "[keyboard → wireless_remote]\n"
      << "  Enter     START\n"
      << "  Q         L1 (hold)\n"
      << "  Q+Z       Sit    (L1+R1)\n"
      << "  Q+X       Stand  (L1+R2)\n"
      << "  Q+C       Ctrl   (L1+A)\n"
      << "  Q+V       Stop soft damp (L1+Y)\n"
      << "  Q+B       stiff joint lock (L1+B)\n"
      << "  WASD      vx/vy    J/L yaw\n"
      << "  1/2       gait+/- (after Ctrl; no Q)\n"
      << "  G         X  set nav goal    B start/stop nav (no Q)\n"
      << "  Arrows    nudge nav goal\n"
      << "  Sequence: Enter → Q+Z Sit → Q+X Stand → Q+C Ctrl → WASD\n"
      << "  (focus MuJoCo; these keys are eaten, not UI shortcuts)\n";
}

} // namespace unitree_keyboard
