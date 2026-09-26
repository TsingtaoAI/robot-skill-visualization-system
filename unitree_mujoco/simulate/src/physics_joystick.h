#pragma once

#include <iostream>
#include <stdexcept>
#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include "joystick/joystick.h"
#include "keyboard_state.h"
#include <memory>


// Keyboard mapped to the same UnitreeJoystick interface as USB pads.
class KeyboardJoystick : public unitree::common::UnitreeJoystick
{
public:
  KeyboardJoystick()
  {
    // Instant axes/buttons so short key taps still register on_press.
    lx.smooth = 1.0f;
    ly.smooth = 1.0f;
    rx.smooth = 1.0f;
    ry.smooth = 1.0f;
    LT.smooth = 1.0f;
    RT.smooth = 1.0f;
    unitree_keyboard::PrintHelp();
  }

  void update() override
  {
    auto &s = unitree_keyboard::global();
    start(s.start.load() ? 1 : 0);
    const bool l1 = s.l1.load();
    LB(l1 ? 1 : 0);
    // Sit/Stand: only emit R1/R2 together with L1 (Q+Z / Q+X).
    // Bare Z/X must not look like gait buttons.
    RB((l1 && s.r1.load()) || (!l1 && s.gait_next.load()) ? 1 : 0);
    RT((l1 && s.r2.load()) || (!l1 && s.gait_prev.load()) ? 1.0f : 0.0f);
    A(s.a.load() ? 1 : 0);
    B(s.b.load() ? 1 : 0);
    X(s.x.load() ? 1 : 0);
    Y(s.y.load() ? 1 : 0);
    up(s.up.load() ? 1 : 0);
    down(s.down.load() ? 1 : 0);
    left(s.left.load() ? 1 : 0);
    right(s.right.load() ? 1 : 0);

    float ly_v = 0.0f;
    if (s.w.load()) ly_v += 1.0f;
    if (s.s.load()) ly_v -= 1.0f;
    float lx_v = 0.0f;
    if (s.d.load()) lx_v += 1.0f;
    if (s.a_strafe.load()) lx_v -= 1.0f;
    float rx_v = 0.0f;
    if (s.l.load()) rx_v += 1.0f;
    if (s.j.load()) rx_v -= 1.0f;

    lx(lx_v);
    ly(ly_v);
    rx(rx_v);
    ry(0.0f);
  }
};


class XBoxJoystick : public unitree::common::UnitreeJoystick
{
public:
    XBoxJoystick(std::string device, int bits = 15)
	: unitree::common::UnitreeJoystick()
	{
		js_ = std::make_unique<Joystick>(device);
		if(!js_->isFound()) {
			throw std::runtime_error("Joystick open failed: " + device);
		}
        max_value_ = 1 << (bits - 1);
	}

    void update() override
    {
        js_->getState();
        back(js_->button_[6]);
        start(js_->button_[7]);
        LB(js_->button_[4]);
        RB(js_->button_[5]);
        A(js_->button_[0]);
        B(js_->button_[1]); 
        X(js_->button_[2]);
        Y(js_->button_[3]);
        up(js_->axis_[7] < 0);
        down(js_->axis_[7] > 0);
        left(js_->axis_[6] < 0);
        right(js_->axis_[6] > 0);
        LT(js_->axis_[2] > 0);
        RT(js_->axis_[5] > 0);
        lx(double(js_->axis_[0]) / max_value_);
        ly(-double(js_->axis_[1]) / max_value_);
        rx(double(js_->axis_[3]) / max_value_);
        ry(-double(js_->axis_[4]) / max_value_);
    }
private:
	std::unique_ptr<Joystick> js_;
	int max_value_;
};


class SwitchJoystick : public unitree::common::UnitreeJoystick
{
public:
    SwitchJoystick(std::string device, int bits = 15)
	: unitree::common::UnitreeJoystick()
	{
		js_ = std::make_unique<Joystick>(device);
		if(!js_->isFound()) {
			throw std::runtime_error("Joystick open failed: " + device);
		}
        max_value_ = 1 << (bits - 1);
	}

    void update() override
    {
        js_->getState();
        back(js_->button_[10]);
        start(js_->button_[11]);
        LB(js_->button_[6]);
        RB(js_->button_[7]);
        A(js_->button_[0]);
        B(js_->button_[1]); 
        X(js_->button_[3]);
        Y(js_->button_[4]);
        up(js_->axis_[7] < 0);
        down(js_->axis_[7] > 0);
        left(js_->axis_[6] < 0);
        right(js_->axis_[6] > 0);
        LT(js_->axis_[5] > 0);
        RT(js_->axis_[4] > 0);
        lx(double(js_->axis_[0]) / max_value_);
        ly(-double(js_->axis_[1]) / max_value_);
        rx(double(js_->axis_[2]) / max_value_);
        ry(-double(js_->axis_[3]) / max_value_);
    }
private:
	std::unique_ptr<Joystick> js_;
	int max_value_;
};

// Yahboom USB wireless joystick, red light mode
class YahboomJoystick : public unitree::common::UnitreeJoystick
{
public:
    YahboomJoystick(std::string device, int bits = 15)
	: unitree::common::UnitreeJoystick()
	{
		js_ = std::make_unique<Joystick>(device);
		if(!js_->isFound()) {
			throw std::runtime_error("Joystick open failed: " + device);
		}
        max_value_ = 1 << (bits - 1);
	}

    void update() override
    {
        js_->getState();
        back(js_->button_[10]); // select button
        start(js_->button_[11]);
        LB(js_->button_[6]);
        RB(js_->button_[7]);
        A(js_->button_[0]);
        B(js_->button_[1]); 
        X(js_->button_[3]);
        Y(js_->button_[4]);
        up(js_->axis_[7] < 0);
        down(js_->axis_[7] > 0);
        left(js_->axis_[6] < 0);
        right(js_->axis_[6] > 0);
        LT(js_->button_[8]);
        RT(js_->button_[9]);
        lx(double(js_->axis_[0]) / max_value_);
        ly(-double(js_->axis_[1]) / max_value_);
        rx(double(js_->axis_[2]) / max_value_);
        ry(-double(js_->axis_[3]) / max_value_);
    }
private:
	std::unique_ptr<Joystick> js_;
	int max_value_;
};

// BeTop USB joystick
class BeTopJoystick : public unitree::common::UnitreeJoystick
{
public:
    BeTopJoystick(std::string device, int bits = 15)
	: unitree::common::UnitreeJoystick()
	{
		js_ = std::make_unique<Joystick>(device);
		if(!js_->isFound()) {
			throw std::runtime_error("Joystick open failed: " + device);
		}
        max_value_ = 1 << (bits - 1);
	}

    void update() override
    {
        js_->getState();
        back(js_->button_[6]); // select button
        start(js_->button_[7]);
        LB(js_->button_[4]);
        RB(js_->button_[5]);
        A(js_->button_[0]);
        B(js_->button_[1]); 
        X(js_->button_[2]);
        Y(js_->button_[3]);
        up(js_->axis_[7] < 0);
        down(js_->axis_[7] > 0);
        left(js_->axis_[6] < 0);
        right(js_->axis_[6] > 0);
        LT(js_->axis_[2] > 0);
        RT(js_->axis_[5] > 0);
        lx(double(js_->axis_[0]) / max_value_);
        ly(-double(js_->axis_[1]) / max_value_);
        rx(double(js_->axis_[3]) / max_value_);
        ry(-double(js_->axis_[4]) / max_value_);
    }
private:
	std::unique_ptr<Joystick> js_;
	int max_value_;
};