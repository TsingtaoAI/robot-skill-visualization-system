#pragma once

#include <atomic>
#include <chrono>
#include <vector>
#include <mujoco/mujoco.h>

#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/dds_wrapper/robots/go2/go2.h>
#include <unitree/dds_wrapper/robots/g1/g1.h>

#include "param.h"
#include "physics_joystick.h"

#define MOTOR_SENSOR_NUM 3

class UnitreeSDK2BridgeBase
{
public:
    UnitreeSDK2BridgeBase(mjModel *model, mjData *data)
    : mj_model_(model), mj_data_(data)
    {
        _check_sensor();
        if(param::config.print_scene_information == 1) {
            printSceneInformation();
        }
        // Keyboard always available when USB is off, or when type is "keyboard".
        // use_joystick: 0 → keyboard only (no /dev/input/js0 required).
        if (param::config.use_joystick == 0 ||
            param::config.joystick_type == "keyboard")
        {
            joystick = std::make_shared<KeyboardJoystick>();
        }
        else if (param::config.use_joystick == 1)
        {
            try
            {
                if (param::config.joystick_type == "xbox")
                {
                    joystick = std::make_shared<XBoxJoystick>(param::config.joystick_device, param::config.joystick_bits);
                }
                else if (param::config.joystick_type == "switch")
                {
                    joystick = std::make_shared<SwitchJoystick>(param::config.joystick_device, param::config.joystick_bits);
                }
                else if (param::config.joystick_type == "yahboom")
                {
                    joystick = std::make_shared<YahboomJoystick>(param::config.joystick_device, param::config.joystick_bits);
                }
                else if (param::config.joystick_type == "betop")
                {
                    joystick = std::make_shared<BeTopJoystick>(param::config.joystick_device, param::config.joystick_bits);
                }
                else
                {
                    std::cerr << "Unsupported joystick type: " << param::config.joystick_type
                              << " (use xbox|switch|yahboom|betop|keyboard)" << std::endl;
                    exit(EXIT_FAILURE);
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << "USB joystick failed (" << e.what()
                          << "); falling back to keyboard." << std::endl;
                joystick = std::make_shared<KeyboardJoystick>();
            }
        }

    }

    void printSceneInformation()
    {
        auto printObjects = [this](const char* title, int count, int type, auto getIndex) {
            std::cout << "<<------------- " << title << " ------------->> " << std::endl;
            for (int i = 0; i < count; i++) {
                const char* name = mj_id2name(mj_model_, type, i);
                if (name) {
                    std::cout << title << "_index: " << getIndex(i) << ", " << "name: " << name;
                    if (type == mjOBJ_SENSOR) {
                        std::cout << ", dim: " << mj_model_->sensor_dim[i];
                    }
                    std::cout << std::endl;
                }
            }
            std::cout << std::endl;
        };
    
        printObjects("Link", mj_model_->nbody, mjOBJ_BODY, [](int i) { return i; });
        printObjects("Joint", mj_model_->njnt, mjOBJ_JOINT, [](int i) { return i; });
        printObjects("Actuator", mj_model_->nu, mjOBJ_ACTUATOR, [](int i) { return i; });
    
        int sensorIndex = 0;
        printObjects("Sensor", mj_model_->nsensor, mjOBJ_SENSOR, [&](int i) {
            int currentIndex = sensorIndex;
            sensorIndex += mj_model_->sensor_dim[i];
            return currentIndex;
        });
    }

protected:
    int num_motor_ = 0;
    int dim_motor_sensor_ = 0;

    mjData *mj_data_;
    mjModel *mj_model_;

    int have_imu_ = false;
    int have_frame_sensor_ = false;

    std::shared_ptr<unitree::common::UnitreeJoystick> joystick = nullptr;

    void _check_sensor()
    {
        num_motor_ = mj_model_->nu;
        dim_motor_sensor_ = MOTOR_SENSOR_NUM * num_motor_;
    
        for (int i = dim_motor_sensor_; i < mj_model_->nsensor; i++)
        {
            const char *name = mj_id2name(mj_model_, mjOBJ_SENSOR, i);
            if (strcmp(name, "imu_quat") == 0) {
                have_imu_ = true;
            }
            if (strcmp(name, "frame_pos") == 0) {
                have_frame_sensor_ = true;
            }
        }
    }
};

template <typename LowCmd_t, typename LowState_t>
class RobotBridge : public UnitreeSDK2BridgeBase
{
using HighState_t = unitree::robot::go2::publisher::SportModeState;
using WirelessController_t = unitree::robot::go2::publisher::WirelessController;

public:
    RobotBridge(mjModel *model, mjData *data) : UnitreeSDK2BridgeBase(model, data)
    {
        hold_q_.assign(num_motor_, 0.0);
        if (mj_model_->nkey > 0)
        {
            for (int i = 0; i < num_motor_; ++i)
            {
                hold_q_[i] = mj_model_->key_ctrl[i];
            }
        }
        lowcmd = std::make_shared<LowCmd_t>("rt/lowcmd", [this](const void *msg){
            if(!mj_data_) return;
            got_lowcmd_.store(true, std::memory_order_release);
            const typename LowCmd_t::MsgType msg_ = *(const typename LowCmd_t::MsgType*)msg;
            for(int i(0); i<num_motor_; i++) {
                auto & m = msg_.motor_cmd()[i];
                mj_data_->ctrl[i] = m.tau() +
                                    m.kp() * (m.q() - mj_data_->sensordata[i]) +
                                    m.kd() * (m.dq() - mj_data_->sensordata[i + num_motor_]);
            }
        });
        lowstate = std::make_unique<LowState_t>();
        lowstate->joystick = joystick;
        highstate = std::make_unique<HighState_t>();
        wireless_controller = std::make_unique<WirelessController_t>();
        wireless_controller->joystick = joystick;
        thread_ = std::make_shared<unitree::common::RecurrentThread>(
            "unitree_bridge", UT_CPU_ID_NONE, 1000, std::bind(&RobotBridge::run, this));
    }

    void run()
    {
        if(!mj_data_) return;
        // Headless auto-start. The controller ignores keys until it finishes
        // loading and prints "Press START", so START is repeated until lowcmd
        // appears. Then Sit → Stand → Ctrl.
        static int auto_phase = 0;
        static auto auto_t0 = std::chrono::steady_clock::now();
        static bool key_down = false;
        if (auto_phase < 8)
        {
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - auto_t0).count();
            if (!key_down)
            {
                bool fire = false;
                if (auto_phase == 0 && ms >= 600) {
                    if (got_lowcmd_.load(std::memory_order_acquire)) {
                        auto_phase = 2;
                        auto_t0 = std::chrono::steady_clock::now();
                    } else {
                        std::cout << "[sim] auto START" << std::endl;
                        unitree_keyboard::HandleGlfwKey(GLFW_KEY_ENTER, GLFW_PRESS);
                        fire = true;
                    }
                } else if (auto_phase == 2 && ms >= 1000) {
                    std::cout << "[sim] auto Sit (L1+R1)" << std::endl;
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_Q, GLFW_PRESS);
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_Z, GLFW_PRESS);
                    fire = true;
                } else if (auto_phase == 4 && ms >= 2500) {
                    std::cout << "[sim] auto Stand (L1+R2)" << std::endl;
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_Q, GLFW_PRESS);
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_X, GLFW_PRESS);
                    fire = true;
                } else if (auto_phase == 6 && ms >= 3000) {
                    std::cout << "[sim] auto Ctrl (L1+A)" << std::endl;
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_Q, GLFW_PRESS);
                    unitree_keyboard::HandleGlfwKey(GLFW_KEY_C, GLFW_PRESS);
                    fire = true;
                }
                if (fire) {
                    key_down = true;
                    auto_t0 = std::chrono::steady_clock::now();
                }
            }
            else if (ms >= 450)
            {
                unitree_keyboard::HandleGlfwKey(GLFW_KEY_ENTER, GLFW_RELEASE);
                unitree_keyboard::HandleGlfwKey(GLFW_KEY_Q, GLFW_RELEASE);
                unitree_keyboard::HandleGlfwKey(GLFW_KEY_Z, GLFW_RELEASE);
                unitree_keyboard::HandleGlfwKey(GLFW_KEY_X, GLFW_RELEASE);
                unitree_keyboard::HandleGlfwKey(GLFW_KEY_C, GLFW_RELEASE);
                key_down = false;
                if (auto_phase == 0 && !got_lowcmd_.load(std::memory_order_acquire))
                    auto_t0 = std::chrono::steady_clock::now();
                else {
                    auto_phase += 2;
                    auto_t0 = std::chrono::steady_clock::now();
                }
            }
        }
        if (!got_lowcmd_.load(std::memory_order_acquire))
        {
            HoldIdlePose();
        }
        if(lowstate->joystick) { lowstate->joystick->update(); }

        // lowstate
        if(lowstate->trylock()) {
            for(int i(0); i<num_motor_; i++) {
                lowstate->msg_.motor_state()[i].q() = mj_data_->sensordata[i];
                lowstate->msg_.motor_state()[i].dq() = mj_data_->sensordata[i + num_motor_];
                lowstate->msg_.motor_state()[i].tau_est() = mj_data_->sensordata[i + 2 * num_motor_];
            }
            if(have_frame_sensor_) {
                lowstate->msg_.imu_state().quaternion()[0] = mj_data_->sensordata[dim_motor_sensor_ + 0];
                lowstate->msg_.imu_state().quaternion()[1] = mj_data_->sensordata[dim_motor_sensor_ + 1];
                lowstate->msg_.imu_state().quaternion()[2] = mj_data_->sensordata[dim_motor_sensor_ + 2];
                lowstate->msg_.imu_state().quaternion()[3] = mj_data_->sensordata[dim_motor_sensor_ + 3];

                double w = lowstate->msg_.imu_state().quaternion()[0];
                double x = lowstate->msg_.imu_state().quaternion()[1];
                double y = lowstate->msg_.imu_state().quaternion()[2];
                double z = lowstate->msg_.imu_state().quaternion()[3];

                lowstate->msg_.imu_state().rpy()[0] = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
                lowstate->msg_.imu_state().rpy()[1] = asin(2 * (w * y - z * x));
                lowstate->msg_.imu_state().rpy()[2] = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));

                lowstate->msg_.imu_state().gyroscope()[0] = mj_data_->sensordata[dim_motor_sensor_ + 4];
                lowstate->msg_.imu_state().gyroscope()[1] = mj_data_->sensordata[dim_motor_sensor_ + 5];
                lowstate->msg_.imu_state().gyroscope()[2] = mj_data_->sensordata[dim_motor_sensor_ + 6];

                lowstate->msg_.imu_state().accelerometer()[0] = mj_data_->sensordata[dim_motor_sensor_ + 7];
                lowstate->msg_.imu_state().accelerometer()[1] = mj_data_->sensordata[dim_motor_sensor_ + 8];
                lowstate->msg_.imu_state().accelerometer()[2] = mj_data_->sensordata[dim_motor_sensor_ + 9];
            }
            lowstate->unlockAndPublish();
        }
        // highstate
        if(have_frame_sensor_ && highstate->trylock()) {
            highstate->msg_.position()[0] = mj_data_->sensordata[dim_motor_sensor_ + 10];
            highstate->msg_.position()[1] = mj_data_->sensordata[dim_motor_sensor_ + 11];
            highstate->msg_.position()[2] = mj_data_->sensordata[dim_motor_sensor_ + 12];
            highstate->msg_.velocity()[0] = mj_data_->sensordata[dim_motor_sensor_ + 13];
            highstate->msg_.velocity()[1] = mj_data_->sensordata[dim_motor_sensor_ + 14];
            highstate->msg_.velocity()[2] = mj_data_->sensordata[dim_motor_sensor_ + 15];
            highstate->unlockAndPublish();
        }
        // wireless_controller
        if(wireless_controller->joystick) {
            wireless_controller->unlockAndPublish();
        }
    }

    std::unique_ptr<HighState_t> highstate;
    std::unique_ptr<WirelessController_t> wireless_controller;
    std::shared_ptr<LowCmd_t> lowcmd;
    std::unique_ptr<LowState_t> lowstate;
    
private:
    void HoldIdlePose()
    {
        constexpr double kp = 80.0;
        constexpr double kd = 2.5;
        for (int i = 0; i < num_motor_; ++i)
        {
            const double q = mj_data_->sensordata[i];
            const double dq = mj_data_->sensordata[i + num_motor_];
            mj_data_->ctrl[i] = kp * (hold_q_[i] - q) - kd * dq;
        }
    }

    std::atomic<bool> got_lowcmd_{false};
    std::vector<double> hold_q_;
    unitree::common::RecurrentThreadPtr thread_;
};


using Go2Bridge = RobotBridge<
    unitree::robot::SubscriptionBase<unitree_go::msg::dds_::LowCmd_>,
    unitree::robot::go2::publisher::LowState>;

using G1Bridge = RobotBridge<
    unitree::robot::SubscriptionBase<unitree_hg::msg::dds_::LowCmd_>,
    unitree::robot::g1::publisher::LowState>;