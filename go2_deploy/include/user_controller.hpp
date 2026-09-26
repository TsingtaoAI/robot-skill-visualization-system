#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "torch/script.h"
#include "robot_interface.hpp"
#include "gamepad.hpp"
#include "param/cfg.hpp"
#include "nav_planner.hpp"
#include "nav_autonomy_planner.hpp"
#include "nav_sensors.hpp"

namespace fs = std::filesystem;

namespace unitree::common
{
class BasicUserController
{
public:
    BasicUserController() {}

    virtual void loadParam() = 0;

    virtual void loadPolicy() = 0;

    virtual void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad) = 0;

    virtual void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad) = 0;

    virtual void DummyCalculate() = 0;

    virtual void Calculate() = 0;

    virtual std::vector<float> GetLog() = 0;

    void save_jpos(BasicRobotInterface &robot_interface)
    {
        std::copy(robot_interface.jpos.begin(), robot_interface.jpos.end(), start_pos.begin());
    }

    float dt;
    float stand_kp;
    float stand_kd;
    float ctrl_kp;
    float ctrl_kd;
    std::array<float, 12> start_pos; // 阻尼状态的位置
    std::array<float, 12> stand_pos; // 站立状态最终位置
    std::array<float, 12> jpos_des;
    std::array<float, 12> sit_pos; // sit状态最终位置
    // Set by main when run_real.sh passes an ethernet interface. Nav uses this
    // to disable yaml corridor walls; other skills ignore it.
    bool is_real_robot = false;
    // Optional per-joint PD for CTRL. Off by default so other skills unchanged.
    bool per_joint_pd = false;
    // 500Hz lerp of motor q_des. Off by default so other skills unchanged.
    bool smooth_jpos = false;
    float smooth_du = 0.1f;
    std::array<float, 12> kp_joint{};
    std::array<float, 12> kd_joint{};

    // Scale this step's kp/kd so Unitree PD cannot exceed per-joint tau_lim.
    // Needed on the real robot (MJCF ctrlrange does not apply there).
    void apply_tau_clip_pd(float kp, float kd,
                           const std::array<float, 12> &q,
                           const std::array<float, 12> &dq,
                           const std::array<float, 12> &tau_lim)
    {
        per_joint_pd = true;
        for (int i = 0; i < 12; ++i)
        {
            const float tau = kp * (jpos_des.at(i) - q.at(i)) - kd * dq.at(i);
            const float mag = std::fabs(tau);
            float s = 1.0f;
            if (mag > tau_lim.at(i) && mag > 1.0e-6f)
            {
                s = tau_lim.at(i) / mag;
            }
            kp_joint.at(i) = kp * s;
            kd_joint.at(i) = kd * s;
        }
    }

    static void fill_unitree_tau_lim(std::array<float, 12> &tau_lim, float hip, float thigh, float calf)
    {
        for (int i = 0; i < 12; ++i)
        {
            const int axis = i % 3;
            tau_lim.at(i) = (axis == 0) ? hip : (axis == 1 ? thigh : calf);
        }
    }

    static void rate_limit_action(std::array<float, 12> &a, const std::array<float, 12> &prev, float lim)
    {
        if (lim <= 0.0f)
        {
            return;
        }
        for (int i = 0; i < 12; ++i)
        {
            float d = a.at(i) - prev.at(i);
            if (d > lim)
            {
                d = lim;
            }
            else if (d < -lim)
            {
                d = -lim;
            }
            a.at(i) = prev.at(i) + d;
        }
    }
};


class SimpleRLController : public BasicUserController
{
public:
    SimpleRLController(const std::string& cfg_file)
    {
        // observation init to 0
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        config_file_name = cfg_file;
    }
    void loadParam()
    {
        SimpleRLCfg cfg(config_file_name);
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        num_obs = cfg.num_obs;
        obs.resize(num_obs);
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
    }
    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }
    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        // do nothing
    }
    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        // save necessary data from input
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(), projected_gravity.begin());
        // record command
        cmd.at(0) = gamepad.ly; // linear_x: [-1,1]
        cmd.at(1) = -gamepad.lx; // linear_y; [-1,1]
        cmd.at(2) = -gamepad.rx; // angular_z: [-1,1]
        // record robot state
        for (int i = 0; i < 12; ++i)
        {
            jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
            jvel.at(i) = robot_interface.jvel.at(i);
        }
    }
    void DummyCalculate()
    {
        // warmup the neural network
        for(int i = 0; i < num_obs; ++i)
        {
            obs.at(i) = 0.0;
        }
        std::vector<torch::jit::IValue> policy_input;
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for(int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
    }
    void Calculate()
    {
        obs.at(0) = cmd.at(0) * lin_vel_scale;
        obs.at(1) = cmd.at(1) * lin_vel_scale;
        obs.at(2) = cmd.at(2) * ang_vel_scale;
        // Fill observation
        for(int i = 0; i < 3; ++i)
        {
            obs.at(3 + i) = projected_gravity.at(i);
            obs.at(6 + i) = base_ang_vel.at(i) * ang_vel_scale;
        }
        for(int i = 0; i < 12; ++i)
        {
            obs.at(9 + i) = jpos_processed.at(i) * dof_pos_scale;
            obs.at(21 + i) = jvel.at(i) * dof_vel_scale;
            obs.at(33 + i) = actions.at(i);
        }
        // Conduct Policy Inference
        std::vector<torch::jit::IValue> policy_input;
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for(int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
        std::array<float, 12> actions_scaled;
        for(int i = 0; i < 12; ++i)
        {
            actions.at(i) = policy_output_tensor[0][i].item<float>();
            actions_scaled.at(i) = actions.at(i) * action_scale;
            jpos_des.at(i) = actions_scaled.at(i) + stand_pos.at(i);
        }
    }
    std::vector<float> GetLog()
    {
        // record input, output and other info into a vector
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        return log;
    }

    std::string config_file_name;
    
    // observation
    std::array<float, 3> base_ang_vel;
    std::array<float, 3> projected_gravity;
    std::array<float, 3> cmd;
    std::array<float, 12> jpos_processed;       //joint sequence: sim
    std::array<float, 12> jvel;
    std::array<float, 12> actions;
    std::vector<float> obs;                     // current observation
    int num_obs;                                // length of observation
    // normalization parameters
    float lin_vel_scale;
    float ang_vel_scale;
    float dof_pos_scale;
    float dof_vel_scale;
    // control params
    float action_scale;
    // NN model
    std::string policy_name;
    torch::jit::script::Module policy;
};

/**
 * @brief Inheritance of BasicUserController, controller for Walk These Ways
 * 
 */
class WTWController : public BasicUserController
{
    public:
        WTWController(const std::string& cfg_file): BasicUserController()
         {
            // observation init to 0
            base_ang_vel.fill(0.0);
            projected_gravity.fill(0.);
            projected_gravity.at(2) = -1.0;
            cmd.fill(0.0);
            jpos_processed.fill(0.0);
            jvel.fill(0.0);
            actions.fill(0.0);
            clock_input.fill(0.0);
            theta.fill(0.0);
            gait_choice = 0; // default to the first gait
            config_file_name = cfg_file;
        }

        void loadParam()
        {
            WTWCfg cfg(config_file_name);
            dt = cfg.dt;
            stand_kp = cfg.stand_kp;
            stand_kd = cfg.stand_kd;
            action_scale = cfg.action_scale;
            lin_vel_scale = cfg.lin_vel_scale;
            ang_vel_scale = cfg.ang_vel_scale;
            dof_pos_scale = cfg.dof_pos_scale;
            dof_vel_scale = cfg.dof_vel_scale;
            policy_name = cfg.policy_name;
            ctrl_kp = cfg.ctrl_kp;
            ctrl_kd = cfg.ctrl_kd;
            frame_stack = cfg.frame_stack;
            num_single_obs = cfg.num_single_obs;
            num_gaits = cfg.num_gaits;
            theta_fl.resize(num_gaits);
            theta_fr.resize(num_gaits);
            theta_rl.resize(num_gaits);
            theta_rr.resize(num_gaits);
            for (int i = 0; i < 12; ++i)
            {
                stand_pos.at(i) = cfg.stand_pos.at(i);
                sit_pos.at(i) = cfg.sit_pos.at(i);
            }
            for (int i = 0; i < num_gaits; ++i)
            {
                theta_fl.at(i) = cfg.theta_fl.at(i);
                theta_fr.at(i) = cfg.theta_fr.at(i);
                theta_rl.at(i) = cfg.theta_rl.at(i);
                theta_rr.at(i) = cfg.theta_rr.at(i);
            }
            // Read behavior param range
            for (int i = 0; i < 2; ++i)
            {
                gait_period_range.at(i) = cfg.gait_period_range.at(i);
                base_height_target_range.at(i) = cfg.base_height_target_range.at(i);
                foot_clearance_target_range.at(i) = cfg.foot_clearance_target_range.at(i);
                pitch_target_range.at(i) = cfg.pitch_target_range.at(i);
            }
            gait_period = gait_period_range.at(1);
            base_height_target = base_height_target_range.at(0);
            foot_clearance_target = foot_clearance_target_range.at(0);
            pitch_target = pitch_target_range.at(1);
            theta.at(0) = theta_fl.at(gait_choice);
            theta.at(1) = theta_fr.at(gait_choice);
            theta.at(2) = theta_rl.at(gait_choice);
            theta.at(3) = theta_rr.at(gait_choice);
            // initialize history observation buffer
            // prepare history buffers
            single_step_obs.resize(num_single_obs);
            single_step_obs.clear();
            for(int i = 0; i < num_single_obs; ++i)
            {
                single_step_obs.push_back(0.0);
            }
            history_obs.resize(frame_stack);
            for(int i = 0; i < frame_stack; ++i)
            {
                history_obs.at(i).resize(num_single_obs);
                history_obs.at(i) = single_step_obs;
            }
        }

        /**
         * @brief 载入运动策略
         * @note  载入后缀为.pt的模型文件, 该模型文件使用torch.jit.save()保存.
         * @note  默认模型文件路径为../models/
        */
        void loadPolicy()
        {
            fs::path model_path = fs::current_path() / "../models";
            policy = torch::jit::load(model_path / policy_name);
            std::cout << "Load policy from: " << model_path / policy_name << std::endl;
        }

        void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
        {
            // save necessary data from input
            std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
            std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(), projected_gravity.begin());

            // Left and Right for gait period
            if(gamepad.left.pressed)
            {
                gait_period += 0.01;
                gait_period = std::min(gait_period, gait_period_range.at(1));
            }
            else if(gamepad.right.pressed)
            {
                gait_period -= 0.01;
                gait_period = std::max(gait_period, gait_period_range.at(0));
            }
            // Up and Down for base height target
            if(gamepad.up.pressed)
            {
                base_height_target += 0.01;
                base_height_target = std::min(base_height_target, base_height_target_range.at(1));
            }
            else if(gamepad.down.pressed)
            {
                base_height_target -= 0.01;
                base_height_target = std::max(base_height_target, base_height_target_range.at(0));
            }
            // A/B/X/Y 调参仅在未按 L1 时生效（L1+A=Ctrl，L1+Y=软阻尼，L1+B=僵硬锁）
            if(!gamepad.L1.pressed && gamepad.A.pressed)
            {
                foot_clearance_target += 0.01;
                foot_clearance_target = std::min(foot_clearance_target, foot_clearance_target_range.at(1));
            }
            else if(!gamepad.L1.pressed && gamepad.B.pressed)
            {
                foot_clearance_target -= 0.01;
                foot_clearance_target = std::max(foot_clearance_target, foot_clearance_target_range.at(0));
            }
            if(!gamepad.L1.pressed && gamepad.X.pressed)
            {
                pitch_target += 0.01;
                pitch_target = std::min(pitch_target, pitch_target_range.at(1));
            }
            else if(!gamepad.L1.pressed && gamepad.Y.pressed)
            {
                pitch_target -= 0.01;
                pitch_target = std::max(pitch_target, pitch_target_range.at(0));
            }
            // R1 and R2 for gait choice (only when L1 is NOT held;
            // L1+R1/R2 are Sit/Stand in the state machine)
            if(gamepad.R1.on_press && !gamepad.L1.pressed)
            {
                gait_choice = (gait_choice + 1) % num_gaits;
            }
            else if(gamepad.R2.on_press && !gamepad.L1.pressed)
            {
                gait_choice = (gait_choice - 1 + num_gaits) % num_gaits;
            }
            // record command
            cmd.at(0) = gamepad.ly; // linear_x: [-1,1]
            cmd.at(1) = -gamepad.lx; // linear_y; [-1,1]
            cmd.at(2) = -gamepad.rx; // angular_z: [-1,1]

            // record robot state
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }

        void setPitchTarget(float p)
        {
            pitch_target = std::max(pitch_target_range.at(0),
                                    std::min(pitch_target_range.at(1), p));
        }

        void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
        {
            gait_time = 0.0;
            phi = 0.0;
            gait_choice = 0; 
            gait_period = gait_period_range.at(1);
            base_height_target = base_height_target_range.at(1);
            foot_clearance_target = foot_clearance_target_range.at(1);
            pitch_target = pitch_target_range.at(1);
            theta.at(0) = theta_fl.at(gait_choice);
            theta.at(1) = theta_fr.at(gait_choice);
            theta.at(2) = theta_rl.at(gait_choice);
            theta.at(3) = theta_rr.at(gait_choice);
            // reset history observation buffer
            for(int i = 0; i < num_single_obs; ++i)
            {
                single_step_obs.at(i) = 0.0;
            }
            for(int i = 0; i < frame_stack; ++i)
            {
                history_obs.at(i).resize(num_single_obs);
                history_obs.at(i) = single_step_obs;
            }
        }

        void DummyCalculate()
        {
            // warmup the neural network
            for(int i = 0; i < num_single_obs; ++i)
            {
                single_step_obs.at(i) = 0.0;
            }
            history_obs.pop_front();
            history_obs.push_back(single_step_obs);
            std::vector<torch::jit::IValue> policy_input;
            torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack*num_single_obs});
            for(int i = 0; i < frame_stack; ++i)
            {
                for(int j = 0; j < num_single_obs; ++j)
                {
                    policy_input_tensor[0][i*num_single_obs + j] = history_obs.at(i).at(j);
                }
            }
            policy_input.push_back(policy_input_tensor);
            torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
        }

        void Calculate()
        {
            pre_process();
            // put current observation into history buffer
            fill_single_step_obs();
            history_obs.pop_front();
            history_obs.push_back(single_step_obs);
            std::vector<torch::jit::IValue> policy_input;
            torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack*num_single_obs});
            for(int i = 0; i < frame_stack; ++i)
            {
                for(int j = 0; j < num_single_obs; ++j)
                {
                    policy_input_tensor[0][i*num_single_obs + j] = history_obs.at(i).at(j);
                }
            }
            policy_input.push_back(policy_input_tensor);
            torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
            /***** 计算期望位置 *****/
            std::array<float, 12> actions_scaled;
            for(int i = 0; i < 12; ++i)
            {
                actions.at(i) = policy_output_tensor[0][i].item<float>();
                actions_scaled.at(i) = actions.at(i) * action_scale;
                jpos_des.at(i) = stand_pos.at(i) + actions_scaled.at(i);
            }
        }

        std::vector<float> GetLog()
        {
            // record input, output and other info into a vector
            std::vector<float> log;
            for (int i = 0; i < 3; ++i)
            {
                log.push_back(cmd.at(i));
            }
            for (int i = 0; i < 3; ++i)
            {
                log.push_back(projected_gravity.at(i));
            }
            for (int i = 0; i < 3; ++i)
            {
                log.push_back(base_ang_vel.at(i));
            }
            for (int i = 0; i < 12; ++i)
            {
                log.push_back(jpos_processed.at(i));
            }
            for (int i = 0; i < 12; ++i)
            {
                log.push_back(jvel.at(i));
            }
            for (int i = 0; i < 12; ++i)
            {
                log.push_back(actions.at(i));
            }
            for (int i = 0; i < 4; i++)
            {
                log.push_back(clock_input.at(i));
            }
            log.push_back(gait_period);
            log.push_back(base_height_target);
            log.push_back(foot_clearance_target);
            log.push_back(pitch_target);
            for (int i = 0; i < 4; i++)
            {
                log.push_back(theta.at(i));
            }
            return log;
        }
        
        std::string config_file_name;
    
        // observation
        std::array<float, 3> base_ang_vel;
        std::array<float, 3> projected_gravity;
        std::array<float, 3> cmd;
        std::array<float, 12> jpos_processed;       //joint sequence: sim
        std::array<float, 12> jvel;
        std::array<float, 12> actions;
        std::array<float, 8> clock_input;
        float gait_period;
        float base_height_target;
        float foot_clearance_target;
        float pitch_target;
        std::array<float, 4> theta; // theta_fl, theta_fr, theta_rl, theta_rr
        int frame_stack;
        int num_single_obs; // length of single step observation
        std::vector<float> single_step_obs; // 用于记录单步观测数据
        std::deque<std::vector<float>> history_obs; // 用于记录历史观测数据

        // normalization parameters
        float lin_vel_scale;
        float ang_vel_scale;
        float dof_pos_scale;
        float dof_vel_scale;
        // control params
        float action_scale;
        // gait
        int num_gaits;
        int gait_choice;
        std::array<float, 2> gait_period_range;
        std::array<float, 2> base_height_target_range;
        std::array<float, 2> foot_clearance_target_range;
        std::array<float, 2> pitch_target_range;
        std::vector<float> theta_fl;
        std::vector<float> theta_fr;
        std::vector<float> theta_rl;
        std::vector<float> theta_rr;
        float gait_time;
        float phi;
        // NN model
        std::string policy_name;
        torch::jit::script::Module policy;

    private:
        
        void calc_periodic_obs()
        {
            for (int i = 0; i < 4; i++)
            {
                clock_input.at(i) = sin(2 * M_PI * (phi + theta.at(i)));
                clock_input.at(i + 4) = cos(2 * M_PI * (phi + theta.at(i)));
            }
        }

        void pre_process()
        {
            // gait time step
            gait_time += dt;
            if(gait_time > (gait_period - dt/2))
            {
                gait_time = 0.0;
            }
            phi = gait_time / gait_period;
            // choose gait
            theta.at(0) = theta_fl.at(gait_choice);
            theta.at(1) = theta_fr.at(gait_choice);
            theta.at(2) = theta_rl.at(gait_choice);
            theta.at(3) = theta_rr.at(gait_choice);
            // calculate clock input
            calc_periodic_obs();
        }

        void fill_single_step_obs()
        {
            single_step_obs.at(0) = cmd.at(0) * lin_vel_scale;
            single_step_obs.at(1) = cmd.at(1) * lin_vel_scale;
            single_step_obs.at(2) = cmd.at(2) * ang_vel_scale;
            for(int i = 0; i < 3; ++i)
            {
                single_step_obs.at(i+3) = projected_gravity.at(i);
                single_step_obs.at(i+6) = base_ang_vel.at(i) * ang_vel_scale;
            }
            for(int i = 0; i < 12; ++i)
            {
                single_step_obs.at(i+9) = jpos_processed.at(i) * dof_pos_scale;
                single_step_obs.at(i+21) = jvel.at(i) * dof_vel_scale;
                single_step_obs.at(i+33) = actions.at(i);
            }
            for(int i = 0; i < 4; ++i)
            {
                single_step_obs.at(i+45) = clock_input.at(i);
                single_step_obs.at(i+49) = clock_input.at(i+4);
                single_step_obs.at(i+57) = theta.at(i);
            }
            single_step_obs.at(53) = gait_period;
            single_step_obs.at(54) = base_height_target;
            single_step_obs.at(55) = foot_clearance_target; 
            single_step_obs.at(56) = pitch_target;
        }
};

class TSController : public BasicUserController
{
public:
    TSController(const std::string& cfg_file)
    {
        // observation init to 0
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        config_file_name = cfg_file;
    }
    void loadParam()
    {
        TSCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        frame_stack = cfg.frame_stack;
        num_single_obs = cfg.num_single_obs;
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        // initialize history observation buffer
        // prepare history buffers
        single_step_obs.resize(num_single_obs);
        single_step_obs.clear();
        last_obs.resize(num_single_obs);
        last_obs.clear();
        for(int i = 0; i < num_single_obs; ++i)
        {
            single_step_obs.push_back(0.0);
            last_obs.push_back(0.0);
        }
        history_obs.resize(frame_stack);
        for(int i = 0; i < frame_stack; ++i)
        {
            history_obs.at(i).resize(num_single_obs);
            history_obs.at(i) = single_step_obs;
        }
    }
    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }
    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        // reset history observation buffer
        for(int i = 0; i < num_single_obs; ++i)
        {
            single_step_obs.at(i) = 0.0;
            last_obs.at(i) = 0.0;
        }
        for(int i = 0; i < frame_stack; ++i)
        {
            history_obs.at(i).resize(num_single_obs);
            history_obs.at(i) = last_obs;
        }
    }
    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        // save necessary data from input
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(), projected_gravity.begin());
        // record command
        cmd.at(0) = gamepad.ly; // linear_x: [-1,1]
        cmd.at(1) = -gamepad.lx; // linear_y; [-1,1]
        cmd.at(2) = -gamepad.rx; // angular_z: [-1,1]
        // record robot state
        if(use_genesis)
        {
            for (int i = 0; i < 12; ++i) // same index
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }
        else
        {
            for(int i = 0; i < 12; ++i) // real2sim index mapping
            {
                jpos_processed.at(r2s_index_map[i]) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(r2s_index_map[i]) = robot_interface.jvel.at(i);
            }
        }
        
    }
    void DummyCalculate()
    {
        // warmup the neural network
        for(int i = 0; i < num_single_obs; ++i)
        {
            last_obs.at(i) = 0.0;
            single_step_obs.at(i) = 0.0;
        }
        history_obs.pop_front();
        history_obs.push_back(last_obs);
        torch::Tensor obs_tensor = torch::zeros({1, num_single_obs});
        for(int i = 0; i < num_single_obs; i++)
            obs_tensor[0][i] = single_step_obs.at(i);
        torch::Tensor obs_his_tensor = torch::zeros({1, frame_stack*num_single_obs});
        for(int i = 0; i < frame_stack; ++i)
        {
            for(int j = 0; j < num_single_obs; ++j)
            {
                obs_his_tensor[0][i*num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(obs_tensor);
        policy_input.push_back(obs_his_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
    }
    void Calculate()
    {
        // Fill observation
        fill_single_step_obs();
        // put current observation into history buffer
        history_obs.pop_front();
        history_obs.push_back(last_obs);
        torch::Tensor obs_tensor = torch::zeros({1, num_single_obs});
        for(int i = 0; i < num_single_obs; i++)
            obs_tensor[0][i] = single_step_obs.at(i);
        torch::Tensor obs_his_tensor = torch::zeros({1, frame_stack*num_single_obs});
        for(int i = 0; i < frame_stack; ++i)
        {
            for(int j = 0; j < num_single_obs; ++j)
            {
                obs_his_tensor[0][i*num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(obs_tensor);
        policy_input.push_back(obs_his_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();
        std::array<float, 12> actions_scaled;
        if(use_genesis)
        {
            for(int i = 0; i < 12; ++i)
            {
                actions.at(i) = policy_output_tensor[0][i].item<float>();
                actions_scaled.at(i) = actions.at(i) * action_scale;
                jpos_des.at(i) = actions_scaled.at(i) + stand_pos.at(i);
            }
        }
        else
        {
            for(int i = 0; i < 12; ++i)
            {
                actions.at(i) = policy_output_tensor[0][i].item<float>();
                actions_scaled.at(i) = actions.at(i) * action_scale;
            }
            for(int i = 0; i < 12; ++i)
            { 
                jpos_des.at(i) = actions_scaled.at(r2s_index_map[i]) + stand_pos.at(i);
            }
        }
    }
    std::vector<float> GetLog()
    {
        // record input, output and other info into a vector
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        return log;
    }

    // real2sim joint index mapping, for policies trained in IsaacGym
    // real: 0-FR_hip, 1-FR_thigh, 2-FR_calf,
    //       3-FL_hip, 4-FL_thigh, 5-FL_calf,
    //       6-RR_hip, 7-RR_thigh, 8-RR_calf,
    //       9-RL_hip, 10-RL_thigh, 11-RL_calf
    // sim:  0-FL_hip, 1-FL_thigh, 2-FL_calf,
    //       3-FR_hip, 4-FR_thigh, 5-FR_calf,
    //       6-RL_hip, 7-RL_thigh, 8-RL_calf,
    //       9-RR_hip, 10-RR_thigh, 11-RR_calf
    uint16_t r2s_index_map[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::string config_file_name;
    bool use_genesis;
    
    // observation
    std::array<float, 3> base_ang_vel;
    std::array<float, 3> projected_gravity;
    std::array<float, 3> cmd;
    std::array<float, 12> jpos_processed;       //joint sequence: sim
    std::array<float, 12> jvel;
    std::array<float, 12> actions;
    int frame_stack;
    int num_single_obs; // length of single step observation
    std::vector<float> single_step_obs; // 用于记录单步观测数据
    std::vector<float> last_obs;        // 用于记录上一步的观测数据
    std::deque<std::vector<float>> history_obs; // 用于记录历史观测数据

    // normalization parameters
    float lin_vel_scale;
    float ang_vel_scale;
    float dof_pos_scale;
    float dof_vel_scale;
    // control params
    float action_scale;
    // NN model
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    void fill_single_step_obs()
    {
        // save last observation
        std::copy(single_step_obs.begin(), single_step_obs.end(), last_obs.begin());
        // update current observation
        single_step_obs.at(0) = cmd.at(0) * lin_vel_scale;
        single_step_obs.at(1) = cmd.at(1) * lin_vel_scale;
        single_step_obs.at(2) = cmd.at(2) * ang_vel_scale;
        for(int i = 0; i < 3; ++i)
        {
            single_step_obs.at(i+3) = projected_gravity.at(i);
            single_step_obs.at(i+6) = base_ang_vel.at(i) * ang_vel_scale;
        }
        for(int i = 0; i < 12; ++i)
        {
            single_step_obs.at(i+9) = jpos_processed.at(i) * dof_pos_scale;
            single_step_obs.at(i+21) = jvel.at(i) * dof_vel_scale;
            single_step_obs.at(i+33) = actions.at(i);
        }
    }
};

/**
 * Isaac Gym phase locomotion (go2_trot / go2_jump): 47×10 stacked obs.
 * Clock sin/cos + WASD/JL velocity commands. Joint order FL/FR/RL/RR.
 */
class GymPhaseWalkController : public BasicUserController
{
public:
    GymPhaseWalkController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        euler.fill(0.0);
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        GymPhaseWalkCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        euler_scale = cfg.euler_scale;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        frame_stack = cfg.frame_stack;
        num_single_obs = cfg.num_single_obs;
        startup_steps = cfg.startup_steps;
        cycle_time = std::max(1.0e-6f, cfg.cycle_time);
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "Load " << policy_name
                  << "  obs=" << (frame_stack * num_single_obs)
                  << "  cycle_time=" << cycle_time
                  << "  startup=" << startup_steps << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)gamepad;
        actions.fill(0.0);
        cmd.fill(0.0);
        policy_step = 0;
        float roll = 0.f, pitch = 0.f, yaw = 0.f;
        quat_wxyz_to_rpy(robot_interface.quat.at(0), robot_interface.quat.at(1),
                         robot_interface.quat.at(2), robot_interface.quat.at(3),
                         roll, pitch, yaw);
        yaw0_ = yaw;
        copy_robot_state(robot_interface);
        fill_single_step_obs();
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "[phase_walk] prefill " << frame_stack
                  << " hist frames, cycle_time=" << cycle_time
                  << " yaw0=" << yaw0_ << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        copy_robot_state(robot_interface);
        cmd.at(0) = gamepad.ly * cmd_lin_x_scale;
        cmd.at(1) = -gamepad.lx * cmd_lin_y_scale;
        cmd.at(2) = -gamepad.rx * cmd_ang_z_scale;
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        fill_single_step_obs();
        history_obs.pop_front();
        history_obs.push_back(single_step_obs);

        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        for (int i = 0; i < frame_stack; ++i)
        {
            for (int j = 0; j < num_single_obs; ++j)
            {
                policy_input_tensor[0][i * num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> sim_actions{};
        for (int i = 0; i < 12; ++i)
        {
            sim_actions.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
        }

        const bool warmup = policy_step < startup_steps;
        if (warmup)
        {
            actions.fill(0.0f);
            jpos_des = stand_pos;
        }
        else if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
                jpos_des.at(i) = stand_pos.at(i) + actions.at(i) * action_scale;
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
            }
            for (int i = 0; i < 12; ++i)
            {
                jpos_des.at(i) = stand_pos.at(i) + actions.at(r2s_index_map[i]) * action_scale;
            }
        }
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    uint16_t r2s_index_map[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::string config_file_name;
    bool use_genesis = false;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> euler{};
    std::array<float, 3> cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    int frame_stack = 10;
    int num_single_obs = 47;
    int startup_steps = 25;
    int policy_step = 0;
    float cycle_time = 0.5f;
    float yaw0_ = 0.0f;
    std::vector<float> single_step_obs;
    std::deque<std::vector<float>> history_obs;
    float lin_vel_scale = 2.0f;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float euler_scale = 1.0f;
    float cmd_lin_x_scale = 1.0f;
    float cmd_lin_y_scale = 1.0f;
    float cmd_ang_z_scale = 1.0f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    static void quat_wxyz_to_rpy(float w, float x, float y, float z,
                                 float &roll, float &pitch, float &yaw)
    {
        roll = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
        float sinp = 2.0f * (w * y - z * x);
        sinp = std::max(-1.0f, std::min(1.0f, sinp));
        pitch = std::asin(sinp);
        yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    }

    static float wrap_to_pi(float a)
    {
        const float pi = static_cast<float>(M_PI);
        while (a > pi)
        {
            a -= 2.0f * pi;
        }
        while (a < -pi)
        {
            a += 2.0f * pi;
        }
        return a;
    }

    static float wrap_pi_hi(float a)
    {
        return (a > static_cast<float>(M_PI)) ? (a - 2.0f * static_cast<float>(M_PI)) : a;
    }

protected:
    void copy_robot_state(BasicRobotInterface &robot_interface)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        float roll = 0.f, pitch = 0.f, yaw = 0.f;
        quat_wxyz_to_rpy(robot_interface.quat.at(0), robot_interface.quat.at(1),
                         robot_interface.quat.at(2), robot_interface.quat.at(3),
                         roll, pitch, yaw);
        euler.at(0) = wrap_pi_hi(roll);
        euler.at(1) = wrap_pi_hi(pitch);
        euler.at(2) = wrap_pi_hi(wrap_to_pi(yaw - yaw0_));
        if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(r2s_index_map[i]) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(r2s_index_map[i]) = robot_interface.jvel.at(i);
            }
        }
    }

    void fill_single_step_obs()
    {
        single_step_obs.assign(num_single_obs, 0.0f);
        const float t = static_cast<float>(policy_step) * dt;
        const float phase = t / cycle_time;
        const float two_pi = 2.0f * static_cast<float>(M_PI);
        single_step_obs.at(0) = clip(std::sin(two_pi * phase), clip_observations);
        single_step_obs.at(1) = clip(std::cos(two_pi * phase), clip_observations);
        single_step_obs.at(2) = clip(cmd.at(0) * lin_vel_scale, clip_observations);
        single_step_obs.at(3) = clip(cmd.at(1) * lin_vel_scale, clip_observations);
        single_step_obs.at(4) = clip(cmd.at(2) * ang_vel_scale, clip_observations);
        for (int i = 0; i < 3; ++i)
        {
            single_step_obs.at(5 + i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            single_step_obs.at(8 + i) = clip(euler.at(i) * euler_scale, clip_observations);
        }
        for (int i = 0; i < 12; ++i)
        {
            single_step_obs.at(11 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            single_step_obs.at(23 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            single_step_obs.at(35 + i) = clip(actions.at(i), clip_observations);
        }
    }
};
/**
 * Navigation controller: WTW walking + newtest Lidar/A* planner.
 * Does not modify WTWController; joystick Sit/Stand/Ctrl stay in the framework.
 *
 * After Ctrl:
 *   auto     body-frame goal (yaml default_goal_body, 2.5 m ahead of current yaw)
 *   G / X    cycle preset_goals (sim); on real local-odom re-set ahead goal
 *   D-pad    nudge goal 0.5 m (body frame), rebuild map
 *   B        tap start / stop following the path (not hold; do not hold L1)
 *   stick    manual velocity (pauses auto-nav; threshold 0.40)
 *
 * Real: mcf off usually kills rt/sportmodestate → local cmd+IMU odom fallback.
 */
class NavController : public GymPhaseWalkController
{
public:
    NavController(const std::string &cfg_file) : GymPhaseWalkController(cfg_file) {}

    void loadParam() override
    {
        GymPhaseWalkController::loadParam();
        NavCfg ncfg(config_file_name);
        default_goal_body_x_ = ncfg.default_goal_body_x;
        default_goal_body_y_ = ncfg.default_goal_body_y;
        goal_world_ = {ncfg.goal_world_x, ncfg.goal_world_y};
        preset_ids_ = ncfg.preset_ids;
        preset_xy_.clear();
        for (size_t i = 0; i < ncfg.preset_x.size(); ++i)
        {
            preset_xy_.push_back({ncfg.preset_x[i], ncfg.preset_y[i]});
        }
        if (preset_xy_.empty())
        {
            preset_ids_.push_back("far");
            preset_xy_.push_back(goal_world_);
        }
        preset_i_ = 0;

        // autonomy_stack_go2 localPlanner + pathFollower → WTW cmd
        planner_.cfg.nav_speed = ncfg.nav_speed;
        planner_.cfg.goal_reach_dist = ncfg.goal_reach_dist;
        planner_.cfg.goal_reach_hold_frames = ncfg.goal_reach_hold_frames;
        planner_.cfg.replan_interval = ncfg.replan_interval;
        planner_.cfg.look_ahead_dis = ncfg.lookahead;
        planner_.cfg.hard_stop_dist = ncfg.hard_stop_dist;
        planner_.cfg.hard_stop_release_dist = ncfg.hard_stop_release_dist;
        planner_.cfg.hard_stop_cone_deg = ncfg.hard_stop_cone_deg;
        planner_.cfg.forbid_reverse = ncfg.forbid_reverse;
        planner_.cfg.two_way_drive = false;
        planner_.cfg.vx_min = ncfg.vx_min;
        planner_.cfg.vx_max = ncfg.vx_max;
        planner_.cfg.vy_min = ncfg.vy_min;
        planner_.cfg.vy_max = ncfg.vy_max;
        planner_.cfg.w_min = ncfg.w_min;
        planner_.cfg.w_max = ncfg.w_max;
        // Cap yaw to stick-friendly range even if yaml is wider.
        planner_.cfg.w_min = std::max(planner_.cfg.w_min, -0.8f);
        planner_.cfg.w_max = std::min(planner_.cfg.w_max, 0.8f);
        // wz 上限 45→30：限制满速 0.785→0.52 rad/s，避免 dir_diff 跳变时 wz 满速左右摆
        planner_.cfg.max_yaw_rate_deg = 30.f;
        // 航向增益降（1.5→0.7 / 1.6→0.9）：path library 每 3 帧重选 group，
        // path_dir 跳变→dir_diff 跳变→wz P 控制器 overshoot 原地振荡
        // 降增益减 overshoot，配合 look_ahead_dis=0.80 取更远点稳 target
        planner_.cfg.yaw_rate_gain = 0.7f;
        planner_.cfg.stop_yaw_rate_gain = 0.9f;
        planner_.cfg.point_per_path_thre = 4.f;
        planner_.cfg.max_cloud_pts = 180;
        planner_.cfg.safety_ignore_range = 0.48f;
        planner_.cfg.adjacent_range = std::min(ncfg.lidar_range, 3.5f);
        planner_.cfg.min_rel_z = ncfg.occupancy_z_min;
        planner_.cfg.max_rel_z = ncfg.occupancy_z_max;

        fs::path param_dir = fs::path(config_file_name).parent_path();
        fs::path path_folder = ncfg.path_folder.empty()
                                   ? (param_dir / "autonomy_paths")
                                   : (ncfg.path_folder.front() == '/'
                                          ? fs::path(ncfg.path_folder)
                                          : (param_dir / ncfg.path_folder));
        if (!planner_.load(path_folder.string()))
        {
            std::cerr << "[nav] FATAL: autonomy path library missing at " << path_folder
                      << std::endl;
            std::exit(EXIT_FAILURE);
        }

        sensors_.pose_topic = ncfg.pose_topic;
        sensors_.lidar_topic = ncfg.lidar_topic;
        sensors_.slam_pose_file = ncfg.slam_pose_file;
        sensors_.slam_pose_max_age_s = ncfg.slam_pose_max_age_s;
        sensors_.prefer_slam_pose = ncfg.prefer_slam_pose;
        sensors_.lidar_range = ncfg.lidar_range;
        sensors_.lidar_body_offset_x = ncfg.lidar_body_offset_x;
        sensors_.lidar_body_offset_y = ncfg.lidar_body_offset_y;
        sensors_.lidar_scan_z = ncfg.lidar_scan_z;
        sensors_.occupancy_z_min = ncfg.occupancy_z_min;
        sensors_.occupancy_z_max = ncfg.occupancy_z_max;
        sensors_.ray_stop_margin = ncfg.ray_stop_margin;
        sensors_.lidar_min_range = ncfg.lidar_min_range;
        sensors_.start();
        std::cout << "[nav] backend=autonomy_stack localPlanner+pathFollower  walking=wtw"
                  << "  pose=" << sensors_.pose_topic
                  << "  slam_file=" << sensors_.slam_pose_file
                  << "  prefer_slam=" << (sensors_.prefer_slam_pose ? "true" : "false")
                  << "  lidar=" << sensors_.lidar_topic
                  << "  paths=" << path_folder
                  << "  nav_speed=" << planner_.cfg.nav_speed
                  << "  vx_cap=" << planner_.cfg.vx_max
                  << (is_real_robot ? "  (real)" : "  (sim)")
                  << std::endl;
        std::cout << "[nav] after Ctrl: auto goal = heading + ("
                  << default_goal_body_x_ << ", " << default_goal_body_y_
                  << ") m  X=cycle presets  B=start/stop  arrows=nudge"
                  << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad) override
    {
        // 先预填 history_obs（trot 首帧需要），再重置 planner
        GymPhaseWalkController::reset(robot_interface, gamepad);
        planner_.reset();
        navigating_ = false;
        step_ = 0;
        arrived_frames_ = 0;
        last_hits_.clear();
        printed_pose_warn_ = false;
        printed_lidar_warn_ = false;
        need_auto_goal_ = true;
        preset_i_ = 0;
        agent_drive_ = false;
        agent_arrived_ = false;
        agent_has_world_ = false;
        // Real robot: mcf is off → sportmodestate usually stops. Start a local
        // frame at Ctrl so auto goal (heading + 2.5m) still works.
        local_odom_active_ = !sensors_.pose_valid();
        local_pos_ = {0.f, 0.f};
        prev_cmd_ = {0.f, 0.f, 0.f};
        if (local_odom_active_)
        {
            std::cout << "[nav] no " << sensors_.pose_topic
                      << " yet → local odom at Ctrl (common after mcf off)"
                      << std::endl;
        }
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad) override
    {
        // trot obs 用相对 yaw0_ 的 euler + Isaac 序 jpos；委托基类 copy_robot_state
        // （按 r2s_index_map 转序，trot.pt 训练即为 Isaac 序）。
        GymPhaseWalkController::copy_robot_state(robot_interface);

        // Fallback yaw from LowState IMU; SLAM/sport pose overrides when valid.
        const float yaw_imu = robot_interface.rpy.at(2);
        sensors_.refresh();
        NavVec2 robot{0.f, 0.f};
        float yaw = yaw_imu;
        const char *pose_src = "none";

        if (sensors_.pose_valid())
        {
            robot = sensors_.position();
            yaw = sensors_.yaw();
            pose_src = sensors_.pose_source(); // slam | sport
            local_odom_active_ = false;
        }
        else
        {
            // Integrate last body-frame cmd in world using IMU yaw.
            if (!local_odom_active_)
            {
                local_odom_active_ = true;
                local_pos_ = {0.f, 0.f};
                if (!printed_pose_warn_)
                {
                    std::cout << "[nav] no slam/sport pose → local odom"
                              << " (start Point-LIO bridge for slam)"
                              << std::endl;
                    printed_pose_warn_ = true;
                }
            }
            const float c = std::cos(yaw);
            const float s = std::sin(yaw);
            const float dtt = std::max(dt, 1.0e-4f);
            local_pos_.x += (c * prev_cmd_[0] - s * prev_cmd_[1]) * dtt;
            local_pos_.y += (s * prev_cmd_[0] + c * prev_cmd_[1]) * dtt;
            robot = local_pos_;
            pose_src = "local";
        }

        if (need_auto_goal_)
        {
            if (agent_drive_ && agent_has_world_)
            {
                apply_world_goal(robot, {agent_world_x_, agent_world_y_}, "agent-world");
            }
            else if (agent_drive_)
            {
                apply_world_goal(robot,
                                 body_offset_to_world(robot, yaw, agent_body_x_, agent_body_y_),
                                 "agent-body");
            }
            else
            {
                apply_world_goal(robot, body_offset_to_world(robot, yaw),
                                 local_odom_active_ ? "auto-local" : "auto");
            }
            need_auto_goal_ = false;
            if (agent_drive_)
            {
                navigating_ = true;
                arrived_frames_ = 0;
                agent_arrived_ = false;
                std::cout << "[nav] agent START  goal=(" << planner_.goal.x << ", "
                          << planner_.goal.y << ")  speed=" << planner_.cfg.nav_speed
                          << std::endl;
            }
        }

        if (!printed_lidar_warn_ && !sensors_.lidar_valid())
        {
            std::cout << "[nav] waiting for " << sensors_.lidar_topic
                      << " (no lidar → straight creep toward goal)" << std::endl;
            printed_lidar_warn_ = true;
        }

        const bool l1 = gamepad.L1.pressed;
        // Real sticks drift; keep threshold high so noise does not cancel B-nav.
        const float stick = std::hypot(gamepad.ly, gamepad.lx) + std::fabs(gamepad.rx);
        // Agent injects zero sticks; ignore them so auto-nav is not cancelled.
        const bool manual = !agent_drive_ && stick > 0.40f;
        bool b_toggled_nav = false;

        if (!l1 && gamepad.X.on_press)
        {
            if (local_odom_active_)
            {
                apply_world_goal(robot, body_offset_to_world(robot, yaw), "re-auto");
            }
            else if (preset_xy_.empty())
            {
                apply_world_goal(robot, goal_world_, "default");
            }
            else
            {
                preset_i_ = (preset_i_ + 1) % static_cast<int>(preset_xy_.size());
                const char *name = preset_ids_.empty() ? "preset"
                                                       : preset_ids_.at(static_cast<size_t>(preset_i_)).c_str();
                apply_world_goal(robot, preset_xy_.at(static_cast<size_t>(preset_i_)), name);
            }
        }
        if (!l1 && planner_.has_goal)
        {
            float ndx = 0.f, ndy = 0.f;
            if (gamepad.up.on_press)
            {
                ndx = 0.5f;
            }
            else if (gamepad.down.on_press)
            {
                ndx = -0.5f;
            }
            if (gamepad.left.on_press)
            {
                ndy = 0.5f;
            }
            else if (gamepad.right.on_press)
            {
                ndy = -0.5f;
            }
            if (ndx != 0.f || ndy != 0.f)
            {
                float wx = std::cos(yaw) * ndx - std::sin(yaw) * ndy;
                float wy = std::sin(yaw) * ndx + std::cos(yaw) * ndy;
                planner_.nudge_goal(robot, wx, wy);
                navigating_ = false;
                last_hits_.clear();
                std::cout << "[nav] nudged goal (" << planner_.goal.x << ", "
                          << planner_.goal.y << ")" << std::endl;
            }
        }
        if (!l1 && gamepad.B.on_press)
        {
            if (!planner_.has_goal)
            {
                std::cout << "[nav] no goal yet — wait for Ctrl auto goal, or press X"
                          << std::endl;
            }
            else if (manual && !navigating_)
            {
                std::cout << "[nav] release stick first, then tap B to START" << std::endl;
            }
            else
            {
                navigating_ = !navigating_;
                arrived_frames_ = 0;
                b_toggled_nav = true;
                std::cout << "[nav] " << (navigating_ ? "START" : "STOP")
                          << "  pose=" << pose_src
                          << "  lidar=" << (sensors_.lidar_valid() ? "on" : "off")
                          << "  goal=(" << planner_.goal.x << ", " << planner_.goal.y
                          << ")  dist=" << planner_.dist_to_goal(robot)
                          << std::endl;
            }
        }
        else if (l1 && gamepad.B.on_press)
        {
            std::cout << "[nav] B with L1 = estop lock, not nav start. Release L1, tap B."
                      << std::endl;
        }

        if (manual && !(b_toggled_nav && navigating_))
        {
            if (navigating_)
            {
                std::cout << "[nav] stick override → STOP auto-nav" << std::endl;
            }
            navigating_ = false;
            cmd.at(0) = gamepad.ly;
            cmd.at(1) = -gamepad.lx;
            cmd.at(2) = -gamepad.rx;
        }
        else if (navigating_ && planner_.has_goal)
        {
            const int interval = std::max(1, planner_.cfg.replan_interval);
            if (step_ % interval == 0)
            {
                std::vector<std::pair<NavVec2, NavVec2>> rays;
                last_hits_.clear();
                last_hit_z_.clear();
                sensors_.latest_scan(robot, yaw, last_hits_, rays, &last_hit_z_);
                const bool ok = planner_.replan(robot, yaw, last_hits_, &last_hit_z_);
                if (step_ % 50 == 0)
                {
                    std::cout << "[nav] autonomy path=" << planner_.path.size()
                              << (ok ? " (ok)" : " (blocked/creep)")
                              << " dist=" << planner_.dist_to_goal(robot)
                              << " hits=" << last_hits_.size()
                              << " pose=" << pose_src << std::endl;
                }
            }

            float vx = 0.f, vy = 0.f, wz = 0.f;
            const bool arrived =
                planner_.follow(robot, yaw, std::max(dt, 1.0e-4f), last_hits_, &vx, &vy, &wz);
            cmd.at(0) = vx;
            cmd.at(1) = vy;
            cmd.at(2) = wz;
            if (arrived)
            {
                navigating_ = false;
                agent_arrived_ = true;
                cmd.at(0) = cmd.at(1) = cmd.at(2) = 0.f;
                std::cout << "[nav] arrived" << std::endl;
            }
            else if (step_ % 50 == 0)
            {
                std::cout << "[nav] cmd_vx=" << vx << " vy=" << vy << " wz=" << wz
                          << " nav_speed=" << planner_.cfg.nav_speed
                          << (planner_.hard_stop_active() ? " HARD_STOP" : "")
                          << std::endl;
            }
        }
        else
        {
            cmd.at(0) = cmd.at(1) = cmd.at(2) = 0.f;
        }
        prev_cmd_ = cmd;
        ++step_;
    }

    // Agent: set body-frame (dx, dy) or world (gx, gy) goal and auto-start.
    // Call after reset(); first GetInput applies the goal (needs current pose).
    void agentBegin(float body_x, float body_y, bool has_world, float world_x, float world_y,
                    float speed)
    {
        agent_drive_ = true;
        agent_body_x_ = body_x;
        agent_body_y_ = body_y;
        agent_has_world_ = has_world;
        agent_world_x_ = world_x;
        agent_world_y_ = world_y;
        if (speed > 0.05f)
            planner_.cfg.nav_speed = std::min(speed, planner_.cfg.vx_max);
        agent_arrived_ = false;
        need_auto_goal_ = true;
        navigating_ = false;
    }

    bool agentArrived() const { return agent_arrived_; }
    bool agentNavigating() const { return navigating_; }
    float defaultBodyGoalX() const { return default_goal_body_x_; }
    float defaultBodyGoalY() const { return default_goal_body_y_; }
    float navSpeed() const { return planner_.cfg.nav_speed; }

private:
    NavVec2 body_offset_to_world(NavVec2 robot, float yaw) const
    {
        return body_offset_to_world(robot, yaw, default_goal_body_x_, default_goal_body_y_);
    }

    NavVec2 body_offset_to_world(NavVec2 robot, float yaw, float bx, float by) const
    {
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);
        return {robot.x + c * bx - s * by, robot.y + s * bx + c * by};
    }

    void apply_world_goal(NavVec2 robot, NavVec2 g, const char *src)
    {
        planner_.set_goal(robot, g);
        navigating_ = false;
        arrived_frames_ = 0;
        last_hits_.clear();
        std::cout << "[nav] goal[" << src << "] (" << g.x << ", " << g.y
                  << ")  from pose (" << robot.x << ", " << robot.y
                  << ")  backend=autonomy"
                  << "  lidar=" << (sensors_.lidar_valid() ? "on" : "none")
                  << std::endl;
    }

    AutonomyNavPlanner planner_;
    NavSensors sensors_;
    float default_goal_body_x_ = 2.5f;
    float default_goal_body_y_ = 0.0f;
    NavVec2 goal_world_{5.5f, 5.5f};
    std::vector<std::string> preset_ids_;
    std::vector<NavVec2> preset_xy_;
    int preset_i_ = 0;
    bool need_auto_goal_ = true;
    bool navigating_ = false;
    int step_ = 0;
    int arrived_frames_ = 0;
    std::vector<NavVec2> last_hits_;
    std::vector<float> last_hit_z_;
    bool printed_pose_warn_ = false;
    bool printed_lidar_warn_ = false;
    bool local_odom_active_ = false;
    NavVec2 local_pos_{};
    std::array<float, 3> prev_cmd_{{0.f, 0.f, 0.f}};
    bool agent_drive_ = false;
    bool agent_has_world_ = false;
    bool agent_arrived_ = false;
    float agent_body_x_ = 2.5f;
    float agent_body_y_ = 0.0f;
    float agent_world_x_ = 0.0f;
    float agent_world_y_ = 0.0f;
};

/**
 * Isaac Gym 48-dim stand skill (FL,FR,RL,RR).
 * Used by 后腿倒立 (handstand) and 前腿倒立 (legstand).
 * Joint remap matches TSController when use_genesis=false.
 */
class HandstandController : public BasicUserController
{
public:
    HandstandController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        HandstandCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        frame_stack = cfg.frame_stack;
        num_single_obs = cfg.num_single_obs;
        startup_steps = cfg.startup_steps;
        scripted_recover = cfg.scripted_recover;
        auto_recover = cfg.auto_recover;
        hold_steps = static_cast<int>(cfg.hold_s / std::max(cfg.dt, 1.0e-6f) + 0.5f);
        recover_steps = std::max(1, static_cast<int>(cfg.recover_s / std::max(cfg.dt, 1.0e-6f) + 0.5f));
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "Load " << policy_name
                  << "  obs=" << (frame_stack * num_single_obs)
                  << "  genesis=" << (use_genesis ? "true" : "false")
                  << "  startup=" << startup_steps
                  << "  scripted_recover=" << (scripted_recover ? "true" : "false")
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)robot_interface;
        (void)gamepad;
        actions.fill(0.0);
        policy_step = 0;
        recovering = false;
        holding_quad = false;
        recover_requested = false;
        recover_step = 0;
        printed_recover = false;
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        cmd.at(0) = gamepad.ly * cmd_lin_x_scale;
        cmd.at(1) = -gamepad.lx * cmd_lin_y_scale;
        cmd.at(2) = -gamepad.rx * cmd_ang_z_scale;
        if (scripted_recover && gamepad.A.on_press && !gamepad.L1.pressed)
        {
            recover_requested = true;
        }
        if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(r2s_index_map[i]) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(r2s_index_map[i]) = robot_interface.jvel.at(i);
            }
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        if (scripted_recover && !recovering && !holding_quad)
        {
            if (recover_requested || (auto_recover && policy_step >= hold_steps))
            {
                recovering = true;
                recover_step = 0;
                if (!printed_recover)
                {
                    std::cout << "[handstand] scripted recover start at step=" << policy_step << std::endl;
                    printed_recover = true;
                }
            }
        }
        if (holding_quad)
        {
            jpos_des = stand_pos;
            ++policy_step;
            return;
        }
        if (recovering)
        {
            const float t = std::min(1.0f, static_cast<float>(recover_step) / static_cast<float>(recover_steps));
            fill_recover_target(t);
            ++recover_step;
            if (recover_step >= recover_steps)
            {
                recovering = false;
                holding_quad = true;
                std::cout << "[handstand] recover done, holding quad" << std::endl;
            }
            ++policy_step;
            return;
        }

        fill_single_step_obs();
        history_obs.pop_front();
        history_obs.push_back(single_step_obs);

        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        for (int i = 0; i < frame_stack; ++i)
        {
            for (int j = 0; j < num_single_obs; ++j)
            {
                policy_input_tensor[0][i * num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> sim_actions{};
        for (int i = 0; i < 12; ++i)
        {
            sim_actions.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
        }

        const bool warmup = policy_step < startup_steps;
        if (warmup)
        {
            actions.fill(0.0f);
            jpos_des = stand_pos;
        }
        else if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
                jpos_des.at(i) = stand_pos.at(i) + actions.at(i) * action_scale;
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
            }
            for (int i = 0; i < 12; ++i)
            {
                jpos_des.at(i) = stand_pos.at(i) + actions.at(r2s_index_map[i]) * action_scale;
            }
        }
        ++policy_step;
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    // real: FR,FL,RR,RL  sim(Isaac): FL,FR,RL,RR
    uint16_t r2s_index_map[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::string config_file_name;
    bool use_genesis = false;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 3> cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    int frame_stack = 1;
    int num_single_obs = 48;
    int startup_steps = 75;
    int policy_step = 0;
    bool scripted_recover = false;
    bool auto_recover = true;
    bool recovering = false;
    bool holding_quad = false;
    bool recover_requested = false;
    bool printed_recover = false;
    int hold_steps = 500;
    int recover_steps = 225;
    int recover_step = 0;
    std::vector<float> single_step_obs;
    std::deque<std::vector<float>> history_obs;
    float lin_vel_scale = 2.0f;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float cmd_lin_x_scale = 0.4f;
    float cmd_lin_y_scale = 0.0f;
    float cmd_ang_z_scale = 0.4f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    static float smoothstep(float x)
    {
        x = std::max(0.0f, std::min(1.0f, x));
        return x * x * (3.0f - 2.0f * x);
    }

    // Combo scripted recover poses, converted Isaac FL/FR/RL/RR -> real FR/FL/RR/RL.
    void fill_recover_target(float t)
    {
        static const std::array<float, 12> hs_des = {
            0.0f, 0.8f, -1.5f, 0.0f, 0.8f, -1.5f, 0.0f, 2.25f, -1.75f, 0.0f, 2.25f, -1.75f};
        static const std::array<float, 12> prone = {
            0.0f, 0.35f, -1.25f, 0.0f, 0.35f, -1.25f, -0.05f, 1.35f, -1.65f, 0.05f, 1.35f, -1.65f};
        static const std::array<float, 12> low = {
            -0.08f, 0.95f, -1.55f, 0.08f, 0.95f, -1.55f, -0.12f, 1.05f, -1.55f, 0.12f, 1.05f, -1.55f};
        const std::array<float, 12> *a = &hs_des;
        const std::array<float, 12> *b = &prone;
        float u = 0.0f;
        if (t < 0.38f)
        {
            u = smoothstep(t / 0.38f);
        }
        else if (t < 0.72f)
        {
            a = &prone;
            b = &low;
            u = smoothstep((t - 0.38f) / 0.34f);
        }
        else
        {
            a = &low;
            b = &stand_pos;
            u = smoothstep((t - 0.72f) / 0.28f);
        }
        for (int i = 0; i < 12; ++i)
        {
            jpos_des.at(i) = (*a)[i] * (1.0f - u) + (*b)[i] * u;
        }
    }

    void fill_single_step_obs()
    {
        single_step_obs.assign(num_single_obs, 0.0f);
        for (int i = 0; i < 3; ++i)
        {
            single_step_obs.at(3 + i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            single_step_obs.at(6 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        single_step_obs.at(9) = clip(cmd.at(0) * lin_vel_scale, clip_observations);
        single_step_obs.at(10) = clip(cmd.at(1) * lin_vel_scale, clip_observations);
        single_step_obs.at(11) = clip(cmd.at(2) * ang_vel_scale, clip_observations);
        for (int i = 0; i < 12; ++i)
        {
            single_step_obs.at(12 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            single_step_obs.at(24 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            single_step_obs.at(36 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

class LegstandController : public HandstandController
{
public:
    using HandstandController::HandstandController;
};

/**
 * Isaac Gym 49-dim timed front-leg stand (remain_norm + policy recover).
 * Does not replace LegstandController / legstand.pt.
 * Clock starts after startup_steps. A (no L1) forces recover early.
 */
class LegstandTimedController : public BasicUserController
{
public:
    LegstandTimedController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        LegstandTimedCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        frame_stack = cfg.frame_stack;
        num_single_obs = cfg.num_single_obs;
        startup_steps = cfg.startup_steps;
        rise_s = cfg.rise_s;
        default_hold_s = cfg.hold_s;
        hold_s_min = cfg.hold_s_min;
        hold_s_max = cfg.hold_s_max;
        recover_s = cfg.recover_s;
        hold_s = default_hold_s;
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "Load " << policy_name
                  << "  obs=" << (frame_stack * num_single_obs)
                  << "  genesis=" << (use_genesis ? "true" : "false")
                  << "  startup=" << startup_steps
                  << "  rise_s=" << rise_s
                  << "  hold_s=" << hold_s
                  << "  recover_s=" << recover_s
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)robot_interface;
        (void)gamepad;
        actions.fill(0.0);
        policy_step = 0;
        recover_requested = false;
        printed_recover = false;
        stand_command = 0.0f;
        remain_norm = 1.0f;
        hold_s = default_hold_s;
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
    }

    // Agent: duration_s means inverted-hold seconds (clamped to train range).
    void setHoldDuration(float s)
    {
        if (hold_s_max < hold_s_min)
            hold_s_max = hold_s_min;
        hold_s = std::max(hold_s_min, std::min(hold_s_max, s));
        std::cout << "[legstand_timed] hold_s=" << hold_s << "s" << std::endl;
    }

    float defaultHoldS() const { return default_hold_s; }

    float episodeDurationS() const
    {
        const float warmup = static_cast<float>(startup_steps) * std::max(dt, 1.0e-6f);
        return warmup + rise_s + hold_s + recover_s;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        cmd.at(0) = gamepad.ly * cmd_lin_x_scale;
        cmd.at(1) = -gamepad.lx * cmd_lin_y_scale;
        cmd.at(2) = -gamepad.rx * cmd_ang_z_scale;
        if (gamepad.A.on_press && !gamepad.L1.pressed)
        {
            recover_requested = true;
        }
        if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(r2s_index_map[i]) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(r2s_index_map[i]) = robot_interface.jvel.at(i);
            }
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        update_timed_phase();
        fill_single_step_obs();
        history_obs.pop_front();
        history_obs.push_back(single_step_obs);

        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        for (int i = 0; i < frame_stack; ++i)
        {
            for (int j = 0; j < num_single_obs; ++j)
            {
                policy_input_tensor[0][i * num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> sim_actions{};
        for (int i = 0; i < 12; ++i)
        {
            sim_actions.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
        }

        const bool warmup = policy_step < startup_steps;
        if (warmup)
        {
            actions.fill(0.0f);
            jpos_des = stand_pos;
        }
        else if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
                jpos_des.at(i) = stand_pos.at(i) + actions.at(i) * action_scale;
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                actions.at(i) = sim_actions.at(i);
            }
            for (int i = 0; i < 12; ++i)
            {
                jpos_des.at(i) = stand_pos.at(i) + actions.at(r2s_index_map[i]) * action_scale;
            }
        }
        ++policy_step;
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(stand_command);
        log.push_back(remain_norm);
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    uint16_t r2s_index_map[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::string config_file_name;
    bool use_genesis = false;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 3> cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    int frame_stack = 1;
    int num_single_obs = 49;
    int startup_steps = 75;
    int policy_step = 0;
    bool recover_requested = false;
    bool printed_recover = false;
    float rise_s = 6.0f;
    float hold_s = 10.0f;
    float default_hold_s = 10.0f;
    float hold_s_min = 4.0f;
    float hold_s_max = 12.0f;
    float recover_s = 8.0f;
    float stand_command = 0.0f;
    float remain_norm = 1.0f;
    std::vector<float> single_step_obs;
    std::deque<std::vector<float>> history_obs;
    float lin_vel_scale = 2.0f;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float cmd_lin_x_scale = 0.4f;
    float cmd_lin_y_scale = 0.0f;
    float cmd_ang_z_scale = 0.4f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    void update_timed_phase()
    {
        const int clock_step = std::max(0, policy_step - startup_steps);
        const float t = static_cast<float>(clock_step) * std::max(dt, 1.0e-6f);
        const float hold = std::max(hold_s, 1.0e-3f);
        if (t < rise_s)
        {
            remain_norm = 1.0f;
            stand_command = 0.0f;
        }
        else
        {
            const float t_after_rise = t - rise_s;
            const float t_remain = std::max(0.0f, hold - t_after_rise);
            remain_norm = t_remain / hold;
            stand_command = (t >= (rise_s + hold)) ? 1.0f : 0.0f;
        }
        if (recover_requested)
        {
            remain_norm = 0.0f;
            stand_command = 1.0f;
        }
        if (stand_command > 0.5f)
        {
            cmd.fill(0.0f);
            if (!printed_recover)
            {
                std::cout << "[legstand_timed] recover start at t="
                          << t << "s hold_s=" << hold_s << std::endl;
                printed_recover = true;
            }
        }
    }

    void fill_single_step_obs()
    {
        // 49-dim: zeros(2), stand_command, remain_norm, ang, grav, cmd, dof, vel, act
        single_step_obs.assign(num_single_obs, 0.0f);
        single_step_obs.at(2) = clip(stand_command, clip_observations);
        single_step_obs.at(3) = clip(remain_norm, clip_observations);
        for (int i = 0; i < 3; ++i)
        {
            single_step_obs.at(4 + i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            single_step_obs.at(7 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        single_step_obs.at(10) = clip(cmd.at(0) * lin_vel_scale, clip_observations);
        single_step_obs.at(11) = clip(cmd.at(1) * lin_vel_scale, clip_observations);
        single_step_obs.at(12) = clip(cmd.at(2) * ang_vel_scale, clip_observations);
        for (int i = 0; i < 12; ++i)
        {
            single_step_obs.at(13 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            single_step_obs.at(25 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            single_step_obs.at(37 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

/**
 * Isaac Gym 49-dim timed rear-leg handstand (remain_norm + policy recover).
 * Does not replace HandstandController / handstand.pt.
 * Same clock/obs layout as LegstandTimedController; different yaml + JIT.
 */
class HandstandTimedController : public LegstandTimedController
{
public:
    using LegstandTimedController::LegstandTimedController;

    void setHoldDuration(float s)
    {
        if (hold_s_max < hold_s_min)
            hold_s_max = hold_s_min;
        hold_s = std::max(hold_s_min, std::min(hold_s_max, s));
        std::cout << "[handstand_timed] hold_s=" << hold_s << "s" << std::endl;
    }
};

/**
 * Genesis circling gait from go2_train_turn: 45-dim obs, FR/FL/RR/RL.
 * Default command is the trained circle (vx=0.3, wz=0.6). WASD/JL override
 * when stick leaves the deadzone. 1-step action latency like Go2Env.
 */
class TurnController : public BasicUserController
{
public:
    TurnController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        TurnCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        lin_vel_scale = cfg.lin_vel_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        num_obs = cfg.num_obs;
        auto_cmd = cfg.auto_cmd;
        default_cmd.at(0) = cfg.cmd_x;
        default_cmd.at(1) = cfg.cmd_y;
        default_cmd.at(2) = cfg.cmd_z;
        joystick_deadzone = cfg.joystick_deadzone;
        startup_steps = std::max(0, cfg.startup_steps);
        action_rate_limit = cfg.action_rate_limit;
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        obs.assign(num_obs, 0.0f);
        std::cout << "Load " << policy_name
                  << "  obs=" << num_obs
                  << "  auto_cmd=" << (auto_cmd ? "true" : "false")
                  << "  circle=(" << default_cmd.at(0) << ","
                  << default_cmd.at(1) << "," << default_cmd.at(2) << ")"
                  << "  kp/kd=" << ctrl_kp << "/" << ctrl_kd
                  << "  dA/step<=" << action_rate_limit
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)gamepad;
        cmd = default_cmd;
        policy_step = 0;
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            const float a = clip((robot_interface.jpos.at(i) - stand_pos.at(i)) / std::max(action_scale, 1.0e-6f),
                                 clip_actions_lim);
            actions.at(i) = a;
            last_actions.at(i) = a;
            amax = std::max(amax, std::fabs(a));
        }
        obs.assign(num_obs, 0.0f);
        std::cout << "[turn] reset warm_start |a|_max=" << amax
                  << " cmd=(" << cmd.at(0) << "," << cmd.at(1) << "," << cmd.at(2) << ")"
                  << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        const float stick_x = gamepad.ly;
        const float stick_y = -gamepad.lx;
        const float stick_w = -gamepad.rx;
        const float stick_mag = std::max({std::fabs(stick_x), std::fabs(stick_y), std::fabs(stick_w)});
        if (!auto_cmd || stick_mag > joystick_deadzone)
        {
            cmd.at(0) = stick_x * cmd_lin_x_scale;
            cmd.at(1) = stick_y * cmd_lin_y_scale;
            cmd.at(2) = stick_w * cmd_ang_z_scale;
        }
        else
        {
            cmd = default_cmd;
        }
        for (int i = 0; i < 12; ++i)
        {
            jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
            jvel.at(i) = robot_interface.jvel.at(i);
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        if (startup_steps > 0 && policy_step <= startup_steps)
        {
            jpos_des = stand_pos;
            return;
        }

        fill_obs();
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for (int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> exec = last_actions;
        std::array<float, 12> new_action{};
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            new_action.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
        }
        rate_limit_action(new_action, last_actions, action_rate_limit);
        for (int i = 0; i < 12; ++i)
        {
            amax = std::max(amax, std::fabs(new_action.at(i)));
        }
        last_actions = new_action;
        actions = new_action;
        for (int i = 0; i < 12; ++i)
        {
            jpos_des.at(i) = stand_pos.at(i) + exec.at(i) * action_scale;
        }
        if (policy_step == 1)
        {
            std::cout << "[turn] first policy |a|_max=" << amax
                      << " cmd=(" << cmd.at(0) << "," << cmd.at(1) << "," << cmd.at(2) << ")"
                      << std::endl;
        }
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    std::string config_file_name;
    bool use_genesis = true;
    bool auto_cmd = true;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 3> cmd{};
    std::array<float, 3> default_cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    std::array<float, 12> last_actions{};
    int num_obs = 45;
    int policy_step = 0;
    int startup_steps = 0;
    std::vector<float> obs;
    float lin_vel_scale = 2.0f;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float cmd_lin_x_scale = 0.5f;
    float cmd_lin_y_scale = 0.3f;
    float cmd_ang_z_scale = 0.8f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    float joystick_deadzone = 0.15f;
    float action_rate_limit = 1.5f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    void fill_obs()
    {
        obs.assign(num_obs, 0.0f);
        for (int i = 0; i < 3; ++i)
        {
            obs.at(i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            obs.at(3 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        obs.at(6) = clip(cmd.at(0) * lin_vel_scale, clip_observations);
        obs.at(7) = clip(cmd.at(1) * lin_vel_scale, clip_observations);
        obs.at(8) = clip(cmd.at(2) * ang_vel_scale, clip_observations);
        for (int i = 0; i < 12; ++i)
        {
            obs.at(9 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            obs.at(21 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            obs.at(33 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

/**
 * Genesis backflip: 60-dim phase obs, FR/FL/RR/RL, 1-step latency.
 * After episode_s + extra_s, hold last joint target. A (no L1) replays.
 */
class BackflipController : public BasicUserController
{
public:
    BackflipController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        BackflipCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        num_obs = cfg.num_obs;
        startup_steps = std::max(0, cfg.startup_steps);
        max_steps = std::max(1, static_cast<int>(cfg.episode_s / std::max(cfg.dt, 1.0e-6f) + 0.5f));
        extra_steps = std::max(0, static_cast<int>(cfg.extra_s / std::max(cfg.dt, 1.0e-6f) + 0.5f));
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        obs.assign(num_obs, 0.0f);
        std::cout << "Load " << policy_name
                  << "  obs=" << num_obs
                  << "  max_steps=" << max_steps
                  << "  extra_steps=" << extra_steps
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)gamepad;
        policy_step = 0;
        skill_step = 0;
        finished = false;
        replay_requested = false;
        printed_done = false;
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            const float a = clip((robot_interface.jpos.at(i) - stand_pos.at(i)) / std::max(action_scale, 1.0e-6f),
                                 clip_actions_lim);
            actions.at(i) = a;
            last_actions.at(i) = a;
            amax = std::max(amax, std::fabs(a));
        }
        obs.assign(num_obs, 0.0f);
        std::cout << "[backflip] reset warm_start |a|_max=" << amax << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        if (gamepad.A.on_press && !gamepad.L1.pressed)
        {
            replay_requested = true;
        }
        for (int i = 0; i < 12; ++i)
        {
            jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
            jvel.at(i) = robot_interface.jvel.at(i);
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        if (replay_requested)
        {
            replay_requested = false;
            skill_step = 0;
            finished = false;
            printed_done = false;
            float amax = 0.0f;
            for (int i = 0; i < 12; ++i)
            {
                const float a = clip(jpos_processed.at(i) / std::max(action_scale, 1.0e-6f), clip_actions_lim);
                actions.at(i) = a;
                last_actions.at(i) = a;
                amax = std::max(amax, std::fabs(a));
            }
            std::cout << "[backflip] replay warm_start |a|_max=" << amax << std::endl;
        }
        if (startup_steps > 0 && policy_step <= startup_steps)
        {
            jpos_des = stand_pos;
            return;
        }

        const int horizon = max_steps + extra_steps;
        if (skill_step >= horizon)
        {
            finished = true;
            if (!printed_done)
            {
                std::cout << "[backflip] done at skill_step=" << skill_step
                          << " hold last target" << std::endl;
                printed_done = true;
            }
            return;
        }

        fill_obs();
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for (int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> exec = last_actions;
        std::array<float, 12> new_action{};
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            new_action.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
            amax = std::max(amax, std::fabs(new_action.at(i)));
        }
        last_actions = new_action;
        actions = new_action;
        for (int i = 0; i < 12; ++i)
        {
            jpos_des.at(i) = stand_pos.at(i) + exec.at(i) * action_scale;
        }
        if (skill_step == 0)
        {
            std::cout << "[backflip] first policy |a|_max=" << amax << std::endl;
        }
        ++skill_step;
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(static_cast<float>(skill_step));
        log.push_back(finished ? 1.0f : 0.0f);
        return log;
    }

    std::string config_file_name;
    bool use_genesis = true;
    bool finished = false;
    bool replay_requested = false;
    bool printed_done = false;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    std::array<float, 12> last_actions{};
    int num_obs = 60;
    int policy_step = 0;
    int skill_step = 0;
    int startup_steps = 0;
    int max_steps = 100;
    int extra_steps = 25;
    std::vector<float> obs;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.5f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    void fill_obs()
    {
        obs.assign(num_obs, 0.0f);
        const int phase_step = std::min(skill_step, max_steps);
        const float phase = static_cast<float>(M_PI) * static_cast<float>(phase_step) /
                            static_cast<float>(std::max(1, max_steps));
        for (int i = 0; i < 3; ++i)
        {
            obs.at(i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            obs.at(3 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        for (int i = 0; i < 12; ++i)
        {
            obs.at(6 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            obs.at(18 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            obs.at(30 + i) = clip(actions.at(i), clip_observations);
            obs.at(42 + i) = clip(last_actions.at(i), clip_observations);
        }
        obs.at(54) = clip(std::sin(phase), clip_observations);
        obs.at(55) = clip(std::cos(phase), clip_observations);
        obs.at(56) = clip(std::sin(phase / 2.0f), clip_observations);
        obs.at(57) = clip(std::cos(phase / 2.0f), clip_observations);
        obs.at(58) = clip(std::sin(phase / 4.0f), clip_observations);
        obs.at(59) = clip(std::cos(phase / 4.0f), clip_observations);
    }
};

class BackflipDoubleController : public BackflipController
{
public:
    using BackflipController::BackflipController;
};


class TrotController : public GymPhaseWalkController
{
public:
    using GymPhaseWalkController::GymPhaseWalkController;
};

class WalkJumpController : public GymPhaseWalkController
{
public:
    using GymPhaseWalkController::GymPhaseWalkController;
};

/**
 * Isaac Gym go2_spring_jump: 47×10 stacked obs, FL/FR/RL/RR.
 * Matches go2_eval_spring_jump_gym_policy.py / combo run_spring_jump_phase:
 * command=[jump_distance, 0, jump_flag], 0.5s zero-action warmup, jump_frame=55.
 */
class SpringJumpController : public BasicUserController
{
public:
    SpringJumpController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        euler.fill(0.0);
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        SpringJumpCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        euler_scale = cfg.euler_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        frame_stack = cfg.frame_stack;
        num_single_obs = cfg.num_single_obs;
        startup_steps = cfg.startup_steps;
        jump_frame = cfg.jump_frame;
        jump_distance = cfg.jump_distance;
        auto_jump = cfg.auto_jump;
        tau_limit = cfg.tau_limit;
        // Keep kp/kd = yaml (20/0.5) like Genesis eval. Clip |tau| on every CTRL
        // step: MJCF ctrlrange only applies in sim, not on the real robot.
        tau_lim.fill(tau_limit);
        per_joint_pd = true;
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
            kp_joint.at(i) = ctrl_kp;
            kd_joint.at(i) = ctrl_kd;
        }
        single_step_obs.assign(num_single_obs, 0.0f);
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "Load " << policy_name
                  << "  obs=" << (frame_stack * num_single_obs)
                  << "  jump_frame=" << jump_frame
                  << "  auto_jump=" << (auto_jump ? "true" : "false")
                  << "  tau_limit=" << tau_limit
                  << " (C++ clip kp/kd, all 12 joints)"
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)gamepad;
        policy_step = 0;
        jump_flag = 0.0f;
        jump_triggered = false;
        printed_jump = false;
        cmd.at(0) = jump_distance;
        cmd.at(1) = 0.0f;
        cmd.at(2) = 0.0f;
        // Backflip-style warm start: first applied action holds the current pose
        // instead of snapping to zero. Convert Unitree joints into Isaac action order.
        float roll = 0.f, pitch = 0.f, yaw = 0.f;
        quat_wxyz_to_rpy(robot_interface.quat.at(0), robot_interface.quat.at(1),
                         robot_interface.quat.at(2), robot_interface.quat.at(3),
                         roll, pitch, yaw);
        yaw0_ = yaw;
        copy_robot_state(robot_interface);
        float amax = 0.0f;
        actions.fill(0.0f);
        for (int i = 0; i < 12; ++i)
        {
            const float a = clip(jpos_raw.at(i) - stand_pos.at(i), clip_actions_lim * action_scale) /
                            std::max(action_scale, 1.0e-6f);
            actions.at(r2s_index_map[i]) = clip(a, clip_actions_lim);
            amax = std::max(amax, std::fabs(actions.at(r2s_index_map[i])));
        }
        last_actions = actions;
        fill_single_step_obs();
        history_obs.assign(frame_stack, single_step_obs);
        std::cout << "[spring_jump] prefill " << frame_stack
                  << " hist frames, jump_distance=" << jump_distance
                  << " startup=" << startup_steps
                  << " jump_frame=" << jump_frame
                  << " tau_limit=" << tau_limit
                  << " warm_start |a|_max=" << amax
                  << " yaw0=" << yaw0_ << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        copy_robot_state(robot_interface);
        // Q+C is Ctrl (L1+A). A without L1 is manual jump — ignore until warmup
        // ends, otherwise jump_flag=1 on four-foot standing with empty motion.
        if (gamepad.A.on_press && !gamepad.L1.pressed && policy_step >= startup_steps)
        {
            jump_triggered = true;
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        if (auto_jump && policy_step >= jump_frame)
        {
            jump_triggered = true;
        }
        jump_flag = jump_triggered ? 1.0f : 0.0f;
        if (jump_triggered && !printed_jump)
        {
            std::cout << "[spring_jump] jump flag = 1 at policy_step=" << policy_step << std::endl;
            printed_jump = true;
        }
        cmd.at(0) = jump_distance;
        cmd.at(1) = 0.0f;
        cmd.at(2) = jump_flag;

        fill_single_step_obs();
        history_obs.pop_front();
        history_obs.push_back(single_step_obs);

        torch::Tensor policy_input_tensor = torch::zeros({1, frame_stack * num_single_obs});
        for (int i = 0; i < frame_stack; ++i)
        {
            for (int j = 0; j < num_single_obs; ++j)
            {
                policy_input_tensor[0][i * num_single_obs + j] = history_obs.at(i).at(j);
            }
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> sim_actions{};
        for (int i = 0; i < 12; ++i)
        {
            sim_actions.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
        }

        const bool warmup = policy_step < startup_steps;
        // Match Genesis eval / official sim2sim: apply the current action this step.
        // Backflip uses 1-step latency because go2_env simulate_action_latency=True;
        // spring_jump eval does not.
        if (warmup)
        {
            actions.fill(0.0f);
            last_actions.fill(0.0f);
            jpos_des = stand_pos;
        }
        else
        {
            actions = sim_actions;
            last_actions = sim_actions;
            if (use_genesis)
            {
                for (int i = 0; i < 12; ++i)
                {
                    jpos_des.at(i) = stand_pos.at(i) + sim_actions.at(i) * action_scale;
                }
            }
            else
            {
                for (int i = 0; i < 12; ++i)
                {
                    jpos_des.at(i) = stand_pos.at(i) + sim_actions.at(r2s_index_map[i]) * action_scale;
                }
            }
        }
        apply_tau_clip_pd(ctrl_kp, ctrl_kd, jpos_raw, jvel_raw, tau_lim);
        if (policy_step == 1 || policy_step == startup_steps)
        {
            float amax = 0.0f;
            for (int i = 0; i < 12; ++i)
            {
                amax = std::max(amax, std::fabs(sim_actions.at(i)));
            }
            std::cout << "[spring_jump] step=" << policy_step
                      << " warmup=" << (warmup ? "1" : "0")
                      << " jump_flag=" << jump_flag
                      << " |a|_max=" << amax
                      << " euler=(" << euler.at(0) << "," << euler.at(1) << ","
                      << euler.at(2) << ")" << std::endl;
        }
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    uint16_t r2s_index_map[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};

    std::string config_file_name;
    bool use_genesis = false;
    bool auto_jump = true;
    bool jump_triggered = false;
    bool printed_jump = false;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> euler{};
    std::array<float, 3> cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jvel{};
    std::array<float, 12> jpos_raw{};
    std::array<float, 12> jvel_raw{};
    std::array<float, 12> actions{};
    std::array<float, 12> last_actions{};
    int frame_stack = 10;
    int num_single_obs = 47;
    int startup_steps = 25;
    int jump_frame = 55;
    int policy_step = 0;
    float jump_flag = 0.0f;
    float jump_distance = 1.0f;
    float tau_limit = 25.0f;
    std::array<float, 12> tau_lim{};
    float yaw0_ = 0.0f;
    std::vector<float> single_step_obs;
    std::deque<std::vector<float>> history_obs;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float euler_scale = 1.0f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    // Isaac get_euler_xyz: quat xyzw, same formula as unitree IMU rpy from wxyz.
    static void quat_wxyz_to_rpy(float w, float x, float y, float z,
                                 float &roll, float &pitch, float &yaw)
    {
        roll = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
        float sinp = 2.0f * (w * y - z * x);
        sinp = std::max(-1.0f, std::min(1.0f, sinp));
        pitch = std::asin(sinp);
        yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    }

    static float wrap_to_pi(float a)
    {
        const float pi = static_cast<float>(M_PI);
        while (a > pi)
        {
            a -= 2.0f * pi;
        }
        while (a < -pi)
        {
            a += 2.0f * pi;
        }
        return a;
    }

    // Match go2_eval_spring_jump / Isaac: wrap only values > pi.
    static float wrap_pi_hi(float a)
    {
        return (a > static_cast<float>(M_PI)) ? (a - 2.0f * static_cast<float>(M_PI)) : a;
    }

    void copy_robot_state(BasicRobotInterface &robot_interface)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.jpos.begin(), robot_interface.jpos.end(), jpos_raw.begin());
        std::copy(robot_interface.jvel.begin(), robot_interface.jvel.end(), jvel_raw.begin());
        float roll = 0.f, pitch = 0.f, yaw = 0.f;
        quat_wxyz_to_rpy(robot_interface.quat.at(0), robot_interface.quat.at(1),
                         robot_interface.quat.at(2), robot_interface.quat.at(3),
                         roll, pitch, yaw);
        euler.at(0) = wrap_pi_hi(roll);
        euler.at(1) = wrap_pi_hi(pitch);
        euler.at(2) = wrap_pi_hi(wrap_to_pi(yaw - yaw0_));
        if (use_genesis)
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(i) = robot_interface.jvel.at(i);
            }
        }
        else
        {
            for (int i = 0; i < 12; ++i)
            {
                jpos_processed.at(r2s_index_map[i]) = robot_interface.jpos.at(i) - stand_pos.at(i);
                jvel.at(r2s_index_map[i]) = robot_interface.jvel.at(i);
            }
        }
    }

    void fill_single_step_obs()
    {
        single_step_obs.assign(num_single_obs, 0.0f);
        single_step_obs.at(2) = clip(cmd.at(0), clip_observations);
        single_step_obs.at(3) = clip(cmd.at(1), clip_observations);
        single_step_obs.at(4) = clip(cmd.at(2), clip_observations);
        for (int i = 0; i < 3; ++i)
        {
            single_step_obs.at(5 + i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            single_step_obs.at(8 + i) = clip(euler.at(i) * euler_scale, clip_observations);
        }
        for (int i = 0; i < 12; ++i)
        {
            single_step_obs.at(11 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            single_step_obs.at(23 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            single_step_obs.at(35 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

/**
 * Genesis hackathon run: 45-dim obs, FR/FL/RR/RL, 1-step latency.
 * Policy loop matches go2_env.py: last_actions start at 0, clip=100,
 * obs=ang*0.25+grav+cmd*1.0+dof+vel*0.05+act, exec previous action.
 * Hold q_des for 20ms like Genesis (do not lerp or slew-limit actions).
 */
class RunController : public BasicUserController
{
public:
    RunController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        RunCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        cmd_obs_scale = cfg.cmd_obs_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        num_obs = cfg.num_obs;
        auto_cmd = cfg.auto_cmd;
        default_cmd.at(0) = cfg.cmd_x;
        default_cmd.at(1) = cfg.cmd_y;
        default_cmd.at(2) = cfg.cmd_z;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        joystick_deadzone = cfg.joystick_deadzone;
        startup_steps = std::max(0, cfg.startup_steps);
        cmd_x_min = cfg.cmd_x_min;
        decel_s = std::max(0.2f, cfg.decel_s);
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        obs.assign(num_obs, 0.0f);
        policy_kp = cfg.ctrl_kp;
        policy_kd = cfg.ctrl_kd;
        cmd_x_max = cfg.cmd_lin_x_scale;
        fill_unitree_tau_lim(tau_lim, cfg.tau_limit_hip, cfg.tau_limit_thigh, cfg.tau_limit_calf);
        action_rate_limit = 0.0f;
        smooth_jpos = false;
        std::cout << "Load " << policy_name
                  << "  obs=" << num_obs
                  << "  hold until W, then vx in [" << cmd_x_min << "," << cmd_x_max << "]"
                  << "  kp/kd=" << policy_kp << "/" << policy_kd
                  << "  last_actions=0, hold q_des 20ms like train"
                  << "  release W -> policy decel " << decel_s << "s then stand"
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)robot_interface;
        (void)gamepad;
        cmd.fill(0.0);
        policy_step = 0;
        live_steps = 0;
        stick_running = false;
        in_decel = false;
        decel_counter = 0;
        first_policy_frame = true;
        last_run_cmd.fill(0.0);
        decel_from.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        ctrl_kp = stand_kp;
        ctrl_kd = stand_kd;
        per_joint_pd = false;
        obs.assign(num_obs, 0.0f);
        std::cout << "[run] reset hold-stand until W; W -> last_actions=0 + policy kp" << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        const float stick_x = gamepad.ly;
        const float span = std::max(1.0e-6f, 1.0f - joystick_deadzone);
        const bool want_run = stick_x > joystick_deadzone;
        if (want_run)
        {
            in_decel = false;
            decel_counter = 0;
            stick_running = true;
            const float u = (stick_x - joystick_deadzone) / span;
            cmd.at(0) = cmd_x_min + u * (std::max(cmd_x_min, cmd_x_max) - cmd_x_min);
            cmd.at(1) = -gamepad.lx * cmd_lin_y_scale;
            cmd.at(2) = -gamepad.rx * cmd_ang_z_scale;
            last_run_cmd = cmd;
        }
        else if (stick_running || in_decel)
        {
            if (!in_decel)
            {
                decel_from = last_run_cmd;
                decel_steps = std::max(
                    1, static_cast<int>(decel_s / std::max(dt, 1.0e-6f) + 0.5f));
                in_decel = true;
                decel_counter = 0;
                std::cout << "[run] decel from vx=" << decel_from.at(0)
                          << " linear over " << (decel_steps * dt) << "s" << std::endl;
            }
            if (in_decel)
            {
                ++decel_counter;
                const float progress = std::min(
                    1.0f, static_cast<float>(decel_counter) / static_cast<float>(decel_steps));
                cmd.at(0) = decel_from.at(0) * (1.0f - progress);
                cmd.at(1) = decel_from.at(1) * (1.0f - progress);
                cmd.at(2) = decel_from.at(2) * (1.0f - progress);
                stick_running = true;
                if (progress >= 1.0f)
                {
                    in_decel = false;
                    stick_running = false;
                    cmd.fill(0.0);
                    std::cout << "[run] decel done, hold stand" << std::endl;
                }
            }
        }
        else
        {
            cmd.fill(0.0);
            stick_running = false;
        }
        for (int i = 0; i < 12; ++i)
        {
            jpos_raw.at(i) = robot_interface.jpos.at(i);
            jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
            jvel.at(i) = robot_interface.jvel.at(i);
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        const bool boot = startup_steps > 0 && policy_step <= startup_steps;
        if (boot || !stick_running)
        {
            first_policy_frame = true;
            ctrl_kp = stand_kp;
            ctrl_kd = stand_kd;
            per_joint_pd = false;
            actions.fill(0.0);
            last_actions.fill(0.0);
            jpos_des = stand_pos;
            return;
        }

        ctrl_kp = policy_kp;
        ctrl_kd = policy_kd;
        per_joint_pd = false;
        if (first_policy_frame)
        {
            actions.fill(0.0);
            last_actions.fill(0.0);
            std::cout << "[run] policy start last_actions=0"
                      << " cmd=(" << cmd.at(0) << "," << cmd.at(1) << "," << cmd.at(2)
                      << ")" << std::endl;
        }

        fill_obs();
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for (int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> exec = last_actions;
        std::array<float, 12> new_action{};
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            new_action.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
            amax = std::max(amax, std::fabs(new_action.at(i)));
        }
        last_actions = new_action;
        actions = new_action;
        for (int i = 0; i < 12; ++i)
        {
            jpos_des.at(i) = stand_pos.at(i) + exec.at(i) * action_scale;
        }
        if (first_policy_frame)
        {
            std::cout << "[run] first policy |a|_max=" << amax
                      << " grav=(" << projected_gravity.at(0) << ","
                      << projected_gravity.at(1) << "," << projected_gravity.at(2)
                      << ")" << std::endl;
            first_policy_frame = false;
        }
        else if (live_steps > 0 && live_steps % 25 == 0)
        {
            std::cout << "[run] step=" << live_steps << " |a|_max=" << amax
                      << " cmd=(" << cmd.at(0) << "," << cmd.at(1) << "," << cmd.at(2)
                      << ")" << std::endl;
        }
        ++live_steps;
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(policy_step));
        return log;
    }

    std::string config_file_name;
    bool use_genesis = true;
    bool auto_cmd = false;
    bool stick_running = false;
    bool first_policy_frame = true;
    bool in_decel = false;
    int live_steps = 0;
    int decel_counter = 0;
    int decel_steps = 100;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 3> cmd{};
    std::array<float, 3> default_cmd{};
    std::array<float, 3> last_run_cmd{};
    std::array<float, 3> decel_from{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jpos_raw{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    std::array<float, 12> last_actions{};
    std::array<float, 12> tau_lim{};
    int num_obs = 45;
    int policy_step = 0;
    int startup_steps = 25;
    std::vector<float> obs;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float cmd_obs_scale = 1.0f;
    float cmd_lin_x_scale = 2.5f;
    float cmd_lin_y_scale = 0.5f;
    float cmd_ang_z_scale = 1.0f;
    float cmd_x_min = 0.0f;
    float cmd_x_max = 2.5f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    float joystick_deadzone = 0.15f;
    float policy_kp = 20.0f;
    float policy_kd = 0.5f;
    float action_rate_limit = 1.5f;
    float decel_s = 2.0f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    void fill_obs()
    {
        obs.assign(num_obs, 0.0f);
        for (int i = 0; i < 3; ++i)
        {
            obs.at(i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            obs.at(3 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        obs.at(6) = clip(cmd.at(0) * cmd_obs_scale, clip_observations);
        obs.at(7) = clip(cmd.at(1) * cmd_obs_scale, clip_observations);
        obs.at(8) = clip(cmd.at(2) * cmd_obs_scale, clip_observations);
        for (int i = 0; i < 12; ++i)
        {
            obs.at(9 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            obs.at(21 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            obs.at(33 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

/**
 * Same run loop as RunController (45-dim, hold until W, policy decel).
 * New weights: go2_run_20260820_094044 / model_250. Does not replace `run`.
 */
class Run250Controller : public RunController
{
public:
    using RunController::RunController;
};

/**
 * Genesis hackathon jump: same 45-dim obs as run. Default cmd=0 (in-place).
 * Policy loop matches go2_env.py (last_actions=0, no action slew limit).
 * Hold q_des 20ms like train. A (no Q) replays.
 */
class JumpController : public BasicUserController
{
public:
    JumpController(const std::string &cfg_file)
    {
        base_ang_vel.fill(0.0);
        projected_gravity.fill(0.0);
        projected_gravity.at(2) = -1.0;
        cmd.fill(0.0);
        jpos_processed.fill(0.0);
        jvel.fill(0.0);
        actions.fill(0.0);
        last_actions.fill(0.0);
        config_file_name = cfg_file;
    }

    void loadParam()
    {
        JumpCfg cfg(config_file_name);
        use_genesis = cfg.use_genesis;
        dt = cfg.dt;
        stand_kp = cfg.stand_kp;
        stand_kd = cfg.stand_kd;
        action_scale = cfg.action_scale;
        ang_vel_scale = cfg.ang_vel_scale;
        dof_pos_scale = cfg.dof_pos_scale;
        dof_vel_scale = cfg.dof_vel_scale;
        cmd_obs_scale = cfg.cmd_obs_scale;
        clip_observations = cfg.clip_observations;
        clip_actions_lim = cfg.clip_actions;
        policy_name = cfg.policy_name;
        ctrl_kp = cfg.ctrl_kp;
        ctrl_kd = cfg.ctrl_kd;
        num_obs = cfg.num_obs;
        auto_cmd = cfg.auto_cmd;
        default_cmd.at(0) = cfg.cmd_x;
        default_cmd.at(1) = cfg.cmd_y;
        default_cmd.at(2) = cfg.cmd_z;
        cmd_lin_x_scale = cfg.cmd_lin_x_scale;
        cmd_lin_y_scale = cfg.cmd_lin_y_scale;
        cmd_ang_z_scale = cfg.cmd_ang_z_scale;
        joystick_deadzone = cfg.joystick_deadzone;
        startup_steps = std::max(0, cfg.startup_steps);
        max_steps = std::max(1, static_cast<int>(cfg.episode_s / std::max(cfg.dt, 1.0e-6f) + 0.5f));
        extra_steps = std::max(0, static_cast<int>(cfg.extra_s / std::max(cfg.dt, 1.0e-6f) + 0.5f));
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = cfg.stand_pos.at(i);
            sit_pos.at(i) = cfg.sit_pos.at(i);
        }
        obs.assign(num_obs, 0.0f);
        policy_kp = cfg.ctrl_kp;
        policy_kd = cfg.ctrl_kd;
        fill_unitree_tau_lim(tau_lim, cfg.tau_limit_hip, cfg.tau_limit_thigh, cfg.tau_limit_calf);
        action_rate_limit = 0.0f;
        smooth_jpos = false;
        std::cout << "Load " << policy_name
                  << "  obs=" << num_obs
                  << "  last_actions=0 like Genesis, kp/kd=" << policy_kp << "/" << policy_kd
                  << "  hold q_des 20ms like train"
                  << "  max_steps=" << max_steps
                  << "  extra_steps=" << extra_steps
                  << std::endl;
    }

    void loadPolicy()
    {
        fs::path model_path = fs::current_path() / "../models";
        policy = torch::jit::load(model_path / policy_name);
        std::cout << "Load policy from: " << model_path / policy_name << std::endl;
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        (void)robot_interface;
        (void)gamepad;
        cmd = default_cmd;
        policy_step = 0;
        skill_step = 0;
        finished = false;
        replay_requested = false;
        printed_done = false;
        first_policy_frame = true;
        ctrl_kp = policy_kp;
        ctrl_kd = policy_kd;
        per_joint_pd = false;
        actions.fill(0.0);
        last_actions.fill(0.0);
        obs.assign(num_obs, 0.0f);
        std::cout << "[jump] reset last_actions=0 like Genesis" << std::endl;
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad)
    {
        std::copy(robot_interface.gyro.begin(), robot_interface.gyro.end(), base_ang_vel.begin());
        std::copy(robot_interface.projected_gravity.begin(), robot_interface.projected_gravity.end(),
                  projected_gravity.begin());
        if (gamepad.A.on_press && !gamepad.L1.pressed)
        {
            replay_requested = true;
        }
        const float stick_x = gamepad.ly;
        const float stick_y = -gamepad.lx;
        const float stick_w = -gamepad.rx;
        const float stick_mag = std::max({std::fabs(stick_x), std::fabs(stick_y), std::fabs(stick_w)});
        if (!auto_cmd || stick_mag > joystick_deadzone)
        {
            cmd.at(0) = stick_x * cmd_lin_x_scale;
            cmd.at(1) = stick_y * cmd_lin_y_scale;
            cmd.at(2) = stick_w * cmd_ang_z_scale;
        }
        else
        {
            cmd = default_cmd;
        }
        for (int i = 0; i < 12; ++i)
        {
            jpos_raw.at(i) = robot_interface.jpos.at(i);
            jpos_processed.at(i) = robot_interface.jpos.at(i) - stand_pos.at(i);
            jvel.at(i) = robot_interface.jvel.at(i);
        }
    }

    void DummyCalculate()
    {
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        (void)policy.forward(policy_input).toTensor();
    }

    void Calculate()
    {
        ++policy_step;
        if (replay_requested)
        {
            replay_requested = false;
            skill_step = 0;
            policy_step = 0;
            finished = false;
            printed_done = false;
            first_policy_frame = true;
            ctrl_kp = policy_kp;
            ctrl_kd = policy_kd;
            per_joint_pd = false;
            actions.fill(0.0);
            last_actions.fill(0.0);
            std::cout << "[jump] replay last_actions=0" << std::endl;
        }

        const int horizon = max_steps + extra_steps;
        if (skill_step >= horizon)
        {
            finished = true;
            ctrl_kp = stand_kp;
            ctrl_kd = stand_kd;
            per_joint_pd = false;
            jpos_des = stand_pos;
            if (!printed_done)
            {
                std::cout << "[jump] done at skill_step=" << skill_step
                          << " hold stand" << std::endl;
                printed_done = true;
            }
            return;
        }

        ctrl_kp = policy_kp;
        ctrl_kd = policy_kd;
        per_joint_pd = false;

        fill_obs();
        torch::Tensor policy_input_tensor = torch::zeros({1, num_obs});
        for (int i = 0; i < num_obs; ++i)
        {
            policy_input_tensor[0][i] = obs.at(i);
        }
        std::vector<torch::jit::IValue> policy_input;
        policy_input.push_back(policy_input_tensor);
        torch::Tensor policy_output_tensor = policy.forward(policy_input).toTensor();

        std::array<float, 12> exec = last_actions;
        std::array<float, 12> new_action{};
        float amax = 0.0f;
        for (int i = 0; i < 12; ++i)
        {
            new_action.at(i) = clip(policy_output_tensor[0][i].item<float>(), clip_actions_lim);
            amax = std::max(amax, std::fabs(new_action.at(i)));
        }
        last_actions = new_action;
        actions = new_action;
        for (int i = 0; i < 12; ++i)
        {
            jpos_des.at(i) = stand_pos.at(i) + exec.at(i) * action_scale;
        }
        if (first_policy_frame)
        {
            std::cout << "[jump] first policy |a|_max=" << amax
                      << " grav=(" << projected_gravity.at(0) << ","
                      << projected_gravity.at(1) << "," << projected_gravity.at(2)
                      << ")" << std::endl;
            first_policy_frame = false;
        }
        else if (skill_step > 0 && skill_step % 25 == 0)
        {
            std::cout << "[jump] step=" << skill_step << " |a|_max=" << amax << std::endl;
        }
        ++skill_step;
    }

    std::vector<float> GetLog()
    {
        std::vector<float> log;
        log.push_back(cmd.at(0));
        log.push_back(cmd.at(1));
        log.push_back(cmd.at(2));
        log.push_back(static_cast<float>(skill_step));
        log.push_back(finished ? 1.0f : 0.0f);
        return log;
    }

    std::string config_file_name;
    bool use_genesis = true;
    bool auto_cmd = true;
    bool finished = false;
    bool replay_requested = false;
    bool printed_done = false;
    bool first_policy_frame = true;
    std::array<float, 3> base_ang_vel{};
    std::array<float, 3> projected_gravity{};
    std::array<float, 3> cmd{};
    std::array<float, 3> default_cmd{};
    std::array<float, 12> jpos_processed{};
    std::array<float, 12> jpos_raw{};
    std::array<float, 12> jvel{};
    std::array<float, 12> actions{};
    std::array<float, 12> last_actions{};
    std::array<float, 12> tau_lim{};
    int num_obs = 45;
    int policy_step = 0;
    int skill_step = 0;
    int startup_steps = 25;
    int max_steps = 200;
    int extra_steps = 25;
    std::vector<float> obs;
    float ang_vel_scale = 0.25f;
    float dof_pos_scale = 1.0f;
    float dof_vel_scale = 0.05f;
    float cmd_obs_scale = 1.0f;
    float cmd_lin_x_scale = 0.5f;
    float cmd_lin_y_scale = 0.0f;
    float cmd_ang_z_scale = 0.0f;
    float clip_observations = 100.0f;
    float clip_actions_lim = 100.0f;
    float action_scale = 0.25f;
    float joystick_deadzone = 0.15f;
    float policy_kp = 20.0f;
    float policy_kd = 0.5f;
    float action_rate_limit = 1.5f;
    std::string policy_name;
    torch::jit::script::Module policy;

private:
    static float clip(float v, float lim)
    {
        return std::max(-lim, std::min(lim, v));
    }

    void fill_obs()
    {
        obs.assign(num_obs, 0.0f);
        for (int i = 0; i < 3; ++i)
        {
            obs.at(i) = clip(base_ang_vel.at(i) * ang_vel_scale, clip_observations);
            obs.at(3 + i) = clip(projected_gravity.at(i), clip_observations);
        }
        obs.at(6) = clip(cmd.at(0) * cmd_obs_scale, clip_observations);
        obs.at(7) = clip(cmd.at(1) * cmd_obs_scale, clip_observations);
        obs.at(8) = clip(cmd.at(2) * cmd_obs_scale, clip_observations);
        for (int i = 0; i < 12; ++i)
        {
            obs.at(9 + i) = clip(jpos_processed.at(i) * dof_pos_scale, clip_observations);
            obs.at(21 + i) = clip(jvel.at(i) * dof_vel_scale, clip_observations);
            obs.at(33 + i) = clip(actions.at(i), clip_observations);
        }
    }
};

/**
 * Continuous small hops. Same 45-dim loop as JumpController.
 * New yaml + hop.pt; does not replace jump.
 */
class HopController : public JumpController
{
public:
    using JumpController::JumpController;
};

/**
 * In-place high jump (jumptrue 151822). Same 45-dim loop as JumpController.
 * New yaml + jump_high.pt; does not replace jump.
 */
class JumpHighController : public JumpController
{
public:
    using JumpController::JumpController;
};

} // namespace unitree::common
