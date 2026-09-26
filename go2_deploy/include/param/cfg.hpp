#pragma once

#include <vector>
#include <iostream>
#include <string>
#include <yaml-cpp/yaml.h>

namespace unitree::common
{
    class BaseCfg
    {
    public:
        BaseCfg(const std::string &filename){};

    };

    class SimpleRLCfg : public BaseCfg
    {
    public:
        SimpleRLCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                num_obs = cfg["num_obs"].as<int>();
                for(const auto& v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for(const auto& v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch(const std::exception& e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }
        
        float stand_kp;
        float stand_kd;
        float ctrl_kp;
        float ctrl_kd;
        float dt;
        float action_scale;
        float lin_vel_scale;
        float ang_vel_scale;
        float dof_pos_scale;
        float dof_vel_scale;
        int num_obs;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
        
    };
    
    class WTWCfg : public BaseCfg
    {
    public:
        WTWCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                frame_stack = cfg["frame_stack"].as<int>();
                num_single_obs = cfg["num_single_obs"].as<int>();
                num_gaits = cfg["num_gaits"].as<int>();
                for(const auto& v : cfg["gait_period_range"])
                {
                    gait_period_range.push_back(v.as<float>());
                }
                for(const auto& v : cfg["base_height_target_range"])
                {
                    base_height_target_range.push_back(v.as<float>());
                }
                for(const auto& v : cfg["foot_clearance_target_range"])
                {
                    foot_clearance_target_range.push_back(v.as<float>());
                }
                for(const auto& v : cfg["pitch_target_range"])
                {
                    pitch_target_range.push_back(v.as<float>());
                }
                for(const auto& v : cfg["theta_fl"])
                {
                    theta_fl.push_back(v.as<float>());
                }
                for(const auto& v : cfg["theta_fr"])
                {
                    theta_fr.push_back(v.as<float>());
                }
                for(const auto& v : cfg["theta_rl"])
                {
                    theta_rl.push_back(v.as<float>());
                }
                for(const auto& v : cfg["theta_rr"])
                {
                    theta_rr.push_back(v.as<float>());
                }
                for(const auto& v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for(const auto& v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch(const std::exception& e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis;
        float ctrl_kp;
        float ctrl_kd;
        float stand_kp;
        float stand_kd;
        float dt;
        float action_scale;
        float lin_vel_scale;
        float ang_vel_scale;
        float dof_pos_scale;
        float dof_vel_scale;
        int frame_stack;
        int num_single_obs;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
        // gait parameters
        int num_gaits;
        std::vector<float> gait_period_range;
        std::vector<float> base_height_target_range;
        std::vector<float> foot_clearance_target_range;
        std::vector<float> pitch_target_range;
        std::vector<float> theta_fl;
        std::vector<float> theta_fr;
        std::vector<float> theta_rl;
        std::vector<float> theta_rr;
    };

    class TSCfg : public BaseCfg
    {
    public:
        TSCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                frame_stack = cfg["frame_stack"].as<int>();
                num_single_obs = cfg["num_single_obs"].as<int>();
                for(const auto& v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for(const auto& v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch(const std::exception& e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis;
        float ctrl_kp;
        float ctrl_kd;
        float stand_kp;
        float stand_kd;
        float dt;
        float action_scale;
        float lin_vel_scale;
        float ang_vel_scale;
        float dof_pos_scale;
        float dof_vel_scale;
        int frame_stack;
        int num_single_obs;
        std::string policy_name;
        std::string encoder_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    // Extra nav fields on top of a WTW yaml (same walking policy).
    class NavCfg : public BaseCfg
    {
    public:
        NavCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                default_goal_body_x = cfg["default_goal_body"][0].as<float>();
                default_goal_body_y = cfg["default_goal_body"][1].as<float>();
                if (cfg["start"])
                {
                    start_x = cfg["start"][0].as<float>();
                    start_y = cfg["start"][1].as<float>();
                }
                if (cfg["goal_world"])
                {
                    goal_world_x = cfg["goal_world"][0].as<float>();
                    goal_world_y = cfg["goal_world"][1].as<float>();
                }
                if (cfg["preset_goals"])
                {
                    for (const auto &g : cfg["preset_goals"])
                    {
                        preset_ids.push_back(g["id"].as<std::string>());
                        preset_x.push_back(g["xy"][0].as<float>());
                        preset_y.push_back(g["xy"][1].as<float>());
                    }
                }
                nav_speed = cfg["nav_speed"].as<float>();
                pose_topic = cfg["pose_topic"].as<std::string>();
                lidar_topic = cfg["lidar_topic"].as<std::string>();
                if (cfg["path_folder"])
                {
                    path_folder = cfg["path_folder"].as<std::string>();
                }
                if (cfg["slam_pose_file"])
                    slam_pose_file = cfg["slam_pose_file"].as<std::string>();
                if (cfg["slam_pose_max_age_s"])
                    slam_pose_max_age_s = cfg["slam_pose_max_age_s"].as<float>();
                if (cfg["prefer_slam_pose"])
                    prefer_slam_pose = cfg["prefer_slam_pose"].as<bool>();
                grid_resolution = cfg["grid_resolution"]
                                      ? cfg["grid_resolution"].as<float>()
                                      : 0.05f;
                plan_expand = cfg["plan_expand"] ? cfg["plan_expand"].as<float>() : 0.80f;
                goal_inset = cfg["goal_inset"] ? cfg["goal_inset"].as<float>() : 0.40f;
                min_map_size = cfg["min_map_size"] ? cfg["min_map_size"].as<float>() : 4.0f;
                lidar_range = cfg["lidar_range"].as<float>();
                lidar_body_offset_x = cfg["lidar_body_offset"][0].as<float>();
                lidar_body_offset_y = cfg["lidar_body_offset"][1].as<float>();
                map_inflation = cfg["map_inflation"] ? cfg["map_inflation"].as<float>() : 0.10f;
                pillar_size = cfg["pillar_size"] ? cfg["pillar_size"].as<float>() : 0.15f;
                ray_stop_margin = cfg["ray_stop_margin"] ? cfg["ray_stop_margin"].as<float>() : 0.10f;
                robot_clear = cfg["robot_clear"] ? cfg["robot_clear"].as<float>() : 0.30f;
                lookahead = cfg["lookahead"] ? cfg["lookahead"].as<float>() : 0.50f;
                goal_reach_dist = cfg["goal_reach_dist"].as<float>();
                hit_repulse_dist = cfg["hit_repulse_dist"]
                                       ? cfg["hit_repulse_dist"].as<float>()
                                       : 0.75f;
                hit_repulse_gain = cfg["hit_repulse_gain"]
                                       ? cfg["hit_repulse_gain"].as<float>()
                                       : 0.45f;
                repulse_fov_deg = cfg["repulse_fov_deg"]
                                      ? cfg["repulse_fov_deg"].as<float>() : 60.0f;
                repulse_max_pts = cfg["repulse_max_pts"]
                                      ? cfg["repulse_max_pts"].as<int>() : 24;
                hard_stop_dist = cfg["hard_stop_dist"]
                                     ? cfg["hard_stop_dist"].as<float>() : 0.55f;
                hard_stop_cone_deg = cfg["hard_stop_cone_deg"]
                                         ? cfg["hard_stop_cone_deg"].as<float>() : 35.0f;
                hard_stop_release_dist = cfg["hard_stop_release_dist"]
                                             ? cfg["hard_stop_release_dist"].as<float>() : 0.80f;
                hard_stop_lock_frames = cfg["hard_stop_lock_frames"]
                                            ? cfg["hard_stop_lock_frames"].as<int>() : 20;
                blind_hold_frames = cfg["blind_hold_frames"]
                                        ? cfg["blind_hold_frames"].as<int>() : 15;
                side_switch_margin = cfg["side_switch_margin"]
                                         ? cfg["side_switch_margin"].as<float>() : 0.15f;
                occupancy_z_min = cfg["occupancy_z_min"].as<float>();
                occupancy_z_max = cfg["occupancy_z_max"].as<float>();
                lidar_scan_z = cfg["lidar_scan_z"] ? cfg["lidar_scan_z"].as<float>() : 0.10f;
                lidar_min_range = cfg["lidar_min_range"] ? cfg["lidar_min_range"].as<float>() : 0.15f;
                turn_in_place_deg =
                    cfg["turn_in_place_deg"] ? cfg["turn_in_place_deg"].as<float>() : 35.0f;
                forbid_reverse = cfg["forbid_reverse"] ? cfg["forbid_reverse"].as<bool>() : true;
                replan_interval = cfg["replan_interval"] ? cfg["replan_interval"].as<int>() : 3;
                goal_reach_hold_frames = cfg["goal_reach_hold_frames"]
                                             ? cfg["goal_reach_hold_frames"].as<int>()
                                             : 50;
                seed_static_map = cfg["seed_static_map"] ? cfg["seed_static_map"].as<bool>() : false;
                vx_min = cfg["cmd_limits"]["vx"][0].as<float>();
                vx_max = cfg["cmd_limits"]["vx"][1].as<float>();
                vy_min = cfg["cmd_limits"]["vy"][0].as<float>();
                vy_max = cfg["cmd_limits"]["vy"][1].as<float>();
                w_min = cfg["cmd_limits"]["w"][0].as<float>();
                w_max = cfg["cmd_limits"]["w"][1].as<float>();
                if (cfg["walls"])
                {
                    for (const auto &w : cfg["walls"])
                    {
                        walls_cx.push_back(w["pos"][0].as<float>());
                        walls_cy.push_back(w["pos"][1].as<float>());
                        walls_sx.push_back(w["size"][0].as<float>());
                        walls_sy.push_back(w["size"][1].as<float>());
                    }
                }
                if (cfg["pillars"])
                {
                    for (const auto &p : cfg["pillars"])
                    {
                        pillars_x.push_back(p[0].as<float>());
                        pillars_y.push_back(p[1].as<float>());
                    }
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        float default_goal_body_x = 2.5f;
        float default_goal_body_y = 0.0f;
        float start_x = 1.15f;
        float start_y = 1.15f;
        float goal_world_x = 5.5f;
        float goal_world_y = 5.5f;
        std::vector<std::string> preset_ids;
        std::vector<float> preset_x, preset_y;
        float nav_speed = 0.25f;
        std::string pose_topic = "rt/sportmodestate";
        std::string lidar_topic = "rt/utlidar/cloud";
        std::string path_folder; // empty → params/autonomy_paths next to yaml
        std::string slam_pose_file = "/tmp/go2_slam_pose.json";
        float slam_pose_max_age_s = 0.50f;
        bool prefer_slam_pose = true;
        float grid_resolution = 0.05f;
        float plan_expand = 0.80f;
        float goal_inset = 0.40f;
        float min_map_size = 4.0f;
        float lidar_range = 4.5f;
        float lidar_body_offset_x = 0.30f;
        float lidar_body_offset_y = 0.00f;
        float map_inflation = 0.12f;
        float pillar_size = 0.30f;
        float ray_stop_margin = 0.10f;
        float robot_clear = 0.22f;
        float lookahead = 0.65f;
        float goal_reach_dist = 0.35f;
        float hit_repulse_dist = 0.38f;
        float hit_repulse_gain = 0.25f;
        float repulse_fov_deg = 60.0f;
        int repulse_max_pts = 24;
        float hard_stop_dist = 0.55f;
        float hard_stop_cone_deg = 35.0f;
        float hard_stop_release_dist = 0.80f;
        int hard_stop_lock_frames = 20;
        int blind_hold_frames = 15;
        float side_switch_margin = 0.15f;
        float occupancy_z_min = 0.00f;
        float occupancy_z_max = 0.55f;
        float lidar_scan_z = 0.10f;
        float lidar_min_range = 0.15f;
        float turn_in_place_deg = 35.0f;
        bool forbid_reverse = true;
        int replan_interval = 5;
        int goal_reach_hold_frames = 50;
        bool seed_static_map = true;
        float vx_min = -1.0f, vx_max = 1.0f;
        float vy_min = -1.0f, vy_max = 1.0f;
        float w_min = -1.5f, w_max = 1.5f;
        std::vector<float> walls_cx, walls_cy, walls_sx, walls_sy;
        std::vector<float> pillars_x, pillars_y;
    };

    // Shared yaml schema for Isaac Gym 48-dim stand skills (handstand / legstand).
    class Gym48StandCfg : public BaseCfg
    {
    public:
        Gym48StandCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                cmd_lin_x_scale = cfg["cmd_lin_x_scale"].as<float>();
                cmd_lin_y_scale = cfg["cmd_lin_y_scale"].as<float>();
                cmd_ang_z_scale = cfg["cmd_ang_z_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                frame_stack = cfg["frame_stack"].as<int>();
                num_single_obs = cfg["num_single_obs"].as<int>();
                startup_steps = cfg["startup_steps"].as<int>();
                if (cfg["scripted_recover"])
                {
                    scripted_recover = cfg["scripted_recover"].as<bool>();
                }
                if (cfg["auto_recover"])
                {
                    auto_recover = cfg["auto_recover"].as<bool>();
                }
                if (cfg["hold_s"])
                {
                    hold_s = cfg["hold_s"].as<float>();
                }
                if (cfg["recover_s"])
                {
                    recover_s = cfg["recover_s"].as<float>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = false;
        bool scripted_recover = false;
        bool auto_recover = true;
        float ctrl_kp = 40.0f;
        float ctrl_kd = 1.0f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float lin_vel_scale = 2.0f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float cmd_lin_x_scale = 0.4f;
        float cmd_lin_y_scale = 0.0f;
        float cmd_ang_z_scale = 0.4f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float hold_s = 10.0f;
        float recover_s = 4.5f;
        int frame_stack = 1;
        int num_single_obs = 48;
        int startup_steps = 75;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    class HandstandCfg : public Gym48StandCfg
    {
    public:
        using Gym48StandCfg::Gym48StandCfg;
    };

    class LegstandCfg : public Gym48StandCfg
    {
    public:
        using Gym48StandCfg::Gym48StandCfg;
    };

    // Isaac Gym 49-dim timed front-leg stand (remain_norm at obs[3]).
    // New files only; does not replace LegstandCfg / legstand.pt.
    class LegstandTimedCfg : public Gym48StandCfg
    {
    public:
        LegstandTimedCfg(const std::string &filename) : Gym48StandCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                if (cfg["rise_s"])
                {
                    rise_s = cfg["rise_s"].as<float>();
                }
                if (cfg["hold_s_min"])
                {
                    hold_s_min = cfg["hold_s_min"].as<float>();
                }
                if (cfg["hold_s_max"])
                {
                    hold_s_max = cfg["hold_s_max"].as<float>();
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        float rise_s = 6.0f;
        float hold_s_min = 4.0f;
        float hold_s_max = 12.0f;
    };

    // Isaac Gym 49-dim timed rear-leg handstand (remain_norm at obs[3]).
    // New files only; does not replace HandstandCfg / handstand.pt.
    class HandstandTimedCfg : public LegstandTimedCfg
    {
    public:
        using LegstandTimedCfg::LegstandTimedCfg;
    };

    // Genesis go2_train_turn circling gait (45-dim, FR/FL/RR/RL).
    class TurnCfg : public BaseCfg
    {
    public:
        TurnCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                cmd_lin_x_scale = cfg["cmd_lin_x_scale"].as<float>();
                cmd_lin_y_scale = cfg["cmd_lin_y_scale"].as<float>();
                cmd_ang_z_scale = cfg["cmd_ang_z_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                num_obs = cfg["num_obs"].as<int>();
                auto_cmd = cfg["auto_cmd"].as<bool>();
                cmd_x = cfg["cmd_x"].as<float>();
                cmd_y = cfg["cmd_y"].as<float>();
                cmd_z = cfg["cmd_z"].as<float>();
                joystick_deadzone = cfg["joystick_deadzone"].as<float>();
                if (cfg["startup_steps"])
                {
                    startup_steps = cfg["startup_steps"].as<int>();
                }
                if (cfg["action_rate_limit"])
                {
                    action_rate_limit = cfg["action_rate_limit"].as<float>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = true;
        bool auto_cmd = true;
        float ctrl_kp = 20.0f;
        float ctrl_kd = 0.5f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float lin_vel_scale = 2.0f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float cmd_lin_x_scale = 0.5f;
        float cmd_lin_y_scale = 0.3f;
        float cmd_ang_z_scale = 0.8f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float cmd_x = 0.3f;
        float cmd_y = 0.0f;
        float cmd_z = 0.6f;
        float joystick_deadzone = 0.15f;
        float action_rate_limit = 1.5f;
        int num_obs = 45;
        int startup_steps = 0;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    // Genesis go2_backflip (60-dim phase obs, FR/FL/RR/RL).
    class BackflipCfg : public BaseCfg
    {
    public:
        BackflipCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                num_obs = cfg["num_obs"].as<int>();
                episode_s = cfg["episode_s"].as<float>();
                extra_s = cfg["extra_s"].as<float>();
                if (cfg["startup_steps"])
                {
                    startup_steps = cfg["startup_steps"].as<int>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = true;
        float ctrl_kp = 70.0f;
        float ctrl_kd = 3.0f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.5f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float episode_s = 2.0f;
        float extra_s = 0.5f;
        int num_obs = 60;
        int startup_steps = 0;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    class BackflipDoubleCfg : public BackflipCfg
    {
    public:
        using BackflipCfg::BackflipCfg;
    };

    // Isaac Gym phase locomotion (go2_trot / go2_jump): 47×10, sin/cos clock + cmd.
    class GymPhaseWalkCfg : public BaseCfg
    {
    public:
        GymPhaseWalkCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                lin_vel_scale = cfg["lin_vel_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                euler_scale = cfg["euler_scale"].as<float>();
                cmd_lin_x_scale = cfg["cmd_lin_x_scale"].as<float>();
                cmd_lin_y_scale = cfg["cmd_lin_y_scale"].as<float>();
                cmd_ang_z_scale = cfg["cmd_ang_z_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                frame_stack = cfg["frame_stack"].as<int>();
                num_single_obs = cfg["num_single_obs"].as<int>();
                startup_steps = cfg["startup_steps"].as<int>();
                cycle_time = cfg["cycle_time"].as<float>();
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = false;
        float ctrl_kp = 20.0f;
        float ctrl_kd = 0.5f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float lin_vel_scale = 2.0f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float euler_scale = 1.0f;
        float cmd_lin_x_scale = 1.0f;
        float cmd_lin_y_scale = 1.0f;
        float cmd_ang_z_scale = 1.0f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float cycle_time = 0.5f;
        int frame_stack = 10;
        int num_single_obs = 47;
        int startup_steps = 25;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    class TrotCfg : public GymPhaseWalkCfg
    {
    public:
        using GymPhaseWalkCfg::GymPhaseWalkCfg;
    };

    class WalkJumpCfg : public GymPhaseWalkCfg
    {
    public:
        using GymPhaseWalkCfg::GymPhaseWalkCfg;
    };

    // Isaac Gym go2_spring_jump: 47×10 stacked obs, command=[dist,0,jump_flag].
    class SpringJumpCfg : public BaseCfg
    {
    public:
        SpringJumpCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                euler_scale = cfg["euler_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                frame_stack = cfg["frame_stack"].as<int>();
                num_single_obs = cfg["num_single_obs"].as<int>();
                startup_steps = cfg["startup_steps"].as<int>();
                jump_frame = cfg["jump_frame"].as<int>();
                jump_distance = cfg["jump_distance"].as<float>();
                auto_jump = cfg["auto_jump"].as<bool>();
                if (cfg["tau_limit"])
                {
                    tau_limit = cfg["tau_limit"].as<float>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = false;
        bool auto_jump = true;
        float ctrl_kp = 20.0f;
        float ctrl_kd = 0.5f;
        float stand_kp = 20.0f;
        float stand_kd = 0.5f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float euler_scale = 1.0f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float jump_distance = 1.0f;
        float tau_limit = 25.0f;
        int frame_stack = 10;
        int num_single_obs = 47;
        int startup_steps = 25;
        int jump_frame = 55;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    // Isaac Gym 48-dim legstand cycle (stand_command in obs[2]).
    // Genesis hackathon run (45-dim, FR/FL/RR/RL). Commands enter obs with cmd_obs_scale=1.0.
    class RunCfg : public BaseCfg
    {
    public:
        RunCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                cmd_obs_scale = cfg["cmd_obs_scale"].as<float>();
                cmd_lin_x_scale = cfg["cmd_lin_x_scale"].as<float>();
                cmd_lin_y_scale = cfg["cmd_lin_y_scale"].as<float>();
                cmd_ang_z_scale = cfg["cmd_ang_z_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                num_obs = cfg["num_obs"].as<int>();
                auto_cmd = cfg["auto_cmd"].as<bool>();
                cmd_x = cfg["cmd_x"].as<float>();
                cmd_y = cfg["cmd_y"].as<float>();
                cmd_z = cfg["cmd_z"].as<float>();
                joystick_deadzone = cfg["joystick_deadzone"].as<float>();
                if (cfg["cmd_x_min"])
                {
                    cmd_x_min = cfg["cmd_x_min"].as<float>();
                }
                if (cfg["decel_s"])
                {
                    decel_s = cfg["decel_s"].as<float>();
                }
                if (cfg["startup_steps"])
                {
                    startup_steps = cfg["startup_steps"].as<int>();
                }
                if (cfg["tau_limit_hip"])
                {
                    tau_limit_hip = cfg["tau_limit_hip"].as<float>();
                }
                if (cfg["tau_limit_thigh"])
                {
                    tau_limit_thigh = cfg["tau_limit_thigh"].as<float>();
                }
                if (cfg["tau_limit_calf"])
                {
                    tau_limit_calf = cfg["tau_limit_calf"].as<float>();
                }
                if (cfg["action_rate_limit"])
                {
                    action_rate_limit = cfg["action_rate_limit"].as<float>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = true;
        bool auto_cmd = false;
        float ctrl_kp = 20.0f;
        float ctrl_kd = 0.5f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float cmd_obs_scale = 1.0f;
        float cmd_lin_x_scale = 2.5f;
        float cmd_lin_y_scale = 0.5f;
        float cmd_ang_z_scale = 1.0f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float cmd_x = 0.0f;
        float cmd_y = 0.0f;
        float cmd_z = 0.0f;
        float joystick_deadzone = 0.15f;
        float cmd_x_min = 0.0f;
        float decel_s = 2.0f;
        float tau_limit_hip = 23.7f;
        float tau_limit_thigh = 23.7f;
        float tau_limit_calf = 35.55f;
        float action_rate_limit = 1.5f;
        int num_obs = 45;
        int startup_steps = 25;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    // Same 45-dim / PD loop as RunCfg; weights from go2_run_20260820_094044 model_250.
    class Run250Cfg : public RunCfg
    {
    public:
        using RunCfg::RunCfg;
    };

    // Genesis hackathon jump (same 45-dim obs as run). Time-box then hold; A replays.
    class JumpCfg : public BaseCfg
    {
    public:
        JumpCfg(const std::string &filename) : BaseCfg(filename)
        {
            auto cfg = YAML::LoadFile(filename);
            try
            {
                policy_name = cfg["policy_name"].as<std::string>();
                use_genesis = cfg["use_genesis"].as<bool>();
                dt = cfg["dt"].as<float>();
                stand_kp = cfg["stand_kp"].as<float>();
                stand_kd = cfg["stand_kd"].as<float>();
                ctrl_kp = cfg["ctrl_kp"].as<float>();
                ctrl_kd = cfg["ctrl_kd"].as<float>();
                action_scale = cfg["action_scale"].as<float>();
                ang_vel_scale = cfg["ang_vel_scale"].as<float>();
                dof_pos_scale = cfg["dof_pos_scale"].as<float>();
                dof_vel_scale = cfg["dof_vel_scale"].as<float>();
                cmd_obs_scale = cfg["cmd_obs_scale"].as<float>();
                cmd_lin_x_scale = cfg["cmd_lin_x_scale"].as<float>();
                cmd_lin_y_scale = cfg["cmd_lin_y_scale"].as<float>();
                cmd_ang_z_scale = cfg["cmd_ang_z_scale"].as<float>();
                clip_observations = cfg["clip_observations"].as<float>();
                clip_actions = cfg["clip_actions"].as<float>();
                num_obs = cfg["num_obs"].as<int>();
                auto_cmd = cfg["auto_cmd"].as<bool>();
                cmd_x = cfg["cmd_x"].as<float>();
                cmd_y = cfg["cmd_y"].as<float>();
                cmd_z = cfg["cmd_z"].as<float>();
                joystick_deadzone = cfg["joystick_deadzone"].as<float>();
                episode_s = cfg["episode_s"].as<float>();
                extra_s = cfg["extra_s"].as<float>();
                if (cfg["startup_steps"])
                {
                    startup_steps = cfg["startup_steps"].as<int>();
                }
                if (cfg["tau_limit_hip"])
                {
                    tau_limit_hip = cfg["tau_limit_hip"].as<float>();
                }
                if (cfg["tau_limit_thigh"])
                {
                    tau_limit_thigh = cfg["tau_limit_thigh"].as<float>();
                }
                if (cfg["tau_limit_calf"])
                {
                    tau_limit_calf = cfg["tau_limit_calf"].as<float>();
                }
                if (cfg["action_rate_limit"])
                {
                    action_rate_limit = cfg["action_rate_limit"].as<float>();
                }
                for (const auto &v : cfg["stand_pos"])
                {
                    stand_pos.push_back(v.as<float>());
                }
                for (const auto &v : cfg["sit_pos"])
                {
                    sit_pos.push_back(v.as<float>());
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << e.what() << '\n';
                exit(EXIT_FAILURE);
            }
        }

        bool use_genesis = true;
        bool auto_cmd = true;
        float ctrl_kp = 20.0f;
        float ctrl_kd = 0.5f;
        float stand_kp = 60.0f;
        float stand_kd = 5.0f;
        float dt = 0.02f;
        float action_scale = 0.25f;
        float ang_vel_scale = 0.25f;
        float dof_pos_scale = 1.0f;
        float dof_vel_scale = 0.05f;
        float cmd_obs_scale = 1.0f;
        float cmd_lin_x_scale = 0.5f;
        float cmd_lin_y_scale = 0.0f;
        float cmd_ang_z_scale = 0.0f;
        float clip_observations = 100.0f;
        float clip_actions = 100.0f;
        float cmd_x = 0.0f;
        float cmd_y = 0.0f;
        float cmd_z = 0.0f;
        float joystick_deadzone = 0.15f;
        float tau_limit_hip = 23.7f;
        float tau_limit_thigh = 23.7f;
        float tau_limit_calf = 35.55f;
        float action_rate_limit = 1.5f;
        float episode_s = 4.0f;
        float extra_s = 0.5f;
        int num_obs = 45;
        int startup_steps = 25;
        std::string policy_name;
        std::vector<float> stand_pos;
        std::vector<float> sit_pos;
    };

    // Same 45-dim / PD loop as JumpCfg; weights from go2_hop_20260820_162121 model_299.
    class HopCfg : public JumpCfg
    {
    public:
        using JumpCfg::JumpCfg;
    };

    // Same 45-dim / PD loop as JumpCfg; jumptrue 151822 as a new entry (does not replace jump).
    class JumpHighCfg : public JumpCfg
    {
    public:
        using JumpCfg::JumpCfg;
    };
}