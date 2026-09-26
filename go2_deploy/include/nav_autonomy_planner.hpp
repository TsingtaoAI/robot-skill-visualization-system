#pragma once

/**
 * Port of autonomy_stack_go2 localPlanner + pathFollower (no ROS / no PCL).
 * Path library scoring → body-frame local path → lookahead velocity for WTW cmd.
 *
 * Reference:
 *   autonomy_stack_go2/src/base_autonomy/local_planner/src/localPlanner.cpp
 *   autonomy_stack_go2/src/base_autonomy/local_planner/src/pathFollower.cpp
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "nav_planner.hpp" // NavVec2, NavWrapToPi, NavClamp

namespace unitree::common
{

struct AutonomyNavConfig
{
    std::string path_folder; // startPaths.ply / pathList.ply / correspondences.txt

    // Cruise / caps (WTW). Prefer ≤0.5 on real Go2.
    float nav_speed = 0.25f;
    float vx_min = -0.5f;
    float vx_max = 0.5f;
    float vy_min = -0.5f;
    float vy_max = 0.5f;
    float w_min = -1.5f;
    float w_max = 1.5f;

    float goal_reach_dist = 0.35f;
    int goal_reach_hold_frames = 50;
    int replan_interval = 3;

    // localPlanner defaults (scaled for our speed)
    float adjacent_range = 3.5f;
    float vehicle_length = 0.6f;
    float vehicle_width = 0.6f;
    bool two_way_drive = false;
    bool check_obstacle = true;
    bool check_rot_obstacle = false;
    float point_per_path_thre = 4.f; // more tolerant than autonomy default 2
    float dir_weight = 0.02f;
    float dir_thre = 90.f;
    bool dir_to_vehicle = false;
    float path_scale = 1.0f;
    float min_path_scale = 0.75f;
    float path_scale_step = 0.25f;
    bool path_scale_by_speed = true;
    float min_path_range = 1.0f;
    float path_range_step = 0.5f;
    bool path_range_by_speed = true;
    bool path_crop_by_goal = true;
    float goal_close_dis = 1.0f;
    float goal_clear_range = 0.5f;
    float obstacle_height_thre = 0.15f; // unused without terrain intensity
    float min_rel_z = 0.05f;            // body-frame z gate (hits already filtered)
    float max_rel_z = 0.60f;

    // pathFollower — gains tuned for WTW stick cmd (NOT Sport Move).
    // autonomy_stack uses yawRateGain=7.5 for factory gait; that saturates WTW.
    float look_ahead_dis = 0.50f;
    float yaw_rate_gain = 1.2f;
    float stop_yaw_rate_gain = 1.2f;
    float max_yaw_rate_deg = 45.f; // ~0.8 rad/s — matches old nav hand-feel
    float max_accel = 0.8f;
    float dir_diff_thre = 0.40f;
    float omni_dir_diff_thre = 1.5f;
    float stop_dis_thre = 0.20f;
    float slow_dwn_dis_thre = 1.0f;
    bool no_rot_at_goal = true;
    bool forbid_reverse = true;

    // Safety: slow / stop when something is close ahead. Prefer yaw over lateral
    // (WTW crab-walk + local-odom drift looked broken on real Go2).
    float hard_stop_dist = 0.40f;
    float hard_stop_release_dist = 0.65f;
    float hard_stop_cone_deg = 22.f;
    float safety_ignore_range = 0.48f; // inside = body / near-field (utlidar noisy)
    float hard_stop_max_s = 1.2f;      // after this, allow slow creep (no forever-spin)
    float hard_stop_creep_vx = 0.12f;
    int max_cloud_pts = 180;           // downsample before path scoring
};

/**
 * autonomy_stack local path library planner + follower, driving WTW (vx,vy,wz).
 */
class AutonomyNavPlanner
{
public:
    static constexpr int kPathNum = 343;
    static constexpr int kGroupNum = 7;
    static constexpr int kGridVoxelNumX = 161;
    static constexpr int kGridVoxelNumY = 451;
    static constexpr int kGridVoxelNum = kGridVoxelNumX * kGridVoxelNumY;

    AutonomyNavConfig cfg;
    NavVec2 goal{};
    bool has_goal = false;
    bool goal_reachable = false;
    std::vector<NavVec2> path; // world-frame polyline for debug / compatibility
    mutable int dbg_step_ = 0;

    bool load(const std::string &folder)
    {
        cfg.path_folder = folder;
        loaded_ = false;
        path_list_.assign(kPathNum, 0);
        end_dir_path_.assign(kPathNum, 0.f);
        start_paths_.assign(kGroupNum, {});
        correspondences_.assign(kGridVoxelNum, {});

        if (!read_start_paths(folder + "/startPaths.ply"))
            return false;
        if (!read_path_list(folder + "/pathList.ply"))
            return false;
        if (!read_correspondences(folder + "/correspondences.txt"))
            return false;

        loaded_ = true;
        std::cout << "[nav-autonomy] loaded path lib from " << folder
                  << "  groups=" << kGroupNum << " paths=" << kPathNum
                  << " voxels=" << kGridVoxelNum << std::endl;
        return true;
    }

    bool loaded() const { return loaded_; }

    void reset()
    {
        has_goal = false;
        path.clear();
        goal_reachable = false;
        body_path_.clear();
        path_init_ = false;
        vehicle_speed_ = 0.f;
        vehicle_yaw_rate_ = 0.f;
        path_point_id_ = 0;
        hs_active_ = false;
        reset_safety_state();
    }

    void reset_safety_state()
    {
        hs_active_ = false;
        hs_side_ = 0.f;
        hs_time_s_ = 0.f;
    }

    void set_goal(NavVec2 /*robot*/, NavVec2 g)
    {
        goal = g;
        has_goal = true;
        goal_reachable = true;
        path.clear();
        body_path_.clear();
        path_init_ = false;
        arrived_hold_ = 0;
        vehicle_speed_ = 0.f;
        reset_safety_state();
    }

    void nudge_goal(NavVec2 /*robot*/, float dx, float dy)
    {
        if (!has_goal)
            return;
        goal.x += dx;
        goal.y += dy;
        path_init_ = false;
        body_path_.clear();
        path.clear();
        reset_safety_state();
    }

    float dist_to_goal(NavVec2 robot) const
    {
        if (!has_goal)
            return 1e9f;
        return std::hypot(goal.x - robot.x, goal.y - robot.y);
    }

    int width() const { return kGridVoxelNumX; }
    int height() const { return kGridVoxelNumY; }

    /**
     * Replan local path from lidar hits (world frame) + optional body z.
     * Returns true if a non-trivial path was found.
     */
    bool replan(NavVec2 robot, float yaw, const std::vector<NavVec2> &hits_world,
                const std::vector<float> *hit_z = nullptr)
    {
        ++dbg_step_;
        if (!loaded_ || !has_goal)
        {
            body_path_.clear();
            path.clear();
            path_init_ = false;
            return false;
        }

        const float c = std::cos(yaw);
        const float s = std::sin(yaw);

        // Body-frame obstacle cloud (same transform as localPlanner).
        struct Pt
        {
            float x, y, z;
        };
        std::vector<Pt> cloud;
        cloud.reserve(std::min(hits_world.size(), static_cast<size_t>(cfg.max_cloud_pts)));
        const int stride = std::max(
            1, static_cast<int>(hits_world.size()) / std::max(1, cfg.max_cloud_pts));
        for (size_t i = 0; i < hits_world.size(); i += static_cast<size_t>(stride))
        {
            const float wx = hits_world[i].x - robot.x;
            const float wy = hits_world[i].y - robot.y;
            const float bx = c * wx + s * wy;
            const float by = -s * wx + c * wy;
            float bz = 0.2f;
            if (hit_z && i < hit_z->size())
                bz = (*hit_z)[i];
            const float dis = std::hypot(bx, by);
            // Drop near-field / ground-ish returns that false-block every path.
            if (dis < cfg.safety_ignore_range || dis >= cfg.adjacent_range)
                continue;
            if (bz <= cfg.min_rel_z || bz >= cfg.max_rel_z)
                continue;
            cloud.push_back({bx, by, bz});
            if (static_cast<int>(cloud.size()) >= cfg.max_cloud_pts)
                break;
        }

        const float relative_goal_x = c * (goal.x - robot.x) + s * (goal.y - robot.y);
        const float relative_goal_y = -s * (goal.x - robot.x) + c * (goal.y - robot.y);
        float relative_goal_dis = std::hypot(relative_goal_x, relative_goal_y);
        float joy_dir = std::atan2(relative_goal_y, relative_goal_x) * 180.f /
                        static_cast<float>(M_PI);
        if (!cfg.two_way_drive)
        {
            joy_dir = NavClamp(joy_dir, -90.f, 90.f);
        }

        const float speed_ratio =
            NavClamp(cfg.nav_speed / std::max(0.05f, cfg.vx_max), 0.15f, 1.f);
        float path_range = cfg.adjacent_range;
        if (cfg.path_range_by_speed)
            path_range = cfg.adjacent_range * speed_ratio;
        if (path_range < cfg.min_path_range)
            path_range = cfg.min_path_range;

        float def_path_scale = cfg.path_scale;
        float path_scale = def_path_scale;
        if (cfg.path_scale_by_speed)
            path_scale = def_path_scale * speed_ratio;
        if (path_scale < cfg.min_path_scale)
            path_scale = cfg.min_path_scale;

        std::vector<int> clear_path_list(36 * kPathNum, 0);
        std::vector<float> clear_path_per_group_score(36 * kGroupNum, 0.f);

        bool path_found = false;
        int selected_group_id = -1;
        float selected_rot_ang = 0.f;
        float used_path_scale = path_scale;
        float used_path_range = path_range;

        while (path_scale >= cfg.min_path_scale && path_range >= cfg.min_path_range)
        {
            std::fill(clear_path_list.begin(), clear_path_list.end(), 0);
            std::fill(clear_path_per_group_score.begin(), clear_path_per_group_score.end(), 0.f);

            float min_obs_ang_cw = -180.f;
            float min_obs_ang_ccw = 180.f;
            const float diameter =
                std::sqrt(cfg.vehicle_length * 0.5f * cfg.vehicle_length * 0.5f +
                          cfg.vehicle_width * 0.5f * cfg.vehicle_width * 0.5f);
            const float ang_offset =
                std::atan2(cfg.vehicle_width, cfg.vehicle_length) * 180.f /
                static_cast<float>(M_PI);

            for (const auto &p : cloud)
            {
                const float x = p.x / path_scale;
                const float y = p.y / path_scale;
                const float dis = std::hypot(x, y);

                if (dis < path_range / path_scale &&
                    (dis <= (relative_goal_dis + cfg.goal_clear_range) / path_scale ||
                     !cfg.path_crop_by_goal) &&
                    cfg.check_obstacle)
                {
                    for (int rot_dir = 0; rot_dir < 36; ++rot_dir)
                    {
                        const float rot_ang =
                            (10.f * static_cast<float>(rot_dir) - 180.f) *
                            static_cast<float>(M_PI) / 180.f;
                        float ang_diff =
                            std::fabs(joy_dir - (10.f * static_cast<float>(rot_dir) - 180.f));
                        if (ang_diff > 180.f)
                            ang_diff = 360.f - ang_diff;
                        if (skip_rot_dir(rot_dir, joy_dir, ang_diff))
                            continue;

                        const float x2 = std::cos(rot_ang) * x + std::sin(rot_ang) * y;
                        const float y2 = -std::sin(rot_ang) * x + std::cos(rot_ang) * y;

                        const float scale_y =
                            x2 / kGridVoxelOffsetX +
                            kSearchRadius / kGridVoxelOffsetY * (kGridVoxelOffsetX - x2) /
                                kGridVoxelOffsetX;
                        const int ind_x = static_cast<int>(
                            (kGridVoxelOffsetX + kGridVoxelSize / 2.f - x2) / kGridVoxelSize);
                        const int ind_y = static_cast<int>(
                            (kGridVoxelOffsetY + kGridVoxelSize / 2.f - y2 / scale_y) /
                            kGridVoxelSize);
                        if (ind_x < 0 || ind_x >= kGridVoxelNumX || ind_y < 0 ||
                            ind_y >= kGridVoxelNumY)
                            continue;
                        const int ind = kGridVoxelNumY * ind_x + ind_y;
                        for (int pid : correspondences_[static_cast<size_t>(ind)])
                        {
                            clear_path_list[kPathNum * rot_dir + pid]++;
                        }
                    }
                }

                if (cfg.check_rot_obstacle && dis < diameter / path_scale &&
                    (std::fabs(x) > cfg.vehicle_length / path_scale / 2.f ||
                     std::fabs(y) > cfg.vehicle_width / path_scale / 2.f))
                {
                    float ang_obs = std::atan2(y, x) * 180.f / static_cast<float>(M_PI);
                    if (ang_obs > 0.f)
                    {
                        min_obs_ang_ccw = std::min(min_obs_ang_ccw, ang_obs - ang_offset);
                        min_obs_ang_cw =
                            std::max(min_obs_ang_cw, ang_obs + ang_offset - 180.f);
                    }
                    else
                    {
                        min_obs_ang_cw = std::max(min_obs_ang_cw, ang_obs + ang_offset);
                        min_obs_ang_ccw =
                            std::min(min_obs_ang_ccw, 180.f + ang_obs - ang_offset);
                    }
                }
            }

            if (min_obs_ang_cw > 0.f)
                min_obs_ang_cw = 0.f;
            if (min_obs_ang_ccw < 0.f)
                min_obs_ang_ccw = 0.f;

            for (int i = 0; i < 36 * kPathNum; ++i)
            {
                const int rot_dir = i / kPathNum;
                float ang_diff =
                    std::fabs(joy_dir - (10.f * static_cast<float>(rot_dir) - 180.f));
                if (ang_diff > 180.f)
                    ang_diff = 360.f - ang_diff;
                if (skip_rot_dir(rot_dir, joy_dir, ang_diff))
                    continue;
                if (clear_path_list[static_cast<size_t>(i)] >=
                    static_cast<int>(cfg.point_per_path_thre))
                    continue;

                float dir_diff = std::fabs(joy_dir - end_dir_path_[static_cast<size_t>(i % kPathNum)] -
                                           (10.f * static_cast<float>(rot_dir) - 180.f));
                if (dir_diff > 360.f)
                    dir_diff -= 360.f;
                if (dir_diff > 180.f)
                    dir_diff = 360.f - dir_diff;

                float rot_dir_w;
                if (rot_dir < 18)
                    rot_dir_w = std::fabs(std::fabs(static_cast<float>(rot_dir) - 9.f) + 1.f);
                else
                    rot_dir_w = std::fabs(std::fabs(static_cast<float>(rot_dir) - 27.f) + 1.f);
                const float group_dir_w =
                    4.f - std::fabs(static_cast<float>(path_list_[static_cast<size_t>(i % kPathNum)]) -
                                    3.f);
                float score = (1.f - std::sqrt(std::sqrt(cfg.dir_weight * dir_diff))) *
                              rot_dir_w * rot_dir_w * rot_dir_w * rot_dir_w;
                if (relative_goal_dis < cfg.goal_close_dis)
                    score = (1.f - std::sqrt(std::sqrt(cfg.dir_weight * dir_diff))) *
                            group_dir_w * group_dir_w;
                if (score > 0.f)
                {
                    clear_path_per_group_score[static_cast<size_t>(
                        kGroupNum * rot_dir + path_list_[static_cast<size_t>(i % kPathNum)])] +=
                        score;
                }
            }

            float max_score = 0.f;
            selected_group_id = -1;
            for (int i = 0; i < 36 * kGroupNum; ++i)
            {
                const int rot_dir = i / kGroupNum;
                const float rot_ang =
                    (10.f * static_cast<float>(rot_dir) - 180.f) * static_cast<float>(M_PI) /
                    180.f;
                float rot_deg = 10.f * static_cast<float>(rot_dir);
                if (rot_deg > 180.f)
                    rot_deg -= 360.f;
                const bool rot_ok =
                    !cfg.check_rot_obstacle ||
                    (rot_ang * 180.f / static_cast<float>(M_PI) > min_obs_ang_cw &&
                     rot_ang * 180.f / static_cast<float>(M_PI) < min_obs_ang_ccw) ||
                    (cfg.two_way_drive && rot_deg > min_obs_ang_cw && rot_deg < min_obs_ang_ccw);
                if (clear_path_per_group_score[static_cast<size_t>(i)] > max_score && rot_ok)
                {
                    max_score = clear_path_per_group_score[static_cast<size_t>(i)];
                    selected_group_id = i;
                }
            }

            if (selected_group_id >= 0)
            {
                const int rot_dir = selected_group_id / kGroupNum;
                selected_rot_ang =
                    (10.f * static_cast<float>(rot_dir) - 180.f) * static_cast<float>(M_PI) /
                    180.f;
                selected_group_id = selected_group_id % kGroupNum;
                used_path_scale = path_scale;
                used_path_range = path_range;
                path_found = true;
                break;
            }

            if (path_scale >= cfg.min_path_scale + cfg.path_scale_step)
            {
                path_scale -= cfg.path_scale_step;
                path_range = cfg.adjacent_range * path_scale / def_path_scale;
            }
            else
            {
                path_range -= cfg.path_range_step;
            }
        }

        body_path_.clear();
        path.clear();
        path_init_ = false;
        path_point_id_ = 0;

        if (!path_found || selected_group_id < 0)
        {
            goal_reachable = false;
            // Stay put path (pathFollower convention).
            body_path_.push_back({0.f, 0.f});
            path_rec_ = robot;
            path_yaw_rec_ = yaw;
            path_init_ = true;
            return false;
        }

        const auto &sp = start_paths_[static_cast<size_t>(selected_group_id)];
        for (const auto &pt : sp)
        {
            const float dis = std::hypot(pt.x, pt.y);
            if (dis <= used_path_range / used_path_scale &&
                dis <= relative_goal_dis / used_path_scale)
            {
                const float bx =
                    used_path_scale *
                    (std::cos(selected_rot_ang) * pt.x - std::sin(selected_rot_ang) * pt.y);
                const float by =
                    used_path_scale *
                    (std::sin(selected_rot_ang) * pt.x + std::cos(selected_rot_ang) * pt.y);
                body_path_.push_back({bx, by});
                // World polyline for logs / agentArrived distance still uses goal.
                path.push_back({robot.x + c * bx - s * by, robot.y + s * bx + c * by});
            }
            else
            {
                break;
            }
        }

        if (body_path_.empty())
            body_path_.push_back({0.f, 0.f});

        path_rec_ = robot;
        path_yaw_rec_ = yaw;
        path_init_ = true;
        goal_reachable = true;
        return body_path_.size() > 1;
    }

    /**
     * pathFollower-style tracking. Writes body-frame velocity into *vx,*vy,*wz.
     * Returns true when hold-at-goal frames are satisfied (caller stops nav).
     */
    bool follow(NavVec2 robot, float yaw, float dt, const std::vector<NavVec2> &hits_world,
                float *vx, float *vy, float *wz)
    {
        *vx = *vy = *wz = 0.f;
        if (!has_goal)
            return false;

        const float dist_goal = dist_to_goal(robot);
        if (dist_goal < cfg.goal_reach_dist)
        {
            vehicle_speed_ = 0.f;
            vehicle_yaw_rate_ = 0.f;
            ++arrived_hold_;
            return arrived_hold_ >= cfg.goal_reach_hold_frames;
        }
        arrived_hold_ = 0;

        if (!path_init_ || body_path_.empty() || body_path_.size() <= 1)
        {
            // No usable local path: face goal, creep if front is clear.
            const float desired = std::atan2(goal.y - robot.y, goal.x - robot.x);
            const float yaw_err = NavWrapToPi(desired - yaw);
            const float max_yaw_rate =
                cfg.max_yaw_rate_deg * static_cast<float>(M_PI) / 180.f;
            *wz = NavClamp(cfg.yaw_rate_gain * yaw_err, -max_yaw_rate, max_yaw_rate);
            if (std::fabs(yaw_err) < 0.40f)
                *vx = std::min(cfg.nav_speed, 0.18f);
            else
                *vx = 0.f;
            *vy = 0.f;
            apply_safety(robot, yaw, dt, hits_world, vx, vy, wz);
            clamp_cmd(vx, vy, wz);
            return false;
        }

        const float cr = std::cos(path_yaw_rec_);
        const float sr = std::sin(path_yaw_rec_);
        const float vehicle_x_rel =
            cr * (robot.x - path_rec_.x) + sr * (robot.y - path_rec_.y);
        const float vehicle_y_rel =
            -sr * (robot.x - path_rec_.x) + cr * (robot.y - path_rec_.y);

        const int path_size = static_cast<int>(body_path_.size());
        const float end_dis = std::hypot(body_path_.back().x - vehicle_x_rel,
                                         body_path_.back().y - vehicle_y_rel);

        while (path_point_id_ < path_size - 1)
        {
            const float dx = body_path_[static_cast<size_t>(path_point_id_)].x - vehicle_x_rel;
            const float dy = body_path_[static_cast<size_t>(path_point_id_)].y - vehicle_y_rel;
            if (std::hypot(dx, dy) < cfg.look_ahead_dis)
                ++path_point_id_;
            else
                break;
        }

        const float dis_x =
            body_path_[static_cast<size_t>(path_point_id_)].x - vehicle_x_rel;
        const float dis_y =
            body_path_[static_cast<size_t>(path_point_id_)].y - vehicle_y_rel;
        const float dis = std::hypot(dis_x, dis_y);
        const float path_dir = std::atan2(dis_y, dis_x);

        float dir_diff = NavWrapToPi(yaw - path_yaw_rec_ - path_dir);

        float joy_speed2 = cfg.nav_speed;
        if (cfg.forbid_reverse && !cfg.two_way_drive)
        {
            // One-way: large rear heading → rotate in place (no reverse).
            if (std::fabs(dir_diff) > static_cast<float>(M_PI) * 0.5f)
            {
                joy_speed2 = 0.f;
            }
        }

        const float max_yaw_rate = cfg.max_yaw_rate_deg * static_cast<float>(M_PI) / 180.f;
        if (std::fabs(vehicle_speed_) < 2.f * cfg.max_accel * dt)
            vehicle_yaw_rate_ = -cfg.stop_yaw_rate_gain * dir_diff;
        else
            vehicle_yaw_rate_ = -cfg.yaw_rate_gain * dir_diff;
        vehicle_yaw_rate_ = NavClamp(vehicle_yaw_rate_, -max_yaw_rate, max_yaw_rate);

        if (path_size <= 1 || (dis < cfg.stop_dis_thre && cfg.no_rot_at_goal))
            vehicle_yaw_rate_ = 0.f;

        if (path_size <= 1)
            joy_speed2 = 0.f;
        else if (end_dis / cfg.slow_dwn_dis_thre < 1.f)
            joy_speed2 *= end_dis / cfg.slow_dwn_dis_thre;

        // Accelerate only when roughly facing the path.
        if ((std::fabs(dir_diff) < cfg.dir_diff_thre ||
             (dis < cfg.goal_close_dis && std::fabs(dir_diff) < cfg.omni_dir_diff_thre)) &&
            dis > cfg.stop_dis_thre)
        {
            if (vehicle_speed_ < joy_speed2)
                vehicle_speed_ += cfg.max_accel * dt;
            else if (vehicle_speed_ > joy_speed2)
                vehicle_speed_ -= cfg.max_accel * dt;
        }
        else
        {
            if (vehicle_speed_ > 0.f)
                vehicle_speed_ -= cfg.max_accel * dt;
            else if (vehicle_speed_ < 0.f)
                vehicle_speed_ += cfg.max_accel * dt;
        }
        vehicle_speed_ = NavClamp(vehicle_speed_, cfg.vx_min, cfg.vx_max);
        if (cfg.forbid_reverse)
            vehicle_speed_ = std::max(0.f, vehicle_speed_);

        // Large heading error → rotate in place (WTW-friendly, like old nav).
        if (std::fabs(dir_diff) > 0.55f)
        {
            vehicle_speed_ = 0.f;
            *vx = 0.f;
            *vy = 0.f;
            *wz = vehicle_yaw_rate_;
        }
        else if (std::fabs(vehicle_speed_) <= cfg.max_accel * dt)
        {
            *vx = 0.f;
            *vy = 0.f;
            *wz = vehicle_yaw_rate_;
        }
        else
        {
            // Prefer forward + yaw; keep lateral small for WTW stability.
            *vx = std::cos(dir_diff) * vehicle_speed_;
            // 横向 ±0.20（原 ±0.15 太紧，直线行走时侧向纠偏不足导致漂移）
            *vy = NavClamp(-std::sin(dir_diff) * vehicle_speed_ * 0.35f, -0.20f, 0.20f);
            *wz = vehicle_yaw_rate_;
        }

        apply_safety(robot, yaw, dt, hits_world, vx, vy, wz);
        clamp_cmd(vx, vy, wz);
        return false;
    }

    bool hard_stop_active() const { return hs_active_; }

private:
    static constexpr float kGridVoxelSize = 0.02f;
    static constexpr float kSearchRadius = 0.55f;
    static constexpr float kGridVoxelOffsetX = 3.2f;
    static constexpr float kGridVoxelOffsetY = 4.5f;

    bool loaded_ = false;
    std::vector<int> path_list_;
    std::vector<float> end_dir_path_;
    std::vector<std::vector<NavVec2>> start_paths_;
    std::vector<std::vector<int>> correspondences_;

    std::vector<NavVec2> body_path_;
    NavVec2 path_rec_{};
    float path_yaw_rec_ = 0.f;
    bool path_init_ = false;
    int path_point_id_ = 0;
    float vehicle_speed_ = 0.f;
    float vehicle_yaw_rate_ = 0.f;
    int arrived_hold_ = 0;

    bool hs_active_ = false;
    float hs_side_ = 0.f;
    float hs_time_s_ = 0.f;

    bool skip_rot_dir(int rot_dir, float joy_dir, float ang_diff) const
    {
        if (cfg.dir_to_vehicle)
        {
            if (std::fabs(joy_dir) <= 90.f)
            {
                if (std::fabs(10.f * static_cast<float>(rot_dir) - 180.f) > cfg.dir_thre)
                    return true;
            }
            else if ((10.f * static_cast<float>(rot_dir) > cfg.dir_thre &&
                      360.f - 10.f * static_cast<float>(rot_dir) > cfg.dir_thre))
            {
                return true;
            }
            return false;
        }
        return ang_diff > cfg.dir_thre;
    }

    void clamp_cmd(float *vx, float *vy, float *wz) const
    {
        *vx = NavClamp(*vx, cfg.vx_min, cfg.vx_max);
        *vy = NavClamp(*vy, cfg.vy_min, cfg.vy_max);
        *wz = NavClamp(*wz, cfg.w_min, cfg.w_max);
        if (cfg.forbid_reverse)
            *vx = std::max(0.f, *vx);
    }

    void apply_safety(NavVec2 robot, float yaw, float dt, const std::vector<NavVec2> &hits,
                      float *vx, float *vy, float *wz)
    {
        const float cone =
            cfg.hard_stop_cone_deg * static_cast<float>(M_PI) / 180.f;
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);
        float nearest = 9.9f;
        float left_clear = 9.9f, right_clear = 9.9f;
        float blocker_by = 0.f;
        // Downsample for safety (same budget as path scoring) so dense utlidar
        // ground/self returns cannot keep hard-stop latched forever.
        const int n_hits = static_cast<int>(hits.size());
        const int stride = std::max(1, n_hits / std::max(1, cfg.max_cloud_pts));
        for (int i = 0; i < n_hits; i += stride)
        {
            const auto &h = hits[static_cast<size_t>(i)];
            const float wx = h.x - robot.x;
            const float wy = h.y - robot.y;
            const float bx = c * wx + s * wy;
            const float by = -s * wx + c * wy;
            const float d = std::hypot(bx, by);
            if (d < cfg.safety_ignore_range)
                continue;
            const float ang = std::atan2(by, bx);
            if (std::fabs(ang) < cone && bx > 0.f)
            {
                if (d < nearest)
                {
                    nearest = d;
                    blocker_by = by;
                }
            }
            if (bx > 0.f && by > 0.15f)
                left_clear = std::min(left_clear, d);
            else if (bx > 0.f && by < -0.15f)
                right_clear = std::min(right_clear, d);
        }

        if (!hs_active_ && nearest < cfg.hard_stop_dist)
        {
            hs_active_ = true;
            hs_time_s_ = 0.f;
            // Prefer turning away from the blocking point; else freer flank.
            if (std::fabs(blocker_by) > 0.05f)
                hs_side_ = (blocker_by > 0.f) ? -1.f : 1.f;
            else
                hs_side_ = (left_clear >= right_clear) ? 1.f : -1.f;
        }
        else if (hs_active_ && nearest > cfg.hard_stop_release_dist)
        {
            hs_active_ = false;
            hs_time_s_ = 0.f;
        }

        if (!hs_active_)
        {
            if (nearest < cfg.hard_stop_release_dist && nearest > 1e-3f)
            {
                const float t = (nearest - cfg.hard_stop_dist) /
                                std::max(1e-3f, cfg.hard_stop_release_dist - cfg.hard_stop_dist);
                *vx *= NavClamp(t, 0.f, 1.f);
            }
            return;
        }

        hs_time_s_ += std::max(dt, 1.0e-4f);
        const float max_yaw_rate =
            cfg.max_yaw_rate_deg * static_cast<float>(M_PI) / 180.f;

        // Timed escape: constant wz with vx=0 + local odom freezes xy → forever
        // spin. After hard_stop_max_s, keep a gentle turn but allow creep so the
        // planner can leave the latch (and SLAM/local pose can advance).
        if (hs_time_s_ > cfg.hard_stop_max_s)
        {
            *vy = 0.f;
            *vx = std::min(std::max(*vx, 0.f), cfg.hard_stop_creep_vx);
            if (*vx < 1e-3f)
                *vx = cfg.hard_stop_creep_vx;
            *wz = hs_side_ * std::min(0.35f, max_yaw_rate);
            // Drop latch periodically so a newly clear cone can release.
            if (hs_time_s_ > cfg.hard_stop_max_s + 1.5f &&
                nearest > cfg.hard_stop_dist)
            {
                hs_active_ = false;
                hs_time_s_ = 0.f;
            }
            return;
        }

        vehicle_speed_ = 0.f;
        *vx = 0.f;
        *vy = 0.f;
        *wz = hs_side_ * std::min(0.45f, max_yaw_rate);
    }

    static int read_ply_header(FILE *fp)
    {
        char str[64];
        std::string cur, last;
        int point_num = -1;
        while (cur != "end_header")
        {
            if (std::fscanf(fp, "%63s", str) != 1)
                return -1;
            last = cur;
            cur = str;
            if (cur == "vertex" && last == "element")
            {
                if (std::fscanf(fp, "%d", &point_num) != 1)
                    return -1;
            }
        }
        return point_num;
    }

    bool read_start_paths(const std::string &file)
    {
        FILE *fp = std::fopen(file.c_str(), "r");
        if (!fp)
        {
            std::cerr << "[nav-autonomy] cannot open " << file << std::endl;
            return false;
        }
        const int n = read_ply_header(fp);
        if (n < 0)
        {
            std::fclose(fp);
            return false;
        }
        for (int i = 0; i < n; ++i)
        {
            float x, y, z;
            int gid;
            if (std::fscanf(fp, "%f %f %f %d", &x, &y, &z, &gid) != 4)
            {
                std::fclose(fp);
                return false;
            }
            if (gid >= 0 && gid < kGroupNum)
                start_paths_[static_cast<size_t>(gid)].push_back({x, y});
        }
        std::fclose(fp);
        return true;
    }

    bool read_path_list(const std::string &file)
    {
        FILE *fp = std::fopen(file.c_str(), "r");
        if (!fp)
        {
            std::cerr << "[nav-autonomy] cannot open " << file << std::endl;
            return false;
        }
        const int n = read_ply_header(fp);
        if (n != kPathNum)
        {
            std::cerr << "[nav-autonomy] pathList size " << n << " != " << kPathNum
                      << std::endl;
            std::fclose(fp);
            return false;
        }
        for (int i = 0; i < n; ++i)
        {
            float ex, ey, ez;
            int pid, gid;
            if (std::fscanf(fp, "%f %f %f %d %d", &ex, &ey, &ez, &pid, &gid) != 5)
            {
                std::fclose(fp);
                return false;
            }
            if (pid >= 0 && pid < kPathNum && gid >= 0 && gid < kGroupNum)
            {
                path_list_[static_cast<size_t>(pid)] = gid;
                end_dir_path_[static_cast<size_t>(pid)] =
                    2.f * std::atan2(ey, ex) * 180.f / static_cast<float>(M_PI);
            }
        }
        std::fclose(fp);
        return true;
    }

    bool read_correspondences(const std::string &file)
    {
        FILE *fp = std::fopen(file.c_str(), "r");
        if (!fp)
        {
            std::cerr << "[nav-autonomy] cannot open " << file << std::endl;
            return false;
        }
        for (int i = 0; i < kGridVoxelNum; ++i)
        {
            int grid_id = -1;
            if (std::fscanf(fp, "%d", &grid_id) != 1)
            {
                std::fclose(fp);
                std::cerr << "[nav-autonomy] correspondences truncated at " << i << std::endl;
                return false;
            }
            while (true)
            {
                int path_id = -1;
                if (std::fscanf(fp, "%d", &path_id) != 1)
                {
                    std::fclose(fp);
                    return false;
                }
                if (path_id == -1)
                    break;
                if (grid_id >= 0 && grid_id < kGridVoxelNum && path_id >= 0 &&
                    path_id < kPathNum)
                {
                    correspondences_[static_cast<size_t>(grid_id)].push_back(path_id);
                }
            }
        }
        std::fclose(fp);
        return true;
    }
};

} // namespace unitree::common
