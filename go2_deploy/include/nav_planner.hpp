#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <math.h>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace unitree::common
{

struct NavVec2
{
    float x = 0.f;
    float y = 0.f;
};

struct NavWallSpec
{
    float cx = 0.f;
    float cy = 0.f;
    float sx = 0.f; // full size x
    float sy = 0.f; // full size y
};

struct NavPlannerConfig
{
    float grid_resolution = 0.05f;
    float plan_expand = 0.80f;
    float goal_inset = 0.40f;
    float min_map_size = 4.0f;
    float lidar_range = 4.5f;
    float lidar_body_offset_x = 0.30f;
    float lidar_body_offset_y = 0.00f;
    float map_inflation = 0.20f;
    float pillar_size = 0.30f;
    float ray_stop_margin = 0.10f;
    float robot_clear = 0.22f;
    float lookahead = 0.65f;
    float goal_reach_dist = 0.35f;
    float hit_repulse_dist = 0.6f;
    float hit_repulse_gain = 0.55f;
    // Repulsion only uses hits inside this forward half-cone (rad), so body /
    // ground returns behind/beside the dog do not average the push to ~0.
    float repulse_fov_deg = 60.0f;
    // Use only the N closest in-FOV hits (Mid-360 returns 1000+ noisy points).
    int repulse_max_pts = 24;
    // Hard stop state machine: engage below hard_stop_dist, only release above
    // hard_stop_release_dist (hysteresis); sidestep direction is locked for
    // hard_stop_lock_frames to stop left/right dithering; if the blocking point
    // vanishes while close (entered lidar blind zone), keep braking for
    // blind_hold_frames instead of driving straight into it.
    float hard_stop_dist = 0.55f;
    float hard_stop_release_dist = 0.80f;
    float hard_stop_cone_deg = 35.0f;
    int hard_stop_lock_frames = 20;
    int blind_hold_frames = 15;
    // Reconsider dodge side only when the other flank is this much clearer.
    float side_switch_margin = 0.15f;
    float nav_speed = 0.25f;
    int goal_reach_hold_frames = 50;
    float lidar_scan_z = 0.10f;
    // |yaw_err| above this → in-place turn only (no translate / no reverse).
    float turn_in_place_deg = 35.0f;
    // Never command reverse while tracking a path (WTW still can side-step).
    bool forbid_reverse = true;
    float vx_min = -1.0f;
    float vx_max = 1.0f;
    float vy_min = -1.0f;
    float vy_max = 1.0f;
    float w_min = -1.5f;
    float w_max = 1.5f;
    int replan_interval = 5;
    bool seed_static_map = true;
    std::vector<NavWallSpec> walls;
    std::vector<NavVec2> pillars;
};

enum class NavCell : int8_t
{
    Unknown = -1,
    Free = 0,
    Occupied = 1
};

inline float NavWrapToPi(float angle)
{
    // Match newtest: (angle + pi) % (2pi) - pi  (Python remainder is non-negative)
    const float two_pi = 2.f * static_cast<float>(M_PI);
    float a = std::fmod(angle + static_cast<float>(M_PI), two_pi);
    if (a < 0.f)
    {
        a += two_pi;
    }
    return a - static_cast<float>(M_PI);
}

inline float NavClamp(float v, float lo, float hi)
{
    return std::max(lo, std::min(hi, v));
}

/**
 * Goal-conditioned occupancy planner, ported from newtest:
 * Lidar hit → occupied (inflated); ray → free; unknown is traversable.
 * Map bounds are rebuilt from (robot, goal) + pad + lidar range.
 */
class NavPlanner
{
public:
    NavPlannerConfig cfg;
    NavVec2 goal{};
    bool has_goal = false;
    std::vector<NavVec2> path;
    bool goal_reachable = false;
    // Debug counter for periodic logging (incremented in replan)
    mutable int dbg_step_ = 0;

    void reset()
    {
        has_goal = false;
        path.clear();
        goal_reachable = false;
        grid_.clear();
        last_blocked_.clear();
        width_ = height_ = 0;
        reset_safety_state();
    }

    // Clear hard-stop latch (call on new goal so an old block does not stick).
    void reset_safety_state() const
    {
        hs_active_ = false;
        hs_side_ = 0.f;
        hs_lock_ = 0;
        blind_hold_ = 0;
        prev_cone_d_ = 9.9f;
        prev_cone_n_ = 0;
    }

    /**
     * Clear grid to Unknown + re-seed static obstacles.
     * Called before each update_occupancy() so A* always plans on the
     * *current* lidar view instead of accumulating stale occupied cells.
     */
    void clear_grid()
    {
        if (grid_.empty())
        {
            return;
        }
        std::fill(grid_.begin(), grid_.end(), NavCell::Unknown);
        if (cfg.seed_static_map)
        {
            seed_static();
        }
    }

    /**
     * Rebuild the planning map so it covers robot + goal.
     * This is the deploy-side equivalent of newtest's scene bounds:
     * AABB(robot, goal) expanded by plan_expand, then grown to min_map_size
     * and at least lidar_range around the robot so the first scan is not clipped.
     */
    void set_goal(NavVec2 robot, NavVec2 g)
    {
        goal = g;
        has_goal = true;
        rebuild_bounds(robot, g);
        grid_.assign(static_cast<size_t>(width_ * height_), NavCell::Unknown);
        if (cfg.seed_static_map)
        {
            seed_static();
        }
        path.clear();
        last_blocked_.clear();
        goal_reachable = false;
        reset_safety_state();
    }

    void nudge_goal(NavVec2 robot, float dx, float dy)
    {
        if (!has_goal)
        {
            return;
        }
        set_goal(robot, {goal.x + dx, goal.y + dy});
    }

    void update_occupancy(const std::vector<NavVec2> &hits,
                          const std::vector<std::pair<NavVec2, NavVec2>> &rays)
    {
        if (grid_.empty())
        {
            return;
        }
        const float mark_half = cfg.pillar_size * 0.5f + cfg.map_inflation;
        for (const auto &hit : hits)
        {
            mark_occupied_box(hit.x - mark_half, hit.y - mark_half,
                              hit.x + mark_half, hit.y + mark_half);
        }
        for (const auto &ray : rays)
        {
            bresenham_free(ray.first, ray.second);
        }
    }

    void replan(NavVec2 robot)
    {
        path.clear();
        goal_reachable = false;
        if (!has_goal || grid_.empty())
        {
            return;
        }
        auto blocked = occupancy_to_blocked(robot, goal);
        last_blocked_ = blocked;
        auto [p, ok] = plan_path(robot, goal, blocked);
        path = std::move(p);
        goal_reachable = ok;
        ++dbg_step_;
        if (dbg_step_ % 10 == 0)
        {
            int occ_cnt = 0;
            for (auto c : grid_)
                if (c == NavCell::Occupied)
                    ++occ_cnt;
            std::cout << "[nav-dbg] replan#" << dbg_step_
                      << " robot=(" << robot.x << "," << robot.y << ")"
                      << " goal=(" << goal.x << "," << goal.y << ")"
                      << " grid=" << width_ << "x" << height_
                      << " xmin=" << xmin_ << " ymin=" << ymin_
                      << " occupied=" << occ_cnt << "/" << grid_.size()
                      << " path=" << path.size()
                      << (ok ? " (goal)" : " (frontier)")
                      << std::endl;
            if (!path.empty())
            {
                std::cout << "[nav-dbg]   path[0]=(" << path[0].x << "," << path[0].y << ")"
                          << " path.back=(" << path.back().x << "," << path.back().y << ")"
                          << std::endl;
            }
        }
    }

    NavVec2 pick_tracking_target(NavVec2 robot) const
    {
        if (path.empty())
        {
            return goal;
        }
        const std::vector<uint8_t> &blocked =
            last_blocked_.size() == grid_.size() ? last_blocked_
                                                 : occupancy_to_blocked(robot, goal);
        std::vector<NavVec2> free_path;
        free_path.reserve(path.size());
        for (const auto &p : path)
        {
            auto c = world_to_grid(p);
            if (in_grid(c.first, c.second) &&
                !blocked[idx(c.first, c.second)])
            {
                free_path.push_back(p);
            }
        }
        if (free_path.empty())
        {
            return path.back();
        }
        size_t nearest = 0;
        float best = 1e9f;
        for (size_t i = 0; i < free_path.size(); ++i)
        {
            float d = hypot2(free_path[i], robot);
            if (d < best)
            {
                best = d;
                nearest = i;
            }
        }
        float acc = 0.f;
        for (size_t j = nearest; j + 1 < free_path.size(); ++j)
        {
            acc += hypot2(free_path[j + 1], free_path[j]);
            if (acc >= cfg.lookahead)
            {
                return free_path[j + 1];
            }
        }
        return free_path.back();
    }

    /**
     * Wall-following fallback: when A* fails (path empty), compute a virtual
     * target along the nearest obstacle's tangent.  The tangent direction is
     * chosen to make progress toward the goal.  Combined with
     * apply_hit_repulsion() this produces a "slide along the wall" behavior
     * instead of stopping dead.
     */
    NavVec2 wall_follow_target(NavVec2 robot,
                               const std::vector<NavVec2> &hits) const
    {
        // Find nearest obstacle within repulse range
        NavVec2 nearest{};
        float nearest_d = 1e9f;
        bool found = false;
        for (const auto &h : hits)
        {
            float d = std::hypot(robot.x - h.x, robot.y - h.y);
            if (d < cfg.hit_repulse_dist && d < nearest_d)
            {
                nearest_d = d;
                nearest = h;
                found = true;
            }
        }
        if (!found)
        {
            return goal; // no nearby obstacle — head to goal
        }

        // Normal (obstacle -> robot), normalized
        float nx = (robot.x - nearest.x) / nearest_d;
        float ny = (robot.y - nearest.y) / nearest_d;

        // Direction to goal (world frame)
        float gx = goal.x - robot.x;
        float gy = goal.y - robot.y;

        // Two tangent directions (perpendicular to normal):
        //   left = (-ny, nx),  right = (ny, -nx)
        // Pick the one better aligned with goal direction.
        float dot_l = (-ny) * gx + nx * gy;
        float tx = (dot_l >= 0.f) ? -ny : ny;
        float ty = (dot_l >= 0.f) ? nx : -nx;

        // Virtual target along chosen tangent at lookahead distance
        return {robot.x + tx * cfg.lookahead,
                robot.y + ty * cfg.lookahead};
    }

    void command_for_target(NavVec2 robot, float yaw, NavVec2 target,
                            float *vx, float *vy, float *wz) const
    {
        float dx = target.x - robot.x;
        float dy = target.y - robot.y;
        float dist = std::hypot(dx, dy);
        if (dist <= 1e-6f)
        {
            *vx = *vy = *wz = 0.f;
            return;
        }
        float desired_yaw = std::atan2(dy, dx);
        float yaw_err = NavWrapToPi(desired_yaw - yaw);
        // 诊断：每 20 次打印 robot/target/yaw/yaw_err，定位 target 抖动源头
        static int tgt_dbg = 0;
        if (++tgt_dbg % 20 == 0)
        {
            std::cout << "[nav-tgt] robot=(" << robot.x << "," << robot.y << ")"
                      << " tgt=(" << target.x << "," << target.y << ")"
                      << " yaw=" << yaw << " desired_yaw=" << desired_yaw
                      << " yaw_err=" << yaw_err << " dist=" << dist
                      << std::endl;
        }
        // yaw P gain 1.1→0.7：减 overshoot，避免 target 抖动时 wz 左右摆
        *wz = NavClamp(0.7f * yaw_err, cfg.w_min, cfg.w_max);

        // Large heading error: rotate in place. Old align*bux path produced
        // negative vx (walk backward while spinning) when |yaw_err| > ~90°.
        const float turn_only =
            cfg.turn_in_place_deg * static_cast<float>(M_PI) / 180.f;
        if (std::fabs(yaw_err) > turn_only)
        {
            *vx = 0.f;
            *vy = 0.f;
            return;
        }

        float align = 1.f;
        if (std::fabs(yaw_err) > 20.f * static_cast<float>(M_PI) / 180.f)
        {
            align = std::max(0.55f, std::cos(yaw_err));
        }
        float ux = dx / dist;
        float uy = dy / dist;
        float bux = std::cos(yaw) * ux + std::sin(yaw) * uy;
        float buy = -std::sin(yaw) * ux + std::cos(yaw) * uy;
        if (cfg.forbid_reverse)
        {
            bux = std::max(0.f, bux);
        }
        float s_lim = std::numeric_limits<float>::infinity();
        auto limit_comp = [&](float comp, float lo, float hi) {
            if (std::fabs(comp) < 1e-9f)
            {
                return;
            }
            if (comp > 0.f)
            {
                s_lim = std::min(s_lim, hi / comp);
            }
            else
            {
                s_lim = std::min(s_lim, lo / comp);
            }
        };
        const float vx_lo = cfg.forbid_reverse ? 0.f : cfg.vx_min;
        limit_comp(bux, vx_lo, cfg.vx_max);
        limit_comp(buy, cfg.vy_min, cfg.vy_max);
        if (!std::isfinite(s_lim) || s_lim < 0.f)
        {
            s_lim = 0.f;
        }
        float cmd_speed = std::min(cfg.nav_speed * align, s_lim);
        *vx = NavClamp(cmd_speed * bux, vx_lo, cfg.vx_max);
        *vy = NavClamp(cmd_speed * buy, cfg.vy_min, cfg.vy_max);
    }

    /**
     * Repulsion + hard stop, all computed in BODY frame (bx=forward, by=left).
     *  - Only hits inside the forward FOV cone participate; body/ground returns
     *    behind or beside the dog can no longer average the push toward zero.
     *  - Only the repulse_max_pts closest in-FOV hits are used.
     *  - An obstacle inside hard_stop_dist within hard_stop_cone → vx=0 and a
     *    sidestep toward the freer flank (left/right nearest-hit comparison).
     */
    void apply_hit_repulsion(NavVec2 robot, float yaw,
                             const std::vector<NavVec2> &hits,
                             float *vx, float *vy) const
    {
        const float vx_before = *vx;
        // Ignore body/self returns; only push off real nearby obstacles.
        const float min_hit = std::max(0.20f, cfg.robot_clear * 0.9f);
        const float fov = cfg.repulse_fov_deg * static_cast<float>(M_PI) / 180.f;
        const float cone = cfg.hard_stop_cone_deg * static_cast<float>(M_PI) / 180.f;
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);

        struct Pt
        {
            float d, bx, by;
        };
        std::vector<Pt> front;
        front.reserve(64);
        float cone_min_d = 1e9f;   // nearest distance inside hard-stop cone
        float cone_side_by = 0.f;  // signed lateral pos of that nearest point
        int cone_n = 0;            // points inside the hard-stop cone
        float left_d = 1e9f;       // nearest on left flank (30°..80°)
        float right_d = 1e9f;      // nearest on right flank

        for (const auto &h : hits)
        {
            float wdx = h.x - robot.x;
            float wdy = h.y - robot.y;
            // world → body
            float bx = c * wdx + s * wdy;
            float by = -s * wdx + c * wdy;
            float d = std::hypot(bx, by);
            if (d < min_hit || d >= cfg.hit_repulse_dist || bx <= 1e-3f)
            {
                continue;
            }
            float ang = std::atan2(by, bx); // 0 = straight ahead, +left
            if (std::fabs(ang) > fov)
            {
                continue;
            }
            front.push_back({d, bx, by});
            if (std::fabs(ang) <= cone)
            {
                ++cone_n;
                if (d < cone_min_d)
                {
                    cone_min_d = d;
                    cone_side_by = by;
                }
            }
            if (ang > cone && ang < 1.40f) // flank: cone edge .. ~80°
            {
                left_d = std::min(left_d, d);
            }
            else if (ang < -cone && ang > -1.40f)
            {
                right_d = std::min(right_d, d);
            }
        }

        // ---- Hard stop state machine (hysteresis + locked dodge side) ----
        // Blind-zone latch: a close blocker that suddenly disappears has likely
        // entered the lidar's near blind zone (not actually gone) — keep braking.
        if (hs_active_ && prev_cone_n_ > 0 && prev_cone_d_ < 0.70f && cone_n == 0)
        {
            blind_hold_ = cfg.blind_hold_frames;
        }
        if (blind_hold_ > 0)
        {
            --blind_hold_;
        }

        if (!hs_active_ && cone_min_d < cfg.hard_stop_dist)
        {
            hs_active_ = true;
            float side = (left_d >= right_d) ? 1.f : -1.f; // +1 = step left
            // If the blocking point clearly sits on one side, step the other way.
            if (std::fabs(cone_side_by) > 0.08f)
            {
                side = (cone_side_by > 0.f) ? -1.f : 1.f;
            }
            hs_side_ = side;
            hs_lock_ = cfg.hard_stop_lock_frames;
        }

        if (hs_active_)
        {
            if (hs_lock_ > 0)
            {
                --hs_lock_;
            }
            // After the lock expires, switch sides only if the other flank is
            // clearly clearer (margin prevents single-frame dithering).
            if (hs_lock_ == 0)
            {
                float cur_clear = (hs_side_ > 0.f) ? left_d : right_d;
                float oth_clear = (hs_side_ > 0.f) ? right_d : left_d;
                if (oth_clear > cur_clear + cfg.side_switch_margin)
                {
                    hs_side_ = -hs_side_;
                    hs_lock_ = cfg.hard_stop_lock_frames;
                }
            }
            if (hs_lock_ == 0 && blind_hold_ == 0 &&
                cone_min_d > cfg.hard_stop_release_dist)
            {
                hs_active_ = false; // path ahead open → back to normal nav
            }
        }
        prev_cone_d_ = cone_min_d;
        prev_cone_n_ = cone_n;

        if (hs_active_)
        {
            *vx = 0.f;
            *vy = NavClamp(hs_side_ * 0.85f * cfg.nav_speed,
                           cfg.vy_min, cfg.vy_max);
            if (dbg_step_ % 10 == 0)
            {
                std::cout << "[nav-dbg] HARDSTOP d=" << cone_min_d
                          << " n=" << cone_n
                          << " side=" << (hs_side_ > 0 ? "L" : "R")
                          << " lock=" << hs_lock_ << " blind=" << blind_hold_
                          << " L=" << left_d << " R=" << right_d
                          << " vy=" << *vy << std::endl;
            }
            return;
        }

        if (!front.empty())
        {
            // Closest-N only (they carry the real dodge information).
            std::sort(front.begin(), front.end(),
                      [](const Pt &a, const Pt &b) { return a.d < b.d; });
            const int k = std::min<int>(cfg.repulse_max_pts,
                                        static_cast<int>(front.size()));
            float rep_bx = 0.f;
            float rep_by = 0.f;
            for (int i = 0; i < k; ++i)
            {
                float w = (cfg.hit_repulse_dist - front[i].d) /
                          cfg.hit_repulse_dist;
                rep_bx += w * (-front[i].bx / front[i].d); // push away (back)
                rep_by += w * (-front[i].by / front[i].d); // and sideways
            }
            rep_bx /= static_cast<float>(k);
            rep_by /= static_cast<float>(k);
            if (rep_bx < 0.f)
            {
                rep_bx *= 0.55f; // front obstacle → brake mildly, prefer dodge
            }
            float new_vx = *vx + cfg.hit_repulse_gain * rep_bx;
            float new_vy = *vy + cfg.hit_repulse_gain * rep_by;
            const float vx_lo = cfg.forbid_reverse ? 0.f : cfg.vx_min;
            new_vx = NavClamp(new_vx, vx_lo, cfg.vx_max);
            new_vy = NavClamp(new_vy, cfg.vy_min, cfg.vy_max);
            if (cfg.forbid_reverse && vx_before >= 0.f && new_vx < 0.f)
            {
                new_vx = 0.f;
            }
            if (dbg_step_ % 10 == 0)
            {
                std::cout << "[nav-dbg] repulse n=" << front.size()
                          << " k=" << k
                          << " rep_bx=" << rep_bx << " rep_by=" << rep_by
                          << " vx " << vx_before << "→" << new_vx
                          << " vy→" << new_vy
                          << " cone_min=" << cone_min_d
                          << std::endl;
            }
            *vx = new_vx;
            *vy = new_vy;
        }
        const float sp = std::hypot(*vx, *vy);
        if (sp > cfg.nav_speed && sp > 1e-6f)
        {
            const float sc = cfg.nav_speed / sp;
            *vx *= sc;
            *vy *= sc;
        }
    }

    float dist_to_goal(NavVec2 robot) const
    {
        return std::hypot(goal.x - robot.x, goal.y - robot.y);
    }

    int width() const { return width_; }
    int height() const { return height_; }
    float xmin() const { return xmin_; }
    float ymin() const { return ymin_; }

private:
    // Hard-stop state machine latches (apply_hit_repulsion runs at 50 Hz).
    mutable bool hs_active_ = false;
    mutable float hs_side_ = 0.f;       // +1 = sidestep left, -1 = right
    mutable int hs_lock_ = 0;           // frames the chosen side stays locked
    mutable int blind_hold_ = 0;        // frames to brake after point vanishes
    mutable float prev_cone_d_ = 9.9f;
    mutable int prev_cone_n_ = 0;

    std::vector<NavCell> grid_;
    std::vector<uint8_t> last_blocked_;
    int width_ = 0;
    int height_ = 0;
    float xmin_ = 0.f;
    float xmax_ = 0.f;
    float ymin_ = 0.f;
    float ymax_ = 0.f;

    static float hypot2(NavVec2 a, NavVec2 b)
    {
        return std::hypot(a.x - b.x, a.y - b.y);
    }

    int idx(int ix, int iy) const { return ix * height_ + iy; }

    bool in_grid(int ix, int iy) const
    {
        return ix >= 0 && iy >= 0 && ix < width_ && iy < height_;
    }

    std::pair<int, int> world_to_grid(NavVec2 p) const
    {
        int gx = static_cast<int>(std::round((p.x - xmin_) / cfg.grid_resolution));
        int gy = static_cast<int>(std::round((p.y - ymin_) / cfg.grid_resolution));
        return {gx, gy};
    }

    NavVec2 grid_to_world(int ix, int iy) const
    {
        return {xmin_ + ix * cfg.grid_resolution, ymin_ + iy * cfg.grid_resolution};
    }

    void rebuild_bounds(NavVec2 robot, NavVec2 g)
    {
        const float pad = cfg.plan_expand;
        xmin_ = std::min(robot.x, g.x) - pad;
        xmax_ = std::max(robot.x, g.x) + pad;
        ymin_ = std::min(robot.y, g.y) - pad;
        ymax_ = std::max(robot.y, g.y) + pad;

        auto expand_axis = [](float &lo, float &hi, float min_size) {
            float span = hi - lo;
            if (span < min_size)
            {
                float mid = 0.5f * (lo + hi);
                lo = mid - 0.5f * min_size;
                hi = mid + 0.5f * min_size;
            }
        };
        expand_axis(xmin_, xmax_, cfg.min_map_size);
        expand_axis(ymin_, ymax_, cfg.min_map_size);

        xmin_ = std::min(xmin_, robot.x - cfg.lidar_range);
        xmax_ = std::max(xmax_, robot.x + cfg.lidar_range);
        ymin_ = std::min(ymin_, robot.y - cfg.lidar_range);
        ymax_ = std::max(ymax_, robot.y + cfg.lidar_range);

        width_ = static_cast<int>(std::round((xmax_ - xmin_) / cfg.grid_resolution)) + 1;
        height_ = static_cast<int>(std::round((ymax_ - ymin_) / cfg.grid_resolution)) + 1;
        width_ = std::max(width_, 2);
        height_ = std::max(height_, 2);
    }

    void seed_static()
    {
        const float inflate = cfg.map_inflation;
        for (const auto &w : cfg.walls)
        {
            float hx = w.sx * 0.5f + inflate;
            float hy = w.sy * 0.5f + inflate;
            mark_occupied_box(w.cx - hx, w.cy - hy, w.cx + hx, w.cy + hy);
        }
        const float half = cfg.pillar_size * 0.5f + inflate;
        for (const auto &p : cfg.pillars)
        {
            mark_occupied_box(p.x - half, p.y - half, p.x + half, p.y + half);
        }
    }

    void mark_occupied_box(float x0, float y0, float x1, float y1)
    {
        auto a = world_to_grid({x0, y0});
        auto b = world_to_grid({x1, y1});
        int ix0 = std::min(a.first, b.first);
        int ix1 = std::max(a.first, b.first);
        int iy0 = std::min(a.second, b.second);
        int iy1 = std::max(a.second, b.second);
        for (int ix = ix0; ix <= ix1; ++ix)
        {
            for (int iy = iy0; iy <= iy1; ++iy)
            {
                if (in_grid(ix, iy))
                {
                    grid_[idx(ix, iy)] = NavCell::Occupied;
                }
            }
        }
    }

    void bresenham_free(NavVec2 start, NavVec2 end)
    {
        auto a = world_to_grid(start);
        auto b = world_to_grid(end);
        int gx0 = a.first, gy0 = a.second;
        int gx1 = b.first, gy1 = b.second;
        int dx = std::abs(gx1 - gx0);
        int dy = std::abs(gy1 - gy0);
        int sx = gx0 < gx1 ? 1 : -1;
        int sy = gy0 < gy1 ? 1 : -1;
        int err = dx - dy;
        int gx = gx0, gy = gy0;
        while (true)
        {
            if (in_grid(gx, gy) && grid_[idx(gx, gy)] != NavCell::Occupied)
            {
                grid_[idx(gx, gy)] = NavCell::Free;
            }
            if (gx == gx1 && gy == gy1)
            {
                break;
            }
            int e2 = 2 * err;
            if (e2 > -dy)
            {
                err -= dy;
                gx += sx;
            }
            if (e2 < dx)
            {
                err += dx;
                gy += sy;
            }
        }
    }

    std::vector<uint8_t> occupancy_to_blocked(NavVec2 robot, NavVec2 g) const
    {
        std::vector<uint8_t> blocked(grid_.size(), 0);
        for (size_t i = 0; i < grid_.size(); ++i)
        {
            blocked[i] = grid_[i] == NavCell::Occupied ? 1 : 0;
        }
        auto clear_around = [&](NavVec2 p, float radius) {
            auto c = world_to_grid(p);
            int n = std::max(1, static_cast<int>(std::ceil(radius / cfg.grid_resolution)));
            for (int ix = c.first - n; ix <= c.first + n; ++ix)
            {
                for (int iy = c.second - n; iy <= c.second + n; ++iy)
                {
                    if (in_grid(ix, iy))
                    {
                        blocked[idx(ix, iy)] = 0;
                    }
                }
            }
        };
        clear_around(robot, cfg.robot_clear);
        clear_around(g, 0.20f);
        return blocked;
    }

    std::pair<std::vector<NavVec2>, bool> plan_path(
        NavVec2 start_xy, NavVec2 goal_xy, const std::vector<uint8_t> &blocked) const
    {
        auto direct = astar(start_xy, goal_xy, blocked);
        if (!direct.empty())
        {
            return {direct, true};
        }
        auto start = world_to_grid(start_xy);
        auto goalc = world_to_grid(goal_xy);
        if (!in_grid(start.first, start.second) ||
            blocked[idx(start.first, start.second)])
        {
            return {{}, false};
        }
        const int ndx[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        const int ndy[8] = {0, 0, -1, 1, -1, 1, -1, 1};
        std::queue<std::pair<int, int>> q;
        std::vector<uint8_t> seen(grid_.size(), 0);
        q.push(start);
        seen[idx(start.first, start.second)] = 1;
        int best_ix = start.first, best_iy = start.second;
        float best_d = 1e9f;
        while (!q.empty())
        {
            auto [cx, cy] = q.front();
            q.pop();
            float d = std::hypot(static_cast<float>(cx - goalc.first),
                                 static_cast<float>(cy - goalc.second));
            if (d < best_d)
            {
                best_d = d;
                best_ix = cx;
                best_iy = cy;
            }
            for (int k = 0; k < 8; ++k)
            {
                int nx = cx + ndx[k];
                int ny = cy + ndy[k];
                if (!in_grid(nx, ny) || blocked[idx(nx, ny)] || seen[idx(nx, ny)])
                {
                    continue;
                }
                seen[idx(nx, ny)] = 1;
                q.push({nx, ny});
            }
        }
        if (best_ix == start.first && best_iy == start.second)
        {
            return {{}, false};
        }
        return {astar(start_xy, grid_to_world(best_ix, best_iy), blocked), false};
    }

    std::vector<NavVec2> astar(NavVec2 start_xy, NavVec2 goal_xy,
                               const std::vector<uint8_t> &blocked) const
    {
        auto start = world_to_grid(start_xy);
        auto goalc = world_to_grid(goal_xy);
        if (!in_grid(start.first, start.second))
        {
            return {};
        }
        goalc.first = std::max(0, std::min(width_ - 1, goalc.first));
        goalc.second = std::max(0, std::min(height_ - 1, goalc.second));
        int gx = goalc.first;
        int gy = goalc.second;

        auto heur = [&](int x, int y) {
            return std::hypot(static_cast<float>(x - gx), static_cast<float>(y - gy));
        };

        using Node = std::tuple<float, float, int, int>; // f, g, x, y
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;
        std::vector<float> cost(grid_.size(), std::numeric_limits<float>::infinity());
        std::vector<int> came(grid_.size(), -1);
        int sidx = idx(start.first, start.second);
        cost[sidx] = 0.f;
        open.push({heur(start.first, start.second), 0.f, start.first, start.second});

        const int ndx[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        const int ndy[8] = {0, 0, -1, 1, -1, 1, -1, 1};

        while (!open.empty())
        {
            auto [f, g, cx, cy] = open.top();
            (void)f;
            open.pop();
            if (cx == gx && cy == gy)
            {
                std::vector<NavVec2> out;
                int cur = idx(cx, cy);
                while (cur >= 0)
                {
                    int ix = cur / height_;
                    int iy = cur % height_;
                    out.push_back(grid_to_world(ix, iy));
                    cur = came[cur];
                }
                std::reverse(out.begin(), out.end());
                return out;
            }
            int cidx = idx(cx, cy);
            if (g > cost[cidx])
            {
                continue;
            }
            for (int k = 0; k < 8; ++k)
            {
                int nx = cx + ndx[k];
                int ny = cy + ndy[k];
                if (!in_grid(nx, ny) || blocked[idx(nx, ny)])
                {
                    continue;
                }
                float step = (ndx[k] != 0 && ndy[k] != 0) ? 1.41421356f : 1.f;
                float ng = g + step;
                int nidx = idx(nx, ny);
                if (ng < cost[nidx])
                {
                    cost[nidx] = ng;
                    came[nidx] = cidx;
                    open.push({ng + heur(nx, ny), ng, nx, ny});
                }
            }
        }
        return {};
    }
};

} // namespace unitree::common
