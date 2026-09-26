#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "nav_planner.hpp"

#include "unitree/idl/go2/SportModeState_.hpp"
#include "unitree/idl/ros2/PointCloud2_.hpp"
#include "unitree/robot/channel/channel_subscriber.hpp"

namespace unitree::common
{

/**
 * Pose priority:
 *   1) SLAM bridge file (/tmp/go2_slam_pose.json) when fresh (Point-LIO)
 *   2) rt/sportmodestate DDS
 * Lidar from rt/utlidar/cloud (sim 2D ring or real Mid-360).
 */
class NavSensors
{
public:
    std::string pose_topic = "rt/sportmodestate";
    std::string lidar_topic = "rt/utlidar/cloud";
    std::string slam_pose_file = "/tmp/go2_slam_pose.json";
    float slam_pose_max_age_s = 0.50f;
    bool prefer_slam_pose = true;
    float lidar_range = 4.5f;
    float lidar_body_offset_x = 0.30f;
    float lidar_body_offset_y = 0.00f;
    float lidar_scan_z = 0.10f;
    // Body/lidar-frame height slice. newtest 2D scan is at scan_z=0.10 with no extra
    // filter; 3D utlidar keeps [0, obstacle_h] so ground (~-0.1) is dropped.
    float occupancy_z_min = 0.00f;
    float occupancy_z_max = 0.55f;
    float ray_stop_margin = 0.10f;
    // Near-range gate measured FROM THE LIDAR. Mid-360 real minimum is ~0.1 m;
    // keep 0.15 so close obstacles remain visible (dog-center forward blind
    // zone = lidar offset + this, i.e. ~0.45 m, vs 0.65 m before).
    float lidar_min_range = 0.15f;
    // Self-return filtering (body/lidar frame only): the Mid-360 sees its own
    // trunk, rear shell and swinging legs. A radial gate alone cannot remove
    // points beside/behind the lidar, so use a footprint: a circle around the
    // dog center PLUS a trunk rectangle in lidar coordinates.
    bool self_filter_enable = true;
    float self_radius = 0.26f;       // circle, dog-center frame (lx+ox, ly+oy)
    float self_box_xmin = -0.50f;    // trunk box in lidar frame
    float self_box_xmax = 0.06f;
    float self_box_yhalf = 0.21f;

    void start()
    {
        pose_sub_.reset(
            new unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>(pose_topic));
        pose_sub_->InitChannel(
            std::bind(&NavSensors::on_pose, this, std::placeholders::_1), 1);

        lidar_sub_.reset(
            new unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::PointCloud2_>(lidar_topic));
        lidar_sub_->InitChannel(
            std::bind(&NavSensors::on_lidar, this, std::placeholders::_1), 1);
    }

    /** Call once per control tick before pose_valid()/position(). */
    void refresh()
    {
        if (prefer_slam_pose && !slam_pose_file.empty())
            try_read_slam_file();
    }

    bool pose_valid() const { return pose_valid_.load(); }
    bool lidar_valid() const { return lidar_valid_.load(); }
    bool slam_pose_valid() const { return slam_pose_valid_.load(); }
    const char *pose_source() const
    {
        if (slam_pose_valid_.load())
            return "slam";
        if (dds_pose_valid_.load())
            return "sport";
        return "none";
    }

    NavVec2 position() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return pos_;
    }

    float yaw() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return yaw_;
    }

    /**
     * Convert latest cloud into world-frame hits + free-space rays.
     * yaw/pos: current robot pose (world). Cloud is treated as lidar/body
     * frame unless frame_id looks like odom/world/map.
     */
    void latest_scan(NavVec2 robot, float yaw,
                     std::vector<NavVec2> &hits,
                     std::vector<std::pair<NavVec2, NavVec2>> &rays,
                     std::vector<float> *hit_z_out = nullptr)
    {
        hits.clear();
        rays.clear();
        if (hit_z_out)
        {
            hit_z_out->clear();
        }
        sensor_msgs::msg::dds_::PointCloud2_ cloud;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!lidar_valid_)
            {
                return;
            }
            cloud = cloud_;
        }

        const bool world_frame = is_world_frame(cloud.header().frame_id());
        const float ox = lidar_body_offset_x;
        const float oy = lidar_body_offset_y;
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);
        const float sx = robot.x + c * ox - s * oy;
        const float sy = robot.y + s * ox + c * oy;

        uint32_t x_off = 0, y_off = 4, z_off = 8;
        bool have_xyz = false;
        for (const auto &f : cloud.fields())
        {
            if (f.name() == "x")
            {
                x_off = f.offset();
                have_xyz = true;
            }
            else if (f.name() == "y")
            {
                y_off = f.offset();
            }
            else if (f.name() == "z")
            {
                z_off = f.offset();
            }
        }
        if (!have_xyz && cloud.point_step() < 12)
        {
            return;
        }

        const uint32_t n = cloud.width() * std::max(1u, cloud.height());
        const uint32_t step = cloud.point_step();
        const auto &data = cloud.data();
        if (step == 0 || data.size() < static_cast<size_t>(n) * step)
        {
            return;
        }

        hits.reserve(n);
        rays.reserve(n);
        if (hit_z_out)
        {
            hit_z_out->reserve(n);
        }
        size_t dbg_self = 0;
        for (uint32_t i = 0; i < n; ++i)
        {
            const uint8_t *p = data.data() + static_cast<size_t>(i) * step;
            float lx, ly, lz;
            std::memcpy(&lx, p + x_off, sizeof(float));
            std::memcpy(&ly, p + y_off, sizeof(float));
            std::memcpy(&lz, p + z_off, sizeof(float));

            float wx, wy, height_z;
            if (world_frame)
            {
                wx = lx;
                wy = ly;
                height_z = lz;
            }
            else
            {
                wx = robot.x + c * (lx + ox) - s * (ly + oy);
                wy = robot.y + s * (lx + ox) + c * (ly + oy);
                height_z = lz;
            }

            // newtest 2D lidar has no z filter (all rays at SCAN_Z). For 3D clouds,
            // keep a horizontal slice so ground/ceiling do not become obstacles.
            if (height_z < occupancy_z_min || height_z > occupancy_z_max)
            {
                continue;
            }

            // Self-return filter (body-frame clouds only): drop points that fall
            // inside the dog footprint — trunk shell, rear shell, swinging legs.
            // Without this, ~1400 self/ground points per frame dominate repulsion
            // and make the dog stagger in place.
            if (!world_frame && self_filter_enable)
            {
                float fx = lx + ox; // point in dog-center frame
                float fy = ly + oy;
                bool in_circle = fx * fx + fy * fy <
                                 self_radius * self_radius;
                bool in_box = (lx >= self_box_xmin && lx <= self_box_xmax &&
                               std::fabs(ly) <= self_box_yhalf);
                // Body-shell returns (trunk at z≈0.30-0.45m, swinging legs at
                // z≈0.10-0.30m) escape the 0.26m footprint circle because the
                // Mid-360 sits at the dog's rear (ox=0.30): a lidar return at
                // lx=0.43 is already 0.73 m from the dog center — outside both
                // the footprint circle AND the trunk box (xmax=0.06). These
                // points false-trigger hard_stop at 0.48-0.55 m range.
                // Fix: gate by the LIDAR-frame distance (ld2=lx²+ly²), not the
                // dog-center distance. Within 0.7 m of the lidar and inside
                // |ly|<0.30 (dog body width + margin), drop any body-height z.
                // Real obstacles (chair legs, wall corners) typically sit
                // off-axis (|ly|>0.30) or beyond 0.7 m, so they stay visible.
                float ld2 = lx * lx + ly * ly;
                bool body_self = (lz > 0.10f && lz < 0.50f && ld2 < 1.0f);
                if (in_circle || in_box || body_self)
                {
                    ++dbg_self;
                    continue;
                }
            }

            float dx = wx - sx;
            float dy = wy - sy;
            float dist = std::hypot(dx, dy);
            if (dist <= 1e-6f || dist < lidar_min_range)
            {
                continue;
            }
            float ux = dx / dist;
            float uy = dy / dist;
            const bool hit = dist < lidar_range - 1e-4f;
            if (hit)
            {
                hits.push_back({wx, wy});
                if (hit_z_out)
                {
                    hit_z_out->push_back(height_z);
                }
                float stop = std::max(0.05f, dist - ray_stop_margin);
                rays.push_back({{sx, sy}, {sx + stop * ux, sy + stop * uy}});
            }
            else
            {
                rays.push_back({{sx, sy}, {sx + lidar_range * ux, sy + lidar_range * uy}});
            }
        }
        static int dbg_frame = 0;
        if (++dbg_frame % 50 == 1)
        {
            fprintf(stderr, "[scan_dbg] frame_id=%s n=%u hits=%zu self_filtered=%zu\n",
                    cloud.header().frame_id().c_str(), n, hits.size(), dbg_self);
        }
    }

private:
    unitree::robot::ChannelSubscriberPtr<unitree_go::msg::dds_::SportModeState_> pose_sub_;
    unitree::robot::ChannelSubscriberPtr<sensor_msgs::msg::dds_::PointCloud2_> lidar_sub_;

    mutable std::mutex mutex_;
    NavVec2 pos_{};
    float yaw_ = 0.f;
    std::atomic<bool> pose_valid_{false};
    std::atomic<bool> dds_pose_valid_{false};
    std::atomic<bool> slam_pose_valid_{false};
    std::atomic<bool> lidar_valid_{false};
    sensor_msgs::msg::dds_::PointCloud2_ cloud_;

    static bool is_world_frame(const std::string &fid)
    {
        return fid == "odom" || fid == "world" || fid == "map" ||
               fid == "odom_frame" || fid == "camera_init" || fid == "aft_mapped";
    }

    static double now_s()
    {
        using clock = std::chrono::system_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
    }

    void try_read_slam_file()
    {
        std::ifstream in(slam_pose_file);
        if (!in)
        {
            slam_pose_valid_ = false;
            if (!dds_pose_valid_.load())
                pose_valid_ = false;
            return;
        }
        std::string line;
        std::getline(in, line);
        if (line.empty())
            return;

        double t = 0.0, x = 0.0, y = 0.0, yaw = 0.0;
        auto grab = [&](const char *key, double *out) -> bool {
            const std::string k = std::string("\"") + key + "\"";
            auto p = line.find(k);
            if (p == std::string::npos)
                return false;
            p = line.find(':', p);
            if (p == std::string::npos)
                return false;
            *out = std::atof(line.c_str() + static_cast<long>(p) + 1);
            return true;
        };
        if (!grab("t", &t) || !grab("x", &x) || !grab("y", &y) || !grab("yaw", &yaw))
            return;

        const double age = now_s() - t;
        if (age < -1.0 || age > static_cast<double>(slam_pose_max_age_s))
        {
            slam_pose_valid_ = false;
            if (!dds_pose_valid_.load())
                pose_valid_ = false;
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        pos_.x = static_cast<float>(x);
        pos_.y = static_cast<float>(y);
        yaw_ = static_cast<float>(yaw);
        slam_pose_valid_ = true;
        pose_valid_ = true;
    }

    void on_pose(const void *msg)
    {
        const auto *s = static_cast<const unitree_go::msg::dds_::SportModeState_ *>(msg);
        // Prefer fresh SLAM; keep DDS as fallback only.
        if (prefer_slam_pose && slam_pose_valid_.load())
        {
            dds_pose_valid_ = true;
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        pos_.x = s->position()[0];
        pos_.y = s->position()[1];
        const auto &q = s->imu_state().quaternion();
        // Unitree quaternion is wxyz
        float w = q[0], x = q[1], y = q[2], z = q[3];
        yaw_ = std::atan2(2.f * (w * z + x * y), 1.f - 2.f * (y * y + z * z));
        dds_pose_valid_ = true;
        pose_valid_ = true;
    }

    void on_lidar(const void *msg)
    {
        const auto *c = static_cast<const sensor_msgs::msg::dds_::PointCloud2_ *>(msg);
        std::lock_guard<std::mutex> lock(mutex_);
        cloud_ = *c;
        lidar_valid_ = true;
    }
};

} // namespace unitree::common
