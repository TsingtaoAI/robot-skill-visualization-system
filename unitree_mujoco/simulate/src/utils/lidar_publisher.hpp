#ifndef LIDAR_PUBLISHER_HPP
#define LIDAR_PUBLISHER_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <math.h>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include <unitree/common/thread/recurrent_thread.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/PointField_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

using namespace unitree::robot;

#define TOPIC_UTLIDAR_CLOUD "rt/utlidar/cloud"

/**
 * 2D lidar via mj_ray, published as PointCloud2 on the same topic as Go2 utlidar.
 * Points are in the lidar/body frame (x forward, y left) so go2_deploy can
 * transform them with LowState yaw + SportModeState xy — same path as real robot.
 */
class LidarPublisher
{
public:
    LidarPublisher(const mjModel *model, const mjData *data,
                   int domain_id, const std::string &interface,
                   int n_rays = 181, float range = 4.5f, float dt_s = 0.1f)
        : m_(model), d_(data), n_rays_(n_rays), range_(range)
    {
        ChannelFactory::Instance()->Init(domain_id, interface);
        init_msg();
        publisher_.reset(
            new ChannelPublisher<sensor_msgs::msg::dds_::PointCloud2_>(TOPIC_UTLIDAR_CLOUD));
        publisher_->InitChannel();
        const int dt_us = static_cast<int>(dt_s * 1e6);
        printf("LidarPublisher: %s  rays=%d range=%.1fm\n", TOPIC_UTLIDAR_CLOUD, n_rays_, range_);
        thread_ = std::make_shared<unitree::common::RecurrentThread>(
            "LidarPublisher", UT_CPU_ID_NONE, dt_us,
            std::bind(&LidarPublisher::publish, this));
    }

private:
    const mjModel *m_;
    const mjData *d_;
    int n_rays_;
    float range_;
    unitree::common::RecurrentThreadPtr thread_;
    ChannelPublisherPtr<sensor_msgs::msg::dds_::PointCloud2_> publisher_;
    sensor_msgs::msg::dds_::PointCloud2_ msg_;

    void init_msg()
    {
        msg_.header().frame_id() = "utlidar_lidar";
        msg_.height() = 1;
        msg_.width() = static_cast<uint32_t>(n_rays_);
        msg_.is_bigendian() = false;
        msg_.point_step() = 12;
        msg_.row_step() = 12 * static_cast<uint32_t>(n_rays_);
        msg_.is_dense() = true;
        msg_.fields().resize(3);
        msg_.fields()[0].name("x");
        msg_.fields()[0].offset(0);
        msg_.fields()[0].datatype(sensor_msgs::msg::dds_::PointField_Constants::FLOAT32_);
        msg_.fields()[0].count(1);
        msg_.fields()[1].name("y");
        msg_.fields()[1].offset(4);
        msg_.fields()[1].datatype(sensor_msgs::msg::dds_::PointField_Constants::FLOAT32_);
        msg_.fields()[1].count(1);
        msg_.fields()[2].name("z");
        msg_.fields()[2].offset(8);
        msg_.fields()[2].datatype(sensor_msgs::msg::dds_::PointField_Constants::FLOAT32_);
        msg_.fields()[2].count(1);
        msg_.data().assign(static_cast<size_t>(n_rays_) * 12, 0);
    }

    void publish()
    {
        if (!m_ || !d_)
        {
            return;
        }
        int bid = mj_name2id(const_cast<mjModel *>(m_), mjOBJ_BODY, "base_link");
        if (bid < 0)
        {
            bid = mj_name2id(const_cast<mjModel *>(m_), mjOBJ_BODY, "torso_link");
        }
        if (bid < 0)
        {
            return;
        }

        const mjtNum *xpos = d_->xpos + 3 * bid;
        const mjtNum *xmat = d_->xmat + 9 * bid;
        const float yaw = static_cast<float>(std::atan2(xmat[3], xmat[0]));
        constexpr float ox = 0.30f;
        constexpr float oz = 0.10f;
        const float c = std::cos(yaw);
        const float s = std::sin(yaw);
        const mjtNum pnt[3] = {
            xpos[0] + c * ox,
            xpos[1] + s * ox,
            xpos[2] + oz};

        mjtByte geomgroup[6] = {1, 0, 0, 0, 0, 0};
        auto *data = msg_.data().data();
        for (int i = 0; i < n_rays_; ++i)
        {
            const float az = static_cast<float>(
                (-180.0 + 359.0 * i / std::max(1, n_rays_ - 1)) * M_PI / 180.0);
            mjtNum vec[3] = {std::cos(yaw + az), std::sin(yaw + az), 0.0};
            int geomid = -1;
            mjtNum dist = mj_ray(const_cast<mjModel *>(m_), const_cast<mjData *>(d_),
                                 pnt, vec, geomgroup, 1, -1, &geomid);
            if (dist < 0.0 || dist > range_)
            {
                dist = range_;
            }
            const float lx = static_cast<float>(dist) * std::cos(az);
            const float ly = static_cast<float>(dist) * std::sin(az);
            const float lz = 0.10f; // NAV_LIDAR_SCAN_Z
            std::memcpy(data + i * 12 + 0, &lx, 4);
            std::memcpy(data + i * 12 + 4, &ly, 4);
            std::memcpy(data + i * 12 + 8, &lz, 4);
        }
        if (publisher_)
        {
            publisher_->Write(msg_);
        }
    }
};

#endif
