// 订阅仿真 DDS（domain 1 / lo），用 MuJoCo 做正向运动学，
// 把各连杆世界位姿打成一行 JSON 到 stdout，供浏览器三维视图使用。
//
//   ./go2_pose_dump [scene.xml]
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include <mujoco/mujoco.h>

#include "unitree/idl/go2/LowState_.hpp"
#include "unitree/idl/go2/SportModeState_.hpp"
#include "unitree/robot/channel/channel_factory.hpp"
#include "unitree/robot/channel/channel_subscriber.hpp"

namespace
{
constexpr const char *kMotors[12] = {
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
};

std::mutex g_mu;
float g_q[12] = {};
float g_quat[4] = {1, 0, 0, 0};
float g_pos[3] = {0, 0, 0.45f};
std::atomic<bool> g_have_low{false};

void OnLow(const void *message)
{
    const auto *state = static_cast<const unitree_go::msg::dds_::LowState_ *>(message);
    std::lock_guard<std::mutex> lock(g_mu);
    for (int i = 0; i < 12; ++i)
        g_q[i] = state->motor_state()[i].q();
    const auto &quat = state->imu_state().quaternion();
    for (int i = 0; i < 4; ++i)
        g_quat[i] = quat[static_cast<size_t>(i)];
    g_have_low = true;
}

void OnHigh(const void *message)
{
    const auto *state = static_cast<const unitree_go::msg::dds_::SportModeState_ *>(message);
    std::lock_guard<std::mutex> lock(g_mu);
    for (int i = 0; i < 3; ++i)
        g_pos[i] = state->position()[static_cast<size_t>(i)];
}

void WritePoses(mjModel *model, mjData *data)
{
    std::fputc('{', stdout);
    std::fputs("\"bodies\":{", stdout);
    bool first = true;
    for (int i = 1; i < model->nbody; ++i)
    {
        const char *name = mj_id2name(model, mjOBJ_BODY, i);
        if (name == nullptr || name[0] == '\0')
            continue;
        if (!first)
            std::fputc(',', stdout);
        first = false;
        const mjtNum *p = data->xpos + 3 * i;
        const mjtNum *q = data->xquat + 4 * i;
        std::fprintf(stdout,
                     "\"%s\":{\"pos\":[%.5f,%.5f,%.5f],\"wxyz\":[%.5f,%.5f,%.5f,%.5f]}",
                     name, p[0], p[1], p[2], q[0], q[1], q[2], q[3]);
    }
    std::fputs("}}\n", stdout);
    std::fflush(stdout);
}
} // namespace

int main(int argc, char **argv)
{
    const char *scene = argc > 1 ? argv[1] : "scenes/scene_nav.xml";
    char err[1024] = {};
    mjModel *model = mj_loadXML(scene, nullptr, err, sizeof(err));
    if (model == nullptr)
    {
        std::fprintf(stderr, "go2_pose_dump: 无法加载 %s (%s)\n", scene, err);
        return 1;
    }
    mjData *data = mj_makeData(model);

    int free_adr = -1;
    for (int j = 0; j < model->njnt; ++j)
    {
        if (model->jnt_type[j] == mjJNT_FREE)
        {
            free_adr = model->jnt_qposadr[j];
            break;
        }
    }
    int motor_adr[12];
    for (int i = 0; i < 12; ++i)
    {
        const int jid = mj_name2id(model, mjOBJ_JOINT, kMotors[i]);
        if (jid < 0)
        {
            std::fprintf(stderr, "go2_pose_dump: 缺少关节 %s\n", kMotors[i]);
            return 1;
        }
        motor_adr[i] = model->jnt_qposadr[jid];
    }
    if (free_adr < 0)
    {
        std::fprintf(stderr, "go2_pose_dump: 模型没有自由关节\n");
        return 1;
    }

    unitree::robot::ChannelFactory::Instance()->Init(1, "lo");
    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_> low_sub("rt/lowstate");
    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_> high_sub("rt/sportmodestate");
    low_sub.InitChannel(OnLow);
    high_sub.InitChannel(OnHigh);
    std::fprintf(stderr, "go2_pose_dump: listening rt/lowstate + rt/sportmodestate scene=%s\n", scene);

    while (true)
    {
        if (g_have_low)
        {
            float q[12];
            float quat[4];
            float pos[3];
            {
                std::lock_guard<std::mutex> lock(g_mu);
                std::memcpy(q, g_q, sizeof(q));
                std::memcpy(quat, g_quat, sizeof(quat));
                std::memcpy(pos, g_pos, sizeof(pos));
            }
            const float norm = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]);
            if (norm < 1e-4f)
            {
                quat[0] = 1;
                quat[1] = quat[2] = quat[3] = 0;
            }
            data->qpos[free_adr + 0] = pos[0];
            data->qpos[free_adr + 1] = pos[1];
            data->qpos[free_adr + 2] = pos[2];
            data->qpos[free_adr + 3] = quat[0];
            data->qpos[free_adr + 4] = quat[1];
            data->qpos[free_adr + 5] = quat[2];
            data->qpos[free_adr + 6] = quat[3];
            for (int i = 0; i < 12; ++i)
                data->qpos[motor_adr[i]] = q[i];
            mj_forward(model, data);
            WritePoses(model, data);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }
}
