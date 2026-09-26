#pragma once

/**
 * AgentOrchestrator: multi-skill entry for demo / future AI.
 *
 * - Policies are loaded + dummy-forwarded at process start (not between skills).
 * - Consecutive same-skill steps reuse the live controller (no reset, no stand).
 * - Long official-stand bridge only after recovery_bridge_s (run_250 / spring_jump
 *   0.6s, hop 1.0s). Other different-skill switches skip that pause.
 * - Switching to a *different* skill holds official Stand (kp=60) for one tick
 *   in ArmSkill so the new policy is reset on a standing pose, not mid-gait.
 * - IdleStand already is official stand; first skill skips an extra bridge.
 * - Excludes: run, handstand, legstand, backflip_double, jump, jump_high.
 *   (legstand_timed / handstand_timed allowed: policy recovers after hold_s.)
 * - Primary input: one JSON line per skill (or a sequence JSON).
 * - Demo flow: human/Cursor emits terminal commands → append to command_file.
 */

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "nav_sensors.hpp"
#include "user_controller.hpp"

namespace unitree::common
{

enum class AgentPhase
{
    IdleStand = 0,     // official stand, waiting for commands
    BridgeStand = 1,   // official stand between skills / before start
    ArmSkill = 2,      // bridge done; next GetInput resets child then runs
    Running = 3
};

enum class SkillKind
{
    Locomotion = 0, // inject forward stick for dx/vx then settle
    Run = 1,        // run_250: stick above deadzone
    Timed = 2,      // turn: let auto_cmd run for duration
    Oneshot = 3,    // jump/hop/backflip/spring_jump: fixed duration
    Nav = 4         // lidar + A*; body dx/dy or world gx/gy, auto-start
};

struct AgentSkillSpec
{
    std::string name;
    std::string config_file;
    SkillKind kind = SkillKind::Locomotion;
    float duration_s = 0.0f;
};

struct AgentCommand
{
    std::string id;
    std::string skill; // "walk" aliases to default_walk_skill
    float dx = 1.0f;
    float vx = 0.4f;
    float vy = 0.0f;
    float wz = 0.0f;
    float dy = 0.0f;          // nav body-frame lateral goal (yaml default_goal_body[1])
    float gx = 0.0f;          // nav world-frame goal x
    float gy = 0.0f;          // nav world-frame goal y
    float duration_s = -1.0f; // <0 → use skill default / derive from dx
    float pitch = 0.0f;       // wtw pitch_target, rad; only if has_pitch
    float nod_period_s = 1.2f;
    int nod_count = 2;
    float yaw_target_deg = 0.0f; // wtw: signed relative yaw target (left+, right-); closed-loop stop
    bool has_yaw_target = false;
    bool has_dx = false;
    bool has_vx = false;
    bool has_vy = false;
    bool has_wz = false;
    bool has_dy = false;
    bool has_gx = false;
    bool has_gy = false;
    bool has_pitch = false;
    bool nod = false;
    bool from_stub = false;
};

inline std::string trim_copy(const std::string &s)
{
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])))
        ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
        --e;
    return s.substr(b, e - b);
}

inline bool extract_json_string(const std::string &line, const std::string &key, std::string &out)
{
    const std::string pat = "\"" + key + "\"";
    auto k = line.find(pat);
    if (k == std::string::npos)
        return false;
    auto colon = line.find(':', k + pat.size());
    if (colon == std::string::npos)
        return false;
    auto q1 = line.find('"', colon + 1);
    if (q1 == std::string::npos)
        return false;
    auto q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos)
        return false;
    out = line.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

inline bool extract_json_number(const std::string &line, const std::string &key, float &out)
{
    const std::string pat = "\"" + key + "\"";
    auto k = line.find(pat);
    if (k == std::string::npos)
        return false;
    auto colon = line.find(':', k + pat.size());
    if (colon == std::string::npos)
        return false;
    size_t i = colon + 1;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
        ++i;
    try
    {
        size_t consumed = 0;
        out = std::stof(line.substr(i), &consumed);
        return consumed > 0;
    }
    catch (...)
    {
        return false;
    }
}

inline bool extract_json_bool(const std::string &line, const std::string &key, bool &out)
{
    const std::string pat = "\"" + key + "\"";
    auto k = line.find(pat);
    if (k == std::string::npos)
        return false;
    auto colon = line.find(':', k + pat.size());
    if (colon == std::string::npos)
        return false;
    size_t i = colon + 1;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
        ++i;
    if (i >= line.size())
        return false;
    if (line[i] == 't' || line[i] == 'T' || line[i] == '1')
    {
        out = true;
        return true;
    }
    if (line[i] == 'f' || line[i] == 'F' || line[i] == '0')
    {
        out = false;
        return true;
    }
    return false;
}

inline float stick_from_vel(float v)
{
    if (v > 0.0f)
        return std::min(1.0f, std::max(0.15f, v));
    if (v < 0.0f)
        return std::max(-1.0f, std::min(-0.15f, v));
    return 0.0f;
}

inline int vel_sign(float v)
{
    if (v > 0.05f)
        return 1;
    if (v < -0.05f)
        return -1;
    return 0;
}

inline float wrap_pi_f(float a)
{
    constexpr float pi = 3.14159265358979323846f;
    while (a > pi)
        a -= 2.0f * pi;
    while (a < -pi)
        a += 2.0f * pi;
    return a;
}

// IMU quaternion is wxyz (Unitree DDS). Yaw positive = CCW = turning left.
inline float yaw_from_quat_wxyz(float w, float x, float y, float z)
{
    return std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
}

class AgentController : public BasicUserController
{
public:
    explicit AgentController(const std::string &cfg_file) : config_file_name(cfg_file)
    {
        stand_pos.fill(0.0f);
        sit_pos.fill(0.0f);
        jpos_des.fill(0.0f);
        start_pos.fill(0.0f);
    }

    ~AgentController()
    {
        stop_watcher_ = true;
        if (watcher_.joinable())
            watcher_.join();
        for (auto &kv : skills_)
        {
            delete kv.second;
            kv.second = nullptr;
        }
    }

    void loadParam() override
    {
        YAML::Node root = YAML::LoadFile(config_file_name);
        dt = root["dt"].as<float>(0.02f);
        stand_kp = root["stand_kp"].as<float>(60.0f);
        stand_kd = root["stand_kd"].as<float>(5.0f);
        ctrl_kp = stand_kp;
        ctrl_kd = stand_kd;
        bridge_stand_s_ = root["bridge_stand_s"].as<float>(0.6f);
        settle_s_ = root["settle_s"].as<float>(0.8f);
        chained_settle_s_ = root["chained_settle_s"].as<float>(0.25f);
        run_settle_s_ = root["run_settle_s"].as<float>(2.5f);
        recovery_bridge_s_.clear();
        if (root["recovery_bridge_s"])
        {
            for (auto it = root["recovery_bridge_s"].begin(); it != root["recovery_bridge_s"].end(); ++it)
                recovery_bridge_s_[it->first.as<std::string>()] = it->second.as<float>(0.0f);
        }
        else if (root["recovery_bridge_skills"])
        {
            for (const auto &n : root["recovery_bridge_skills"])
            {
                const std::string name = n.as<std::string>();
                recovery_bridge_s_[name] = (name == "hop") ? 1.0f : bridge_stand_s_;
            }
        }
        if (recovery_bridge_s_.empty())
        {
            recovery_bridge_s_["run_250"] = 0.6f;
            recovery_bridge_s_["spring_jump"] = 0.6f;
            recovery_bridge_s_["hop"] = 1.0f;
        }
        default_walk_skill_ = root["default_walk_skill"].as<std::string>("trot");
        default_dx_ = root["default_dx"].as<float>(1.0f);
        default_vx_ = root["default_vx"].as<float>(0.4f);
        enable_hotkey_ = root["enable_hotkey_enqueue"].as<bool>(false);
        plain_text_poll_ = root["plain_text_poll"].as<bool>(false);
        command_file_ = root["command_file"].as<std::string>("/tmp/go2_agent_cmd.jsonl");
        result_file_ = root["result_file"].as<std::string>("/tmp/go2_agent_result.jsonl");
        vision_bridge_ = root["vision_bridge"].as<bool>(false);
        lidar_bridge_file_ =
            root["lidar_bridge_file"].as<std::string>("/tmp/go2_lidar_bridge.json");
        if (root["lidar_range"])
            sensors_.lidar_range = root["lidar_range"].as<float>();
        if (root["robot_clear"])
            robot_clear_ = root["robot_clear"].as<float>();
        if (vision_bridge_)
        {
            sensors_.start();
            std::cout << "[agent] vision_bridge ON → " << lidar_bridge_file_
                      << " (pose + utlidar hits for find-and-go)" << std::endl;
        }

        poll_order_.clear();
        if (root["poll_order"])
        {
            for (const auto &n : root["poll_order"])
                poll_order_.push_back(n.as<std::string>());
        }
        if (poll_order_.empty())
        {
            poll_order_ = {"walk", "wtw", "trot", "walk_jump",
                           "turn", "spring_jump", "run_250", "hop"};
        }
        poll_index_ = 0;

        auto sp = root["stand_pos"];
        auto sip = root["sit_pos"];
        for (int i = 0; i < 12; ++i)
        {
            stand_pos.at(i) = sp[i].as<float>();
            sit_pos.at(i) = sip[i].as<float>();
        }

        fs::path param_dir = fs::path(config_file_name).parent_path();
        YAML::Node skills_node = root["skills"];
        for (auto it = skills_node.begin(); it != skills_node.end(); ++it)
        {
            AgentSkillSpec spec;
            spec.name = it->first.as<std::string>();
            spec.config_file = (param_dir / it->second["config"].as<std::string>()).string();
            const std::string kind = it->second["kind"].as<std::string>("locomotion");
            if (kind == "run")
                spec.kind = SkillKind::Run;
            else if (kind == "timed")
                spec.kind = SkillKind::Timed;
            else if (kind == "oneshot")
                spec.kind = SkillKind::Oneshot;
            else if (kind == "nav")
                spec.kind = SkillKind::Nav;
            else
                spec.kind = SkillKind::Locomotion;
            spec.duration_s = it->second["duration_s"].as<float>(0.0f);
            specs_[spec.name] = spec;
            skills_[spec.name] = make_controller(spec.name, spec.config_file);
            if (!skills_[spec.name])
            {
                std::cerr << "[agent] failed to create skill: " << spec.name << std::endl;
                continue;
            }
            skills_[spec.name]->is_real_robot = is_real_robot;
            skills_[spec.name]->loadParam();
            std::cout << "[agent] registered skill '" << spec.name
                      << "' kind=" << kind
                      << " cfg=" << spec.config_file << std::endl;
        }

        if (skills_.find(default_walk_skill_) == skills_.end())
        {
            std::cerr << "[agent] default_walk_skill '" << default_walk_skill_
                      << "' missing; falling back to first registered" << std::endl;
            if (!skills_.empty())
                default_walk_skill_ = skills_.begin()->first;
        }

        // Alias: walk → default locomotion backend
        if (specs_.count(default_walk_skill_))
        {
            AgentSkillSpec walk = specs_[default_walk_skill_];
            walk.name = "walk";
            specs_["walk"] = walk;
        }

        std::cout << "[agent] command_file=" << command_file_
                  << "  settle_s=" << settle_s_
                  << "  chained_settle_s=" << chained_settle_s_
                  << "  run_settle_s=" << run_settle_s_
                  << "  input=JSON skill lines (demo via terminal)"
                  << std::endl;
        std::cout << "[agent] recovery bridge:";
        bool rec_first = true;
        for (const auto &kv : recovery_bridge_s_)
        {
            std::cout << (rec_first ? " " : ", ") << kv.first << "=" << kv.second << "s";
            rec_first = false;
        }
        std::cout << std::endl;
        std::cout << "[agent] skills:";
        bool first = true;
        for (const auto &kv : specs_)
        {
            if (kv.first == "walk")
                continue;
            std::cout << (first ? " " : ", ") << kv.first;
            first = false;
        }
        std::cout << " (+ walk→" << default_walk_skill_ << ")" << std::endl;
        std::cout << "[agent] weight switch holds OFFICIAL stand 1 tick (kp="
                  << stand_kp << " kd=" << stand_kd << "), not wtw" << std::endl;
        if (plain_text_poll_)
        {
            std::cout << "[agent] plain_text_poll=ON fallback order:";
            for (size_t i = 0; i < poll_order_.size(); ++i)
                std::cout << (i == 0 ? " " : ", ") << poll_order_[i];
            std::cout << std::endl;
        }
    }

    void loadPolicy() override
    {
        for (auto &kv : skills_)
        {
            if (kv.second)
                kv.second->loadPolicy();
        }
        warmup_all_policies();
        // Truncate / create command file so we only read new lines this session
        {
            std::ofstream trunc(command_file_, std::ios::trunc);
        }
        cmd_file_offset_ = 0;
        stop_watcher_ = false;
        watcher_ = std::thread([this]() { watch_commands(); });
        std::cout << "[agent] watching " << command_file_
                  << " — send JSON via: bash scripts/send_agent_cmd.sh '{...}'"
                  << std::endl;
        if (enable_hotkey_)
        {
            std::cout << "[agent] hotkey G (no Q) = poll next (debug only)" << std::endl;
        }
    }

    void reset(BasicRobotInterface &robot_interface, Gamepad &gamepad) override
    {
        (void)gamepad;
        active_ = nullptr;
        active_name_.clear();
        phase_ = AgentPhase::IdleStand;
        phase_steps_ = 0;
        run_steps_ = 0;
        settle_steps_left_ = 0;
        stick_ly_ = 0.0f;
        stick_lx_ = 0.0f;
        stick_rx_ = 0.0f;
        yaw_track_id_.clear();
        yaw_accum_ = 0.0f;
        yaw_target_rad_ = 0.0f;
        x_track_id_.clear();
        x_acc_lp_ = 0.0f;
        x_vel_ = 0.0f;
        x_accum_ = 0.0f;
        current_cmd_ = AgentCommand{};
        has_current_ = false;
        pending_start_ = false;
        same_skill_rearm_ = false;
        apply_official_stand();
        jpos_des = stand_pos;
        // Warm children once with current pose context
        Gamepad empty;
        for (auto &kv : skills_)
        {
            if (kv.second)
                kv.second->reset(robot_interface, empty);
        }
        warmup_all_policies();
        std::cout << "[agent] CTRL reset → official IdleStand; send commands to "
                  << command_file_ << std::endl;
        write_result("ready", "idle", "ok", "entered CTRL official stand");
    }

    void GetInput(BasicRobotInterface &robot_interface, Gamepad &gamepad) override
    {
        // Hotkey enqueue (G = X), never while L1 held
        if (enable_hotkey_ && gamepad.X.on_press && !gamepad.L1.pressed)
        {
            AgentCommand c = next_poll_command("hotkey_G");
            enqueue(c);
            std::cout << "[agent] hotkey G → poll skill=" << c.skill << std::endl;
        }

        maybe_start_next();

        if (phase_ == AgentPhase::IdleStand || phase_ == AgentPhase::BridgeStand)
        {
            apply_official_stand();
            return;
        }

        // Reset the next policy on official stand this tick; Calculate holds
        // stand_pos with kp=60, then promotes to Running. Avoids swapping
        // weights while the previous gait is still commanding joints.
        if (phase_ == AgentPhase::ArmSkill)
        {
            if (!active_ && !arm_skill(robot_interface))
                return;
            apply_official_stand();
            return;
        }

        if (!active_)
        {
            apply_official_stand();
            phase_ = AgentPhase::IdleStand;
            return;
        }

        if (same_skill_rearm_)
        {
            same_skill_rearm_ = false;
            Gamepad empty;
            active_->reset(robot_interface, empty);
            auto sit = specs_.find(active_name_);
            if (sit != specs_.end())
                prepare_injection(sit->second);
            apply_wtw_pitch_this_tick();
            std::cout << "[agent] same-skill rearm (no weight switch) skill="
                      << active_name_ << std::endl;
        }

        Gamepad syn;
        syn.smooth = 1.0f; // no lag on injected sticks
        syn.dead_zone = 0.0f;
        syn.ly = stick_ly_;
        syn.lx = stick_lx_;
        syn.rx = stick_rx_;
        // Keep all buttons false → no A replay, no gait switch, no nav
        apply_wtw_pitch_this_tick();
        update_yaw_tracking(robot_interface);
        update_x_tracking(robot_interface);
        active_->GetInput(robot_interface, syn);
    }

    void DummyCalculate() override
    {
        if (active_)
        {
            active_->DummyCalculate();
            return;
        }
        if (pending_start_ && has_current_)
        {
            const std::string name = resolve_skill_name(current_cmd_);
            auto it = skills_.find(name);
            if (it != skills_.end() && it->second)
            {
                it->second->DummyCalculate();
                return;
            }
        }
        if (!skills_.empty() && skills_.begin()->second)
            skills_.begin()->second->DummyCalculate();
    }

    void Calculate() override
    {
        ++phase_steps_;
        maybe_write_lidar_bridge();

        if (phase_ == AgentPhase::IdleStand)
        {
            apply_official_stand();
            jpos_des = stand_pos;
            return;
        }

        if (phase_ == AgentPhase::ArmSkill)
        {
            apply_official_stand();
            jpos_des = stand_pos;
            if (active_)
            {
                phase_ = AgentPhase::Running;
                phase_steps_ = 0;
                std::cout << "[agent] ArmSkill stand tick → Running skill="
                          << active_name_ << std::endl;
            }
            return;
        }

        if (phase_ == AgentPhase::BridgeStand)
        {
            apply_official_stand();
            jpos_des = stand_pos;
            const int need = std::max(1, static_cast<int>(pending_bridge_s_ / std::max(dt, 1e-6f) + 0.5f));
            if (phase_steps_ >= need)
            {
                if (pending_start_)
                {
                    pending_start_ = false;
                    phase_ = AgentPhase::ArmSkill;
                    phase_steps_ = 0;
                    std::cout << "[agent] bridge done → ArmSkill (reset weight on stand)"
                              << std::endl;
                }
                else
                {
                    phase_ = AgentPhase::IdleStand;
                    phase_steps_ = 0;
                    std::cout << "[agent] bridge done → IdleStand" << std::endl;
                }
            }
            return;
        }

        // Running
        if (!active_)
        {
            finish_current(false, "no active skill");
            return;
        }

        active_->Calculate();
        pull_from_child();
        ++run_steps_;
        update_running_progress();
    }

    std::vector<float> GetLog() override
    {
        if (active_)
            return active_->GetLog();
        return {0.f, 0.f, 0.f, static_cast<float>(phase_)};
    }

private:
    static BasicUserController *make_controller(const std::string &name, const std::string &cfg)
    {
        if (name == "wtw")
            return new WTWController(cfg);
        if (name == "ts")
            return new TSController(cfg);
        if (name == "simple_rl")
            return new SimpleRLController(cfg);
        if (name == "trot")
            return new TrotController(cfg);
        if (name == "walk_jump")
            return new WalkJumpController(cfg);
        if (name == "turn")
            return new TurnController(cfg);
        if (name == "backflip")
            return new BackflipController(cfg);
        if (name == "spring_jump")
            return new SpringJumpController(cfg);
        if (name == "run_250")
            return new Run250Controller(cfg);
        if (name == "hop")
            return new HopController(cfg);
        if (name == "legstand_timed")
            return new LegstandTimedController(cfg);
        // if (name == "handstand_timed")
        //     return new HandstandTimedController(cfg); // not implemented
        if (name == "nav")
            return new NavController(cfg);
        if (name == "jump")
            return new JumpController(cfg);
        if (name == "jump_high")
            return new JumpHighController(cfg);
        return nullptr;
    }

    void apply_official_stand()
    {
        ctrl_kp = stand_kp;
        ctrl_kd = stand_kd;
        per_joint_pd = false;
        smooth_jpos = false;
    }

    bool needs_recovery_bridge(const std::string &skill) const
    {
        return recovery_bridge_duration(skill) > 1.0e-4f;
    }

    float recovery_bridge_duration(const std::string &skill) const
    {
        std::string key = skill;
        if (key == "walk")
            key = default_walk_skill_;
        auto it = recovery_bridge_s_.find(key);
        if (it == recovery_bridge_s_.end())
            return 0.0f;
        return it->second;
    }

    bool keep_full_settle(SkillKind current_kind, const std::string &current_name)
    {
        (void)current_name;
        // Only run_250 needs the long policy decel. Walking brakes in a few
        // steps; forcing settle_s before run_250 just looks like a stall.
        return current_kind == SkillKind::Run;
    }

    bool peek_next_resolved(std::string &out)
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (queue_.empty())
            return false;
        out = resolve_skill_name(queue_.front());
        return true;
    }

    bool try_continue_same_skill(const std::string &finished_name, bool need_rearm)
    {
        std::string next_name;
        if (!peek_next_resolved(next_name) || next_name != finished_name)
            return false;

        AgentCommand next;
        {
            std::lock_guard<std::mutex> lock(queue_mu_);
            if (queue_.empty())
                return false;
            next = queue_.front();
            // Forward then reverse (same skill) must settle first. Otherwise
            // IMU |x_accum| from braking is counted as the reverse distance.
            if (locomotion_direction_reversed(current_cmd_, next))
                return false;
            queue_.pop_front();
        }

        const std::string done_id = has_current_ ? current_cmd_.id : "";
        write_result(done_id, finished_name, "succeeded", "same-skill continue");
        current_cmd_ = next;
        has_current_ = true;
        pending_start_ = false;
        same_skill_rearm_ = need_rearm;
        run_steps_ = 0;
        moving_ = true;
        x_track_id_.clear();
        x_acc_lp_ = 0.0f;
        x_vel_ = 0.0f;
        x_accum_ = 0.0f;
        if (!need_rearm)
        {
            auto sit = specs_.find(finished_name);
            if (sit != specs_.end())
                prepare_injection(sit->second);
        }
        write_result(current_cmd_.id, finished_name, "running", "same-skill continue");
        std::cout << "[agent] same skill continue " << finished_name
                  << " id=" << current_cmd_.id
                  << (need_rearm ? " (rearm next tick, keep weights)" : " (keep weights, new cmd)")
                  << std::endl;
        return true;
    }

    void warmup_pending_skill()
    {
        if (!has_current_)
            return;
        const std::string next_name = resolve_skill_name(current_cmd_);
        auto it = skills_.find(next_name);
        if (it != skills_.end() && it->second)
            it->second->DummyCalculate();
    }

    void warmup_all_policies()
    {
        int n = 0;
        for (auto &kv : skills_)
        {
            if (!kv.second)
                continue;
            // TorchScript first forwards are the slow ones; do them here, not between skills.
            for (int i = 0; i < 3; ++i)
                kv.second->DummyCalculate();
            ++n;
        }
        std::cout << "[agent] warmed " << n << " skill policies (dummy forward)" << std::endl;
    }

    bool queue_nonempty()
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        return !queue_.empty();
    }

    void pull_from_child()
    {
        jpos_des = active_->jpos_des;
        ctrl_kp = active_->ctrl_kp;
        ctrl_kd = active_->ctrl_kd;
        per_joint_pd = active_->per_joint_pd;
        kp_joint = active_->kp_joint;
        kd_joint = active_->kd_joint;
        smooth_jpos = active_->smooth_jpos;
        smooth_du = active_->smooth_du;
    }

    AgentCommand next_poll_command(const std::string &id_prefix)
    {
        AgentCommand c;
        c.id = id_prefix + "_" + std::to_string(stub_counter_++);
        c.from_stub = true;
        if (poll_order_.empty())
        {
            c.skill = "walk";
            c.dx = default_dx_;
            c.vx = default_vx_;
            return c;
        }
        const std::string name = poll_order_[poll_index_ % poll_order_.size()];
        poll_index_ = (poll_index_ + 1) % poll_order_.size();
        c.skill = name;
        fill_default_params(c);
        return c;
    }

    void fill_default_params(AgentCommand &c)
    {
        const std::string resolved = (c.skill == "walk") ? default_walk_skill_ : c.skill;
        auto it = specs_.find(resolved);
        SkillKind kind = SkillKind::Locomotion;
        float dur = -1.0f;
        if (it != specs_.end())
        {
            kind = it->second.kind;
            dur = it->second.duration_s;
        }

        switch (kind)
        {
        case SkillKind::Locomotion:
            c.dx = default_dx_;
            c.vx = default_vx_;
            c.duration_s = -1.0f;
            break;
        case SkillKind::Run:
            c.dx = default_dx_;
            c.vx = 1.2f;
            c.duration_s = -1.0f;
            break;
        case SkillKind::Timed:
            c.dx = 0.0f;
            c.vx = 0.0f;
            c.duration_s = (dur > 0.0f) ? dur : 6.0f;
            break;
        case SkillKind::Oneshot:
            c.dx = 0.0f;
            c.vx = 0.0f;
            c.duration_s = -1.0f; // use yaml duration_s
            break;
        case SkillKind::Nav:
            c.dx = 2.5f;
            c.dy = 0.0f;
            c.vx = 0.0f;
            c.duration_s = -1.0f;
            break;
        }
    }

    void enqueue(const AgentCommand &c)
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        queue_.push_back(c);
    }

    static std::string json_escape(const std::string &s)
    {
        std::string o;
        o.reserve(s.size());
        for (char c : s)
        {
            switch (c)
            {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            default:
                o += c;
                break;
            }
        }
        return o;
    }

    static std::string skill_zh(const std::string &skill)
    {
        if (skill == "walk")
            return "走路";
        if (skill == "trot")
            return "小跑";
        if (skill == "ts")
            return "扭腰";
        if (skill == "wtw")
            return "行走";
        if (skill == "simple_rl")
            return "基础行走";
        if (skill == "walk_jump")
            return "跳走";
        if (skill == "run_250")
            return "奔跑";
        if (skill == "turn")
            return "转圈";
        if (skill == "backflip")
            return "后空翻";
        if (skill == "spring_jump")
            return "弹簧跳";
        if (skill == "hop")
            return "连续小跳";
        if (skill == "legstand_timed")
            return "前腿倒立";
        if (skill == "handstand_timed")
            return "后腿倒立";
        if (skill == "nav")
            return "导航";
        if (skill == "idle" || skill == "(none)" || skill.empty())
            return "";
        return skill;
    }

    static std::string speak_phrase(const std::string &skill, const std::string &status)
    {
        const std::string name = skill_zh(skill);
        if (status == "ok" || skill == "idle")
            return "已就绪，等待指令";
        if (status == "running")
            return name.empty() ? "开始执行" : "开始" + name;
        if (status == "succeeded")
            return name.empty() ? "动作完成" : name + "完成";
        if (status == "failed")
            return name.empty() ? "动作失败" : name + "失败";
        if (status == "rejected")
            return "无法执行该动作";
        return "";
    }

    void write_result(const std::string &id, const std::string &skill,
                      const std::string &status, const std::string &msg)
    {
        std::ofstream out(result_file_, std::ios::app);
        if (!out)
            return;
        const std::string speak = speak_phrase(skill, status);
        out << "{\"id\":\"" << json_escape(id)
            << "\",\"skill\":\"" << json_escape(skill)
            << "\",\"status\":\"" << json_escape(status)
            << "\",\"msg\":\"" << json_escape(msg)
            << "\",\"speak\":\"" << json_escape(speak) << "\"}\n";
    }

    void watch_commands()
    {
        while (!stop_watcher_)
        {
            {
                std::ifstream in(command_file_);
                if (in)
                {
                    in.seekg(0, std::ios::end);
                    auto end = in.tellg();
                    if (end >= 0 && static_cast<std::streamoff>(end) > cmd_file_offset_)
                    {
                        in.seekg(cmd_file_offset_);
                        std::string line;
                        while (std::getline(in, line))
                        {
                            handle_command_line(line);
                        }
                        cmd_file_offset_ = in.tellg() >= 0 ? static_cast<std::streamoff>(in.tellg())
                                                           : static_cast<std::streamoff>(end);
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void handle_command_line(const std::string &raw)
    {
        std::string line = trim_copy(raw);
        if (line.empty() || line[0] == '#')
            return;

        // Sequence JSON: {"mode":"sequence","steps":[{...},{...}]}
        if (line.find("\"steps\"") != std::string::npos)
        {
            const int n = enqueue_sequence(line);
            if (n > 0)
            {
                std::cout << "[agent] queued sequence steps=" << n << std::endl;
                return;
            }
            std::cout << "[agent] sequence parse failed: " << line << std::endl;
            return;
        }

        // Primary: explicit skill JSON (or bare skill name)
        AgentCommand c;
        if (parse_command(line, c))
        {
            // If JSON omitted params, fill kind-aware defaults
            if (c.duration_s < 0.0f && c.dx == default_dx_ && c.vx == default_vx_)
            {
                // still apply defaults for oneshot/timed/run when only skill given
            }
            fill_default_params_if_needed(c);
            enqueue(c);
            log_queued(c, line);
            return;
        }

        if (plain_text_poll_)
        {
            c = next_poll_command("text");
            enqueue(c);
            std::cout << "[agent] plain text → poll skill=" << c.skill
                      << "  raw=\"" << line << "\"" << std::endl;
            return;
        }

        std::cout << "[agent] ignore (need JSON skill). example: "
                  << "{\"skill\":\"run_250\",\"duration_s\":1.0,\"vx\":1.2}"
                  << "  raw=\"" << line << "\"" << std::endl;
    }

    void log_queued(const AgentCommand &c, const std::string &raw)
    {
        std::cout << "[agent] queued skill=" << c.skill << " id=" << c.id;
        const std::string key = resolve_skill_name(c);
        auto it = specs_.find(key);
        SkillKind kind = SkillKind::Locomotion;
        if (it != specs_.end())
            kind = it->second.kind;
        if (kind == SkillKind::Locomotion || kind == SkillKind::Run)
            std::cout << " dx=" << c.dx << " vx=" << c.vx
                      << " vy=" << c.vy << " wz=" << c.wz;
        if (kind == SkillKind::Nav)
        {
            if (c.has_gx && c.has_gy)
                std::cout << " gx=" << c.gx << " gy=" << c.gy;
            else
                std::cout << " dx=" << c.dx << " dy=" << c.dy;
            if (c.has_vx)
                std::cout << " nav_speed=" << c.vx;
        }
        if (c.has_pitch)
            std::cout << " pitch=" << c.pitch;
        if (c.nod)
            std::cout << " nod period=" << c.nod_period_s << " count=" << c.nod_count;
        if (c.duration_s > 0.0f)
            std::cout << " duration_s=" << c.duration_s;
        std::cout << "  from=\"" << raw << "\"" << std::endl;
    }

    int enqueue_sequence(const std::string &line)
    {
        size_t pos = 0;
        int n = 0;
        while (true)
        {
            auto k = line.find("\"skill\"", pos);
            if (k == std::string::npos)
                break;
            auto brace = line.rfind('{', k);
            auto end = line.find('}', k);
            if (brace == std::string::npos || end == std::string::npos)
                break;
            std::string chunk = line.substr(brace, end - brace + 1);
            AgentCommand c;
            if (parse_command(chunk, c))
            {
                fill_default_params_if_needed(c);
                enqueue(c);
                log_queued(c, chunk);
                ++n;
            }
            pos = end + 1;
        }
        return n;
    }

    void fill_default_params_if_needed(AgentCommand &c)
    {
        // Always run fill_default_params for oneshot/timed to clear unused dx;
        // for locomotion/run keep explicit dx/vx/duration if user set them.
        const std::string resolved = resolve_skill_name(c);
        auto it = specs_.find(resolved);
        if (it == specs_.end())
            return;
        const SkillKind kind = it->second.kind;
        if (kind == SkillKind::Oneshot)
        {
            c.dx = 0.0f;
            c.vx = 0.0f;
            if (c.duration_s < 0.0f)
                c.duration_s = -1.0f; // yaml default
        }
        else if (kind == SkillKind::Timed)
        {
            c.dx = 0.0f;
            c.vx = 0.0f;
            if (c.duration_s < 0.0f)
                c.duration_s = (it->second.duration_s > 0.0f) ? it->second.duration_s : 6.0f;
        }
        else if (kind == SkillKind::Run)
        {
            if (c.vx <= 0.0f)
                c.vx = 1.2f;
            if (c.dx <= 0.0f && c.duration_s < 0.0f)
                c.dx = default_dx_;
        }
        else if (kind == SkillKind::Nav)
        {
            if (!c.has_gx || !c.has_gy)
            {
                if (!c.has_dx)
                    c.dx = 2.5f;
                if (!c.has_dy)
                    c.dy = 0.0f;
            }
            if (!c.has_vx)
                c.vx = 0.0f;
        }
        else // locomotion
        {
            const bool wtw_pose = (resolved == "wtw") && (c.has_pitch || c.nod);
            const bool lateral_only = c.has_vy || c.has_wz;
            if (!c.has_vx)
            {
                if (lateral_only || wtw_pose)
                    c.vx = 0.0f;
                else
                    c.vx = default_vx_;
            }
            if (!c.has_dx)
            {
                if (std::fabs(c.vx) <= 1.0e-4f)
                    c.dx = 0.0f;
                else if (c.duration_s < 0.0f)
                    c.dx = default_dx_;
            }
            if (c.duration_s < 0.0f)
            {
                if (wtw_pose && !c.has_vx && !lateral_only)
                {
                    if (c.nod)
                    {
                        const int n = (c.nod_count > 0) ? c.nod_count : 2;
                        const float p = (c.nod_period_s > 0.05f) ? c.nod_period_s : 1.2f;
                        c.duration_s = static_cast<float>(n) * p;
                    }
                    else
                        c.duration_s = 2.0f;
                }
                else if (std::fabs(c.vx) <= 1.0e-4f && lateral_only && !c.has_yaw_target)
                {
                    c.duration_s = 2.0f;
                }
            }
        }
    }

    // debug fallback
    void parse_sequence_or_stub(const std::string &line)
    {
        if (enqueue_sequence(line) == 0 && plain_text_poll_)
            enqueue(next_poll_command("stub_seq"));
    }

    bool parse_command(const std::string &line, AgentCommand &c)
    {
        c = AgentCommand{};
        c.dx = default_dx_;
        c.vx = default_vx_;
        if (!extract_json_string(line, "skill", c.skill) &&
            !extract_json_string(line, "name", c.skill))
        {
            // plain: walk / trot / jump
            if (line.find('{') == std::string::npos)
            {
                c.skill = line;
                // strip trailing junk
                auto sp = c.skill.find_first_of(" \t");
                if (sp != std::string::npos)
                    c.skill = c.skill.substr(0, sp);
            }
            else
                return false;
        }
        extract_json_string(line, "id", c.id);
        if (c.id.empty())
            c.id = "cmd_" + std::to_string(stub_counter_++);
        c.has_dx = extract_json_number(line, "dx", c.dx);
        c.has_vx = extract_json_number(line, "vx", c.vx);
        c.has_vy = extract_json_number(line, "vy", c.vy);
        c.has_wz = extract_json_number(line, "wz", c.wz);
        if (c.has_dx && c.dx < 0.0f)
        {
            // Signed distance from the LLM: direction lives in vx, dx is meters.
            if (!c.has_vx || c.vx >= 0.0f)
            {
                c.vx = (c.has_vx && std::fabs(c.vx) > 1.0e-4f) ? -std::fabs(c.vx)
                                                               : -default_vx_;
                c.has_vx = true;
            }
            c.dx = std::fabs(c.dx);
        }
        c.has_dy = extract_json_number(line, "dy", c.dy);
        c.has_gx = extract_json_number(line, "gx", c.gx);
        if (!c.has_gx)
            c.has_gx = extract_json_number(line, "goal_x", c.gx);
        c.has_gy = extract_json_number(line, "gy", c.gy);
        if (!c.has_gy)
            c.has_gy = extract_json_number(line, "goal_y", c.gy);
        if (!c.has_wz)
            c.has_wz = extract_json_number(line, "yaw", c.wz);
        if (!c.has_dx)
            c.dx = default_dx_;
        if (!c.has_vx)
            c.vx = default_vx_;
        float dur = -1.0f;
        if (extract_json_number(line, "duration_s", dur) ||
            extract_json_number(line, "duration", dur))
            c.duration_s = dur;
        float pitch = 0.0f;
        if (extract_json_number(line, "pitch", pitch) ||
            extract_json_number(line, "pitch_target", pitch))
        {
            c.pitch = pitch;
            c.has_pitch = true;
        }
        bool nod_flag = false;
        if (extract_json_bool(line, "nod", nod_flag))
            c.nod = nod_flag;
        float ncount = 0.0f;
        if (extract_json_number(line, "nod_count", ncount) && ncount > 0.5f)
        {
            c.nod_count = static_cast<int>(ncount + 0.5f);
            c.nod = true;
        }
        float nper = 0.0f;
        if (extract_json_number(line, "nod_period_s", nper) && nper > 0.05f)
            c.nod_period_s = nper;
        float yaw_deg = 0.0f;
        if (extract_json_number(line, "yaw_deg", yaw_deg) ||
            extract_json_number(line, "angle_deg", yaw_deg))
        {
            c.yaw_target_deg = yaw_deg;
            c.has_yaw_target = std::fabs(yaw_deg) > 0.5f;
        }

        // resolve walk alias
        std::string key = c.skill;
        if (key == "walk")
            key = default_walk_skill_;
        if (key == "run")
        {
            std::cout << "[agent] refuse skill 'run' (use run_250)" << std::endl;
            return false;
        }
        if (key == "jump" || key == "jump_high")
        {
            std::cout << "[agent] refuse skill '" << key
                      << "' (disabled; use hop or walk_jump)" << std::endl;
            return false;
        }
        if (key == "handstand" || key == "legstand" || key == "backflip_double")
        {
            std::cout << "[agent] refuse excluded skill '" << key << "'" << std::endl;
            return false;
        }
        if (specs_.find(c.skill == "walk" ? default_walk_skill_ : c.skill) == specs_.end() &&
            specs_.find(key) == specs_.end())
        {
            return false;
        }
        if (c.skill == "walk")
        {
            // keep skill name walk; resolved at start
        }
        return true;
    }

    std::string resolve_skill_name(const AgentCommand &c) const
    {
        if (c.skill == "walk")
            return default_walk_skill_;
        return c.skill;
    }

    void maybe_start_next()
    {
        if (phase_ != AgentPhase::IdleStand)
            return;
        AgentCommand next;
        {
            std::lock_guard<std::mutex> lock(queue_mu_);
            if (queue_.empty())
                return;
            next = queue_.front();
            queue_.pop_front();
        }
        current_cmd_ = next;
        has_current_ = true;
        pending_start_ = true;
        active_ = nullptr;
        active_name_.clear();
        apply_official_stand();
        jpos_des = stand_pos;
        // IdleStand already holds official stand; recovery skills already waited
        // in BridgeStand. ArmSkill still nails stand for 1 tick while resetting.
        phase_ = AgentPhase::ArmSkill;
        phase_steps_ = 0;
        std::cout << "[agent] IdleStand → ArmSkill skill=" << next.skill
                  << " (switch on official stand, 1 tick)" << std::endl;
    }

    bool arm_skill(BasicRobotInterface &robot_interface)
    {
        if (!has_current_)
        {
            phase_ = AgentPhase::IdleStand;
            apply_official_stand();
            return false;
        }
        const std::string name = resolve_skill_name(current_cmd_);
        auto it = skills_.find(name);
        if (it == skills_.end() || !it->second)
        {
            finish_current(false, "unknown skill " + name);
            return false;
        }
        active_ = it->second;
        active_name_ = name;
        Gamepad empty;
        active_->reset(robot_interface, empty);
        prepare_injection(specs_[name]);
        run_steps_ = 0;
        apply_wtw_pitch_this_tick();
        pending_start_ = false;
        // Stay in ArmSkill: GetInput/Calculate hold official stand this tick,
        // then Calculate promotes to Running. Do not run the new policy yet.
        std::cout << "[agent] arm skill=" << name
                  << " id=" << current_cmd_.id
                  << " kind_steps≈" << target_run_steps_
                  << (current_cmd_.from_stub ? " stub" : "")
                  << " (hold official stand 1 tick)" << std::endl;
        write_result(current_cmd_.id, name, "running", "started");
        return true;
    }

    void prepare_injection(const AgentSkillSpec &spec)
    {
        stick_ly_ = 0.0f;
        stick_lx_ = 0.0f;
        stick_rx_ = 0.0f;
        settle_steps_left_ = 0;
        moving_ = false;

        float duration = current_cmd_.duration_s;
        if (duration < 0.0f)
            duration = spec.duration_s;

        if (spec.name == "legstand_timed" || spec.name == "handstand_timed")
        {
            auto *timed = dynamic_cast<LegstandTimedController *>(active_);
            float hold = 10.0f;
            if (current_cmd_.duration_s > 0.0f)
                hold = current_cmd_.duration_s;
            else if (timed)
                hold = timed->defaultHoldS();
            if (timed)
            {
                timed->setHoldDuration(hold);
                duration = timed->episodeDurationS();
            }
            else
            {
                duration = 6.0f + hold + 8.0f;
            }
            stick_ly_ = 0.0f;
            moving_ = false;
            target_run_steps_ = std::max(1, static_cast<int>(duration / std::max(dt, 1e-6f) + 0.5f));
            settle_steps_left_ = 0;
            std::cout << "[agent] " << spec.name << " hold_s=" << hold
                      << " episode≈" << duration << "s" << std::endl;
            return;
        }

        switch (spec.kind)
        {
        case SkillKind::Locomotion:
        {
            const float vx = current_cmd_.vx;
            const float vy = current_cmd_.vy;
            const float wz = current_cmd_.wz;
            if (current_cmd_.duration_s > 0.0f)
                duration = current_cmd_.duration_s;
            else if (spec.name == "wtw" && current_cmd_.has_yaw_target)
            {
                // Safety timeout only; reaching yaw_deg stops the spin (IMU closed loop).
                duration = std::max(
                    3.0f, std::min(30.0f, std::fabs(current_cmd_.yaw_target_deg) / 20.0f + 4.0f));
            }
            else if (std::fabs(vx) > 0.05f && current_cmd_.dx > 0.01f)
            {
                // Closed-loop distance control stops when |x_accum| >= dx.
                // Timeout is a safety net: backward actual speed can be far
                // below |vx|, so budget a conservative min speed (0.1 m/s).
                duration = current_cmd_.dx / 0.1f;
                duration = std::max(5.0f, std::min(60.0f, duration));
            }
            else
                duration = 2.0f;
            // cmd = (ly, -lx, -rx) for wtw / trot / walk_jump
            stick_ly_ = stick_from_vel(vx);
            stick_lx_ = -stick_from_vel(vy);
            stick_rx_ = -stick_from_vel(wz);
            if (spec.name == "wtw" && vx > 0.0f)
                stick_ly_ = std::min(1.0f, std::max(0.2f, vx));
            moving_ = true;
            target_run_steps_ = std::max(1, static_cast<int>(duration / std::max(dt, 1e-6f) + 0.5f));
            settle_steps_left_ = std::max(1, static_cast<int>(settle_s_ / std::max(dt, 1e-6f) + 0.5f));
            break;
        }
        case SkillKind::Run:
        {
            float vx = std::max(0.2f, current_cmd_.vx);
            float dx = std::max(0.01f, current_cmd_.dx);
            if (current_cmd_.duration_s > 0.0f)
                duration = current_cmd_.duration_s;
            else
                duration = dx / std::max(0.5f, vx); // rough
            // run_250 deadzone 0.15; map desired speed into stick
            stick_ly_ = std::min(1.0f, 0.2f + 0.8f * std::min(1.0f, vx / 2.5f));
            moving_ = true;
            target_run_steps_ = std::max(1, static_cast<int>(duration / std::max(dt, 1e-6f) + 0.5f));
            settle_steps_left_ = std::max(
                1, static_cast<int>(run_settle_s_ / std::max(dt, 1e-6f) + 0.5f));
            break;
        }
        case SkillKind::Timed:
        case SkillKind::Oneshot:
        {
            if (duration <= 0.0f)
                duration = 3.0f;
            stick_ly_ = 0.0f;
            moving_ = false;
            target_run_steps_ = std::max(1, static_cast<int>(duration / std::max(dt, 1e-6f) + 0.5f));
            settle_steps_left_ = 0;
            break;
        }
        case SkillKind::Nav:
        {
            stick_ly_ = 0.0f;
            stick_lx_ = 0.0f;
            stick_rx_ = 0.0f;
            moving_ = false;
            auto *nav = dynamic_cast<NavController *>(active_);
            const float def_dx = nav ? nav->defaultBodyGoalX() : 2.5f;
            const float def_dy = nav ? nav->defaultBodyGoalY() : 0.0f;
            const float body_x = current_cmd_.has_dx ? current_cmd_.dx : def_dx;
            const float body_y = current_cmd_.has_dy ? current_cmd_.dy : def_dy;
            const bool has_world = current_cmd_.has_gx && current_cmd_.has_gy;
            float speed = 0.0f;
            if (current_cmd_.has_vx && current_cmd_.vx > 0.05f)
                speed = current_cmd_.vx;
            // Hard cap: nav never exceeds 0.5 even if JSON asks for more.
            constexpr float kNavSpeedCap = 0.5f;
            if (speed > kNavSpeedCap)
                speed = kNavSpeedCap;
            const float use_speed = (speed > 0.05f) ? speed : (nav ? nav->navSpeed() : 0.25f);
            if (nav)
            {
                nav->agentBegin(body_x, body_y, has_world, current_cmd_.gx, current_cmd_.gy, speed);
            }
            if (current_cmd_.duration_s > 0.0f)
                duration = current_cmd_.duration_s;
            else
            {
                const float dist = has_world ? 4.0f : std::hypot(body_x, body_y);
                duration = dist / std::max(0.2f, use_speed) * 2.5f + 8.0f;
                duration = std::max(12.0f, std::min(45.0f, duration));
            }
            target_run_steps_ = std::max(1, static_cast<int>(duration / std::max(dt, 1e-6f) + 0.5f));
            settle_steps_left_ = 0;
            std::cout << "[agent] nav timeout≈" << duration << "s"
                      << (has_world ? " world" : " body")
                      << " dx=" << body_x << " dy=" << body_y;
            if (has_world)
                std::cout << " gx=" << current_cmd_.gx << " gy=" << current_cmd_.gy;
            if (speed > 0.05f)
                std::cout << " speed=" << speed;
            std::cout << std::endl;
            break;
        }
        }
    }

    void apply_wtw_pitch_this_tick()
    {
        if (active_name_ != "wtw" || !active_)
            return;
        auto *wtw = dynamic_cast<WTWController *>(active_);
        if (!wtw)
            return;
        const float lo = wtw->pitch_target_range.at(0);
        const float hi = wtw->pitch_target_range.at(1);
        if (current_cmd_.nod)
        {
            const float period = (current_cmd_.nod_period_s > 0.05f) ? current_cmd_.nod_period_s : 1.2f;
            float amp = 0.3f;
            if (current_cmd_.has_pitch)
                amp = std::fabs(current_cmd_.pitch);
            if (amp < 0.05f)
                amp = 0.3f;
            amp = std::min(amp, std::max(std::fabs(lo), std::fabs(hi)));
            const float t = static_cast<float>(run_steps_) * std::max(dt, 1e-6f);
            const float two_pi = 6.2831853f;
            // wtw policy: positive pitch_target looks DOWN (verified on robot/sim).
            // Positive sine → first motion looks down (a nod).
            const float y = std::sin(two_pi * t / period) * amp;
            wtw->setPitchTarget(y);
        }
        else if (current_cmd_.has_pitch)
        {
            wtw->setPitchTarget(current_cmd_.pitch);
        }
    }

    // Closed-loop relative yaw for wtw spin commands ("转90度/转一圈").
    // Accumulates IMU yaw with wrap handling so >180° / 360° work too.
    void update_yaw_tracking(BasicRobotInterface &robot_interface)
    {
        if (active_name_ != "wtw" || !active_ ||
            !has_current_ || !current_cmd_.has_yaw_target)
        {
            yaw_track_id_.clear();
            return;
        }
        const float y = yaw_from_quat_wxyz(
            robot_interface.quat.at(0), robot_interface.quat.at(1),
            robot_interface.quat.at(2), robot_interface.quat.at(3));
        if (yaw_track_id_ != current_cmd_.id)
        {
            yaw_track_id_ = current_cmd_.id;
            yaw_prev_ = y;
            yaw_accum_ = 0.0f;
            constexpr float deg2rad = 3.14159265358979323846f / 180.0f;
            yaw_target_rad_ = deg2rad * std::max(-1080.0f,
                                                 std::min(1080.0f, current_cmd_.yaw_target_deg));
            std::cout << "[agent] wtw yaw track start target="
                      << current_cmd_.yaw_target_deg << "deg" << std::endl;
        }
        else
        {
            yaw_accum_ += wrap_pi_f(y - yaw_prev_);
            yaw_prev_ = y;
        }
    }

    bool wtw_yaw_reached() const
    {
        if (!has_current_ || !current_cmd_.has_yaw_target)
            return false;
        if (yaw_track_id_ != current_cmd_.id)
            return false;
        constexpr float tol = 1.0f * 3.14159265358979323846f / 180.0f;
        const float s = (yaw_target_rad_ >= 0.0f) ? 1.0f : -1.0f;
        return s * yaw_accum_ >= std::fabs(yaw_target_rad_) - tol;
    }

    // Closed-loop forward/backward distance for locomotion skills ("前进/后退N米").
    // IMU accelerometer (gravity removed via projected_gravity), double-integrated.
    // Open-loop target_run_steps_ remains as safety timeout.
    void update_x_tracking(BasicRobotInterface &robot_interface)
    {
        if (!has_current_ || current_cmd_.dx <= 0.01f || !moving_)
        {
            x_track_id_.clear();
            return;
        }
        if (x_track_id_ != current_cmd_.id)
        {
            x_track_id_ = current_cmd_.id;
            x_acc_lp_ = 0.0f;
            x_vel_ = 0.0f;
            x_accum_ = 0.0f;
            std::cout << "[agent] x track start dx=" << current_cmd_.dx
                      << "m vx=" << current_cmd_.vx << std::endl;
        }
        else
        {
            // acc = specific force (reads +g up when stationary).
            // projected_gravity = normalized gravity in body frame (points down).
            // linear body acceleration = acc + projected_gravity * g
            constexpr float g = 9.81f;
            float ax = robot_interface.acc.at(0)
                       + robot_interface.projected_gravity.at(0) * g;
            constexpr float alpha = 0.25f;
            x_acc_lp_ = x_acc_lp_ * (1.0f - alpha) + ax * alpha;
            if (std::fabs(x_acc_lp_) < 0.08f)
                x_acc_lp_ = 0.0f;
            x_vel_ += x_acc_lp_ * dt;
            x_accum_ += x_vel_ * dt;
            static int dbg_skip = 0;
            if (dbg_skip++ % 500 == 0) {
                std::cout << "[agent] imu acc=[" << robot_interface.acc.at(0) << "," << robot_interface.acc.at(1) << "," << robot_interface.acc.at(2)
                          << "] pg=[" << robot_interface.projected_gravity.at(0) << "," << robot_interface.projected_gravity.at(1) << "," << robot_interface.projected_gravity.at(2)
                          << "] ax=" << ax << " x_acc_lp=" << x_acc_lp_ << " x_vel=" << x_vel_ << " x_accum=" << x_accum_
                          << " dx=" << current_cmd_.dx << " vx=" << current_cmd_.vx << std::endl;
            }
        }
    }

    bool locomotion_x_reached() const
    {
        if (!has_current_ || current_cmd_.dx <= 0.01f)
            return false;
        if (x_track_id_ != current_cmd_.id)
            return false;
        // 防 IMU 漂移秒停：静止时 acc 偏置经二重积分会让 x_accum_ 虚假增长，
        // 狗刚起步就被判「到达」。要求至少跑 0.3s 才允许距离停止条件生效，
        // 给真实位移一个积累窗口（0.3s 内即使漂移也走不了多远）。
        if (run_steps_ * std::max(dt, 1e-6f) < 0.3f)
            return false;
        // Use fabs: IMU double-integrated x_accum_ sign may differ from vx
        // direction on real hardware (sim also has this quirk). fabs matches
        // the sim-verified behavior and stops reliably in both directions.
        return std::fabs(x_accum_) >= current_cmd_.dx;
    }

    bool locomotion_direction_reversed(const AgentCommand &a, const AgentCommand &b) const
    {
        return vel_sign(a.vx) * vel_sign(b.vx) < 0
               || vel_sign(a.vy) * vel_sign(b.vy) < 0
               || vel_sign(a.wz) * vel_sign(b.wz) < 0;
    }

    void update_running_progress()
    {
        const std::string name = active_name_;
        auto sit = specs_.find(name);
        if (sit == specs_.end())
        {
            finish_current(false, "missing spec");
            return;
        }
        const SkillKind kind = sit->second.kind;

        if (kind == SkillKind::Locomotion || kind == SkillKind::Run)
        {
            const bool yaw_done = (name == "wtw") && wtw_yaw_reached();
            const bool x_done = (kind == SkillKind::Locomotion) && locomotion_x_reached();
            if (moving_ && (run_steps_ >= target_run_steps_ || yaw_done || x_done))
            {
                if (try_continue_same_skill(name, false))
                    return;
                moving_ = false;
                stick_ly_ = 0.0f;
                stick_lx_ = 0.0f;
                stick_rx_ = 0.0f;
                run_steps_ = 0;
                // Walking uses chained_settle_s when the next skill is already
                // queued. run_250 keeps the full policy decel (~settle_s+2s).
                const bool full_settle = keep_full_settle(kind, name);
                if (queue_nonempty() && !full_settle)
                {
                    const int chained = std::max(
                        1, static_cast<int>(chained_settle_s_ / std::max(dt, 1e-6f) + 0.5f));
                    if (chained < settle_steps_left_)
                        settle_steps_left_ = chained;
                }
                const char *stop_reason =
                    x_done ? "distance reached"
                           : (yaw_done ? "yaw target reached" : "timeout");
                std::cout << "[agent] " << name << " motion done ("
                          << stop_reason
                          << ") → settle "
                          << settle_steps_left_ << " steps"
                          << (full_settle ? " (full decel)" : " (chained)")
                          << std::endl;
                if (yaw_done)
                {
                    std::cout << "[agent] wtw yaw target="
                              << current_cmd_.yaw_target_deg << "deg traveled="
                              << (yaw_accum_ * 180.0f / 3.14159265358979323846f)
                              << "deg" << std::endl;
                }
                if (x_done)
                {
                    std::cout << "[agent] " << name << " dx target="
                              << current_cmd_.dx << "m traveled="
                              << x_accum_ << "m" << std::endl;
                }
            }
            else if (!moving_)
            {
                if (try_continue_same_skill(name, false))
                    return;
                // keep sticks zero; for run_250 this triggers policy decel then stand
                if (run_steps_ >= settle_steps_left_)
                    finish_current(true, "settled");
            }
            return;
        }

        if (kind == SkillKind::Nav)
        {
            auto *nav = dynamic_cast<NavController *>(active_);
            if (nav && nav->agentArrived())
            {
                if (try_continue_same_skill(name, true))
                    return;
                finish_current(true, "arrived");
                return;
            }
            if (run_steps_ >= target_run_steps_)
            {
                if (try_continue_same_skill(name, true))
                    return;
                finish_current(true, "duration reached");
            }
            return;
        }

        // timed / oneshot
        if (run_steps_ >= target_run_steps_)
        {
            if (try_continue_same_skill(name, true))
                return;
            finish_current(true, "duration reached");
        }
    }

    void finish_current(bool ok, const std::string &msg)
    {
        const std::string id = has_current_ ? current_cmd_.id : "";
        const std::string sk = active_name_.empty() ? (has_current_ ? current_cmd_.skill : "")
                                                     : active_name_;
        std::cout << "[agent] finish skill=" << sk << " ok=" << ok << " msg=" << msg << std::endl;
        write_result(id, sk, ok ? "succeeded" : "failed", msg);
        active_ = nullptr;
        active_name_.clear();
        stick_ly_ = stick_lx_ = stick_rx_ = 0.0f;
        same_skill_rearm_ = false;

        bool chained = false;
        {
            std::lock_guard<std::mutex> lock(queue_mu_);
            if (!queue_.empty())
            {
                current_cmd_ = queue_.front();
                queue_.pop_front();
                has_current_ = true;
                pending_start_ = true;
                chained = true;
            }
            else
            {
                has_current_ = false;
                pending_start_ = false;
            }
        }

        apply_official_stand();
        jpos_des = stand_pos;
        phase_steps_ = 0;

        const bool recovery = needs_recovery_bridge(sk);
        if (recovery)
        {
            // Run / jump / hop leave the body far from stand_pos; pin official
            // stand before the next skill (or idle) takes over.
            pending_bridge_s_ = recovery_bridge_duration(sk);
            phase_ = AgentPhase::BridgeStand;
            if (chained)
            {
                warmup_pending_skill();
                std::cout << "[agent] → BridgeStand " << pending_bridge_s_
                          << "s after " << sk << " then skill=" << current_cmd_.skill
                          << std::endl;
            }
            else
            {
                std::cout << "[agent] → BridgeStand " << pending_bridge_s_
                          << "s after " << sk << " then IdleStand" << std::endl;
            }
            return;
        }

        if (chained)
        {
            phase_ = AgentPhase::ArmSkill;
            warmup_pending_skill();
            std::cout << "[agent] skip long bridge after " << sk
                      << " → ArmSkill skill=" << current_cmd_.skill
                      << " (official stand 1 tick)" << std::endl;
        }
        else
        {
            phase_ = AgentPhase::IdleStand;
            std::cout << "[agent] skip long bridge after " << sk
                      << " → IdleStand" << std::endl;
        }
    }

    void maybe_write_lidar_bridge()
    {
        if (!vision_bridge_)
            return;
        const int every = std::max(1, static_cast<int>(0.1f / std::max(dt, 1e-6f))); // ~10 Hz
        if ((phase_steps_ % every) != 0)
            return;

        NavVec2 pos = sensors_.position();
        float yaw = sensors_.yaw();
        std::vector<NavVec2> hits;
        std::vector<std::pair<NavVec2, NavVec2>> rays;
        if (sensors_.pose_valid() && sensors_.lidar_valid())
            sensors_.latest_scan(pos, yaw, hits, rays);

        const size_t max_hits = 720;
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\"t\":" << static_cast<long long>(std::time(nullptr))
            << ",\"pose_valid\":" << (sensors_.pose_valid() ? "true" : "false")
            << ",\"lidar_valid\":" << (sensors_.lidar_valid() ? "true" : "false")
            << ",\"x\":" << pos.x << ",\"y\":" << pos.y << ",\"yaw\":" << yaw
            << ",\"lidar_range\":" << sensors_.lidar_range
            << ",\"robot_clear\":" << robot_clear_
            << ",\"hits\":[";
        const size_t n = std::min(hits.size(), max_hits);
        for (size_t i = 0; i < n; ++i)
        {
            if (i)
                oss << ",";
            oss << "[" << hits[i].x << "," << hits[i].y << "]";
        }
        oss << "]}";

        const std::string tmp = lidar_bridge_file_ + ".tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            if (!f)
                return;
            f << oss.str();
        }
        std::rename(tmp.c_str(), lidar_bridge_file_.c_str());
    }

    std::string config_file_name;
    std::string command_file_;
    std::string result_file_;
    std::string default_walk_skill_ = "trot";
    float default_dx_ = 1.0f;
    float default_vx_ = 0.4f;
    float bridge_stand_s_ = 0.6f;
    float pending_bridge_s_ = 0.6f;
    float settle_s_ = 0.8f;
    float chained_settle_s_ = 0.25f;
    float run_settle_s_ = 2.5f;
    std::map<std::string, float> recovery_bridge_s_;
    bool enable_hotkey_ = false;
    bool plain_text_poll_ = false;
    bool vision_bridge_ = false;
    std::string lidar_bridge_file_ = "/tmp/go2_lidar_bridge.json";
    float robot_clear_ = 0.22f;
    NavSensors sensors_;

    std::vector<std::string> poll_order_;
    size_t poll_index_ = 0;

    std::map<std::string, AgentSkillSpec> specs_;
    std::map<std::string, BasicUserController *> skills_;

    BasicUserController *active_ = nullptr;
    std::string active_name_;
    AgentPhase phase_ = AgentPhase::IdleStand;
    int phase_steps_ = 0;
    int run_steps_ = 0;
    int target_run_steps_ = 0;
    int settle_steps_left_ = 0;
    bool moving_ = false;
    bool pending_start_ = false;
    bool same_skill_rearm_ = false;

    float stick_ly_ = 0.0f;
    float stick_lx_ = 0.0f;
    float stick_rx_ = 0.0f;

    // wtw closed-loop yaw (IMU based), (re)initialized when command id changes
    std::string yaw_track_id_;
    float yaw_prev_ = 0.0f;
    float yaw_accum_ = 0.0f;
    float yaw_target_rad_ = 0.0f;

    // locomotion closed-loop distance (IMU accel double integration), per command
    std::string x_track_id_;
    float x_acc_lp_ = 0.0f;   // low-pass filtered forward accel (m/s^2)
    float x_vel_ = 0.0f;      // integrated forward velocity (m/s)
    float x_accum_ = 0.0f;    // integrated forward displacement (m)

    AgentCommand current_cmd_;
    bool has_current_ = false;
    std::deque<AgentCommand> queue_;
    std::mutex queue_mu_;
    int stub_counter_ = 0;

    std::thread watcher_;
    std::atomic<bool> stop_watcher_{false};
    std::streamoff cmd_file_offset_ = 0;
};

} // namespace unitree::common
