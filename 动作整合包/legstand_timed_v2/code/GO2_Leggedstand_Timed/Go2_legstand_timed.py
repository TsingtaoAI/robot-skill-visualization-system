import os
import numpy as np
import torch
from isaacgym.torch_utils import *
from isaacgym import gymtorch

from legged_gym.envs.GO2_Stand.GO2_Leggedstand_Cycle.Go2_legstand_cycle import (
    Go2_legstand_cycle,
    get_euler_xyz_tensor,
)
from legged_gym.envs.GO2_Stand.GO2_Leggedstand_Timed.Go2_legstand_timed_Config import (
    GO2Cfg_Leggedstand_Timed,
)


class Go2_legstand_timed(Go2_legstand_cycle):
    """Front-leg stand with a remaining-time channel and policy-driven recover."""

    def __init__(self, cfg: GO2Cfg_Leggedstand_Timed, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def step(self, actions):
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()
        for _ in range(self.cfg.control.decimation):
            action_delayed = self.update_cmd_action_latency_buffer()
            self.torques = self._compute_torques(action_delayed).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.update_obs_latency_buffer()
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def update_cmd_action_latency_buffer(self):
        if self.cfg.domain_rand.add_cmd_action_latency:
            max_lat = int(self.cfg.domain_rand.range_cmd_action_latency[1])
            self.cmd_action_latency_buffer[:, :, 1:] = self.cmd_action_latency_buffer[:, :, :max_lat].clone()
            self.cmd_action_latency_buffer[:, :, 0] = self.actions.clone()
            idx = torch.arange(self.num_envs, device=self.device)
            return self.cmd_action_latency_buffer[idx, :, self.cmd_action_latency_simstep.long()]
        return self.actions

    def update_obs_latency_buffer(self):
        if self.cfg.domain_rand.add_obs_latency and self.cfg.domain_rand.randomize_obs_motor_latency:
            q = (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos
            dq = self.dof_vel * self.obs_scales.dof_vel
            max_lat = int(self.cfg.domain_rand.range_obs_motor_latency[1])
            self.obs_motor_latency_buffer[:, :, 1:] = self.obs_motor_latency_buffer[:, :, :max_lat].clone()
            self.obs_motor_latency_buffer[:, :, 0] = torch.cat((q, dq), 1).clone()
        if self.cfg.domain_rand.add_obs_latency and self.cfg.domain_rand.randomize_obs_imu_latency:
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.base_quat[:] = self.root_states[:, 3:7]
            self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
            self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
            max_lat = int(self.cfg.domain_rand.range_obs_imu_latency[1])
            imu = torch.cat(
                (self.base_ang_vel * self.obs_scales.ang_vel, self.projected_gravity),
                1,
            )
            self.obs_imu_latency_buffer[:, :, 1:] = self.obs_imu_latency_buffer[:, :, :max_lat].clone()
            self.obs_imu_latency_buffer[:, :, 0] = imu.clone()

    def _reset_latency_buffer(self, env_ids):
        if len(env_ids) == 0:
            return
        if self.cfg.domain_rand.add_cmd_action_latency:
            self.cmd_action_latency_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_cmd_action_latency:
                lo, hi = self.cfg.domain_rand.range_cmd_action_latency
                self.cmd_action_latency_simstep[env_ids] = torch.randint(
                    lo, hi + 1, (len(env_ids),), device=self.device
                )
            else:
                self.cmd_action_latency_simstep[env_ids] = self.cfg.domain_rand.range_cmd_action_latency[1]
        if self.cfg.domain_rand.add_obs_latency:
            self.obs_motor_latency_buffer[env_ids, :, :] = 0.0
            self.obs_imu_latency_buffer[env_ids, :, :] = 0.0
            if self.cfg.domain_rand.randomize_obs_motor_latency:
                lo, hi = self.cfg.domain_rand.range_obs_motor_latency
                self.obs_motor_latency_simstep[env_ids] = torch.randint(
                    lo, hi + 1, (len(env_ids),), device=self.device
                )
            else:
                self.obs_motor_latency_simstep[env_ids] = self.cfg.domain_rand.range_obs_motor_latency[1]
            if self.cfg.domain_rand.randomize_obs_imu_latency:
                lo, hi = self.cfg.domain_rand.range_obs_imu_latency
                self.obs_imu_latency_simstep[env_ids] = torch.randint(
                    lo, hi + 1, (len(env_ids),), device=self.device
                )
            else:
                self.obs_imu_latency_simstep[env_ids] = self.cfg.domain_rand.range_obs_imu_latency[1]

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.feet_pos = self.rigid_state.view(self.num_envs, self.num_bodies, 13)[:, self.feet_name_reward_indices, 0:3]
        self.feet_contact_pos = self.rigid_state.view(self.num_envs, self.num_bodies, 13)[:, self.contact_foot_indices, 0:3]
        self.feet_contact_vel = self.rigid_state.view(self.num_envs, self.num_bodies, 13)[:, self.contact_foot_indices, 7:10]
        self._post_physics_step_callback()
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self._update_timed_phase()
        self.check_termination()
        self.compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations()

        self.last_last_actions[:] = self.last_actions[:]
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self.last_last_actions[env_ids] = 0.0
        self._resample_hold(env_ids)
        self._reset_latency_buffer(env_ids)
        if self.cfg.env.test:
            self.recover_enabled_mask[env_ids] = True
            self.recover_prob = 1.0
        self.stand_command[env_ids] = 0.0
        self.remain_norm[env_ids] = 1.0
        self.extras["episode"]["hold_duration"] = torch.mean(self.hold_duration)
        self.extras["episode"]["remain_norm"] = torch.mean(self.remain_norm)

    def _resample_hold(self, env_ids):
        if len(env_ids) == 0:
            return
        hold_s = os.environ.get("HOLD_S")
        if hold_s:
            self.hold_duration[env_ids] = float(hold_s)
            return
        tmin = float(self.cfg.cycle.hold_s_min)
        tmax = float(self.cfg.cycle.hold_s_max)
        self.hold_duration[env_ids] = torch_rand_float(
            tmin, tmax, (len(env_ids), 1), device=self.device
        ).squeeze(1)

    def _update_timed_phase(self):
        """Fill remain_norm and stand_command from this episode's sampled T_hold."""
        t = self.episode_length_buf.float() * self.dt
        rise_s = float(self.cfg.cycle.rise_s)
        hold = self.hold_duration.clamp(min=1.0e-3)
        t_after_rise = (t - rise_s).clamp(min=0.0)
        t_remain = (hold - t_after_rise).clamp(min=0.0)
        remain = t_remain / hold
        remain = torch.where(t < rise_s, torch.ones_like(remain), remain)
        remain = torch.where(self.recover_enabled_mask, remain, torch.ones_like(remain))
        self.remain_norm[:, 0] = remain
        in_recover = self.recover_enabled_mask & (t >= (rise_s + self.hold_duration))
        self.stand_command[:, 0] = in_recover.float()
        self.commands[in_recover] = 0.0
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
        self.stand_quality = torch.exp(
            -torch.abs(base_height - self.cfg.rewards.base_height_target) * 10
        )
        self.rew_hanstand = torch.mean(self.stand_quality)

    def compute_observations(self):
        self._update_timed_phase()
        contact_mask = self.contact_forces[:, self.feet_indices, 2] > 1.0
        q = (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos
        dq = self.dof_vel * self.obs_scales.dof_vel
        ang = self.base_ang_vel * self.obs_scales.ang_vel
        grav = self.projected_gravity

        idx = torch.arange(self.num_envs, device=self.device)
        if self.cfg.domain_rand.add_obs_latency and self.cfg.domain_rand.randomize_obs_motor_latency:
            motor = self.obs_motor_latency_buffer[idx, :, self.obs_motor_latency_simstep.long()]
            q = motor[:, : self.num_actions]
            dq = motor[:, self.num_actions :]
        if self.cfg.domain_rand.add_obs_latency and self.cfg.domain_rand.randomize_obs_imu_latency:
            imu = self.obs_imu_latency_buffer[idx, :, self.obs_imu_latency_simstep.long()]
            ang = imu[:, :3]
            grav = imu[:, 3:]

        self.obs_buf = torch.cat(
            (
                torch.zeros((self.num_envs, 2), device=self.device),
                self.stand_command,
                self.remain_norm,
                ang,
                grav,
                self.commands[:, :3] * self.commands_scale,
                q,
                dq,
                self.actions,
            ),
            dim=-1,
        )
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

        domain_randomization_info = torch.cat(
            (
                self.env_frictions,
                self.added_base_masses,
                self.added_base_com,
                self.p_gains_multiplier,
                self.d_gains_multiplier,
                self.joint_armatures,
                self.joint_friction_coeffs,
                self.joint_damping_coeffs,
                self.restitution_coeffs,
                self.restitution_coeffs,
            ),
            dim=-1,
        )
        self.privileged_obs_buf = torch.cat(
            (self.base_lin_vel * self.obs_scales.lin_vel, self.obs_buf, domain_randomization_info, contact_mask),
            dim=-1,
        )

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        # 0:2 zeros, 2 stand_command, 3 remain_norm — no noise
        noise_vec[4:7] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[7:10] = noise_scales.gravity * noise_level
        noise_vec[13:25] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[25:37] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()
        self.hold_duration = torch.full((self.num_envs,), 8.0, device=self.device)
        self.remain_norm = torch.ones(self.num_envs, 1, dtype=torch.float, device=self.device)
        self.stand_quality = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.last_last_actions = torch.zeros_like(self.actions)
        max_cmd = int(self.cfg.domain_rand.range_cmd_action_latency[1])
        max_motor = int(self.cfg.domain_rand.range_obs_motor_latency[1])
        max_imu = int(self.cfg.domain_rand.range_obs_imu_latency[1])
        self.cmd_action_latency_buffer = torch.zeros(
            self.num_envs, self.num_actions, max_cmd + 1, device=self.device
        )
        self.obs_motor_latency_buffer = torch.zeros(
            self.num_envs, self.num_actions * 2, max_motor + 1, device=self.device
        )
        self.obs_imu_latency_buffer = torch.zeros(self.num_envs, 6, max_imu + 1, device=self.device)
        self.cmd_action_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.obs_motor_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.obs_imu_latency_simstep = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._reset_latency_buffer(all_ids)
        self._resample_hold(all_ids)

    def _stand_mask(self):
        return (self.stand_command[:, 0] < 0.5).float()

    def _recover_mask(self):
        return (self.stand_command[:, 0] > 0.5).float()

    def _inverted_gate(self):
        return self._stand_mask() * (self.stand_quality > 0.78).float()

    def _reward_action_rate(self):
        rate = torch.sum(torch.square(self.last_actions - self.actions), dim=1)
        recover_boost = 1.0 + 1.5 * self._recover_mask()
        return rate * recover_boost

    def _reward_action_smooth(self):
        return torch.sum(
            torch.square(self.actions - 2.0 * self.last_actions + self.last_last_actions),
            dim=1,
        )

    def _reward_base_height(self):
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
        return torch.exp(-torch.abs(base_height - self.cfg.rewards.base_height_target) * 5) * self._stand_mask()

    def _reward_tracking_lin_vel(self):
        x_error = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 2])
        y_error = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])
        return torch.exp(-(y_error + x_error) / self.cfg.rewards.tracking_sigma) * self._inverted_gate()

    def _reward_tracking_lin_vel_zero(self):
        """When xy command is ~0, penalize leftover inverted-plane velocity (kills drift)."""
        still = (torch.norm(self.commands[:, :2], dim=1) < 0.1).float()
        vz = torch.square(self.base_lin_vel[:, 2])
        vy = torch.square(self.base_lin_vel[:, 1])
        return (vz + vy) * still * self._stand_mask()

    def _reward_tracking_ang_vel(self):
        ang_vel_error = torch.square(self.commands[:, 2] + self.base_ang_vel[:, 0])
        return torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma) * self._inverted_gate()

    def _reward_tracking_ang_vel_zero(self):
        ang_vel_error = torch.square(self.commands[:, 2] + self.base_ang_vel[:, 0])
        still = (torch.abs(self.commands[:, 2]) < 0.1).float()
        return ang_vel_error * still * self._stand_mask()

    def _reward_xy_drift(self):
        """World-xy speed: always on during recover; during hold only if command ~ 0."""
        world_xy = torch.norm(self.root_states[:, 7:9], dim=1)
        hold_still = self._stand_mask() * (torch.norm(self.commands[:, :2], dim=1) < 0.1).float()
        return world_xy * (self._recover_mask() + hold_still)

    def _reward_default_pos_reward(self):
        return torch.exp(-torch.sum(torch.abs(self.dof_pos - self.descire_joint_pos)[:, 6:], dim=1)) * self._inverted_gate()

    def _reward_ang_xz(self):
        return torch.abs(self.base_euler_xyz[:, 0]) * self._inverted_gate()

    def _reward_feet_clearance(self):
        self.feet_height = self.rigid_state[:, self.contact_foot_indices, 2] - 0.02
        left_feet_height = self.feet_height[:, 0]
        right_feet_height = self.feet_height[:, 1]
        swing_mask = 1 - self._get_gait_phase()
        phase = self._get_phase()
        target_height = torch.abs(torch.sin(2 * torch.pi * phase)) * self.cfg.rewards.target_foot_height
        rew = torch.exp(-torch.abs(left_feet_height - target_height) * 10) * swing_mask[:, 0]
        rew += torch.exp(-torch.abs(right_feet_height - target_height) * 10) * swing_mask[:, 1]
        moving = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
        return rew * self._inverted_gate() * moving

    def _reward_contact(self):
        contact = self.contact_forces[:, self.contact_foot_indices, 2] > 1
        moving = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
        return (torch.sum(contact, dim=1) == 1).float() * self._inverted_gate() * moving

    def _reward_feet_air_time(self):
        contact = self.contact_forces[:, self.contact_foot_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.4) * first_contact, dim=1)
        self.feet_air_time *= ~contact_filt
        moving = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
        return rew_airTime * self._inverted_gate() * moving

    def _reward_symmetric_joints(self):
        dof = self.dof_pos.clone().view(self.num_envs, 4, int(self.num_dof / 4))
        dof[:, 1, 0] *= -1
        dof[:, 3, 0] *= -1
        err = torch.sum(torch.abs(dof[:, 2, :] - dof[:, 3, :]), axis=1)
        return err * self._inverted_gate()
