from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class GO2Cfg_Handstand_Timed(LeggedRobotCfg):
    """Rear-leg handstand with a remaining-time channel and policy-driven recover.

    Observation is 49-D, same layout as go2_leggedstand_timed:
        [0:2] zeros
        [2]   stand_command (0=rise/hold, 1=recover)
        [3]   remain_time = t_remain / T_hold
        [4:]  original body/joint/action channels
    """

    class env:
        frame_stack = 1
        c_frame_stack = 1
        num_single_obs = 49
        num_observations = int(frame_stack * num_single_obs)
        single_num_privileged_obs = 90
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)
        num_actions = 12
        env_spacing = 3.
        send_timeouts = True
        # rise (~6s) + T_hold max 12s + recover (~8s)
        episode_length_s = 28
        num_envs = 4096
        test = False

    class safety:
        pos_limit = 0.9
        vel_limit = 1.0
        torque_limit = 0.9

    class terrain:
        mesh_type = 'plane'
        horizontal_scale = 0.1
        vertical_scale = 0.005
        border_size = 25
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        measure_heights = False
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = None
        terrain_kwargs = None
        max_init_terrain_level = 5
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 10
        num_cols = 20
        terrain_proportions = [0., 0., 1.0, 0.0, 0.0]
        slope_treshold = 0.75

    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4
        resampling_time = 5.
        heading_command = False
        still_prob = 0.85
        class ranges:
            lin_vel_x = [-0.4, 0.4]
            lin_vel_y = [-0.0, 0.0]
            ang_vel_yaw = [-0.4, 0.4]
            heading = [-3.14, 3.14]

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]
        rot = [0.0, 0.0, 0.0, 1.0]
        lin_vel = [0.0, 0.0, 0.0]
        ang_vel = [0.0, 0.0, 0.0]
        default_joint_angles = {
            'FL_hip_joint': 0.1,
            'RL_hip_joint': 0.1,
            'FR_hip_joint': -0.1,
            'RR_hip_joint': -0.1,
            'FL_thigh_joint': 0.8,
            'RL_thigh_joint': 1.0,
            'FR_thigh_joint': 0.8,
            'RR_thigh_joint': 1.0,
            'FL_calf_joint': -1.5,
            'RL_calf_joint': -1.5,
            'FR_calf_joint': -1.5,
            'RR_calf_joint': -1.5,
        }
        descire_joint_angles = {
            'FL_hip_joint': 0.,
            'RL_hip_joint': 0.,
            'FR_hip_joint': 0.,
            'RR_hip_joint': 0.,
            'FL_thigh_joint': 0.8,
            'RL_thigh_joint': 2.25,
            'FR_thigh_joint': 0.8,
            'RR_thigh_joint': 2.25,
            'FL_calf_joint': -1.5,
            'RL_calf_joint': -1.75,
            'FR_calf_joint': -1.5,
            'RR_calf_joint': -1.75,
        }

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        stiffness = {'joint': 40.}
        damping = {'joint': 1}
        action_scale = 0.25
        decimation = 4

    class cycle:
        """Per-episode timed handstand then recover.

        remain_time = clip((hold_end - t) / T_hold, 0, 1)
        stand_command = 0 during rise/hold, 1 after hold_end (recover).
        Rise/hold keeps original lin_vel / yaw commands (inverted walk).
        Recover zeros those commands so the robot stands still in place.
        Play/eval: set HOLD_S=<seconds> to fix this episode's inverted hold
        (time starts after rise_end_s; then stand_command flips to recover).
        """
        rise_end_s = 6.0
        hold_min_s = 4.0
        hold_max_s = 12.0
        recover_gravity = [0.0, 0.0, -1.0]
        recover_base_height_target = 0.32
        recover_prob_start = 1.0
        recover_prob_end = 1.0
        recover_prob_curriculum_iters = 1

    class asset:
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        feet_name_reward = ['FL_foot', 'FR_foot']
        contact_foot = ['RL_foot', 'RR_foot']
        target_gravity = [-1.0, 0.0, 0.0]
        threshold = 5.0
        self_collisions = 0
        disable_gravity = False
        collapse_fixed_joints = False
        fix_base_link = False
        default_dof_drive_mode = 3
        replace_cylinder_with_capsule = True
        flip_visual_attachments = True
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01

    class domain_rand:
        push_towards_goal = True
        randomize_friction = True
        friction_range = [0.2, 0.8]

        randomize_restitution = True
        restitution_range = [0.0, 0.3]
        push_robots = True
        push_interval_s = 8
        max_push_vel_xy = 1.0
        max_push_ang_vel = 1.0

        randomize_base_mass = True
        added_base_mass_range = [-1, 2]

        randomize_link_mass = True
        multiplied_link_mass_range = [0.9, 1.1]

        randomize_base_com = True
        added_base_com_range = [-0.05, 0.05]

        randomize_pd_gains = True
        stiffness_multiplier_range = [0.9, 1.1]
        damping_multiplier_range = [0.9, 1.1]

        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035]

        randomize_joint_friction = True
        joint_friction_range = [0.01, 0.2]

        randomize_joint_damping = True
        joint_damping_range = [0.0, 0.2]

        randomize_joint_armature = True
        joint_armature_range = [0.005, 0.015]

        add_obs_latency = True
        randomize_obs_motor_latency = True
        randomize_obs_imu_latency = True
        range_obs_motor_latency = [1, 5]
        range_obs_imu_latency = [1, 5]

        add_cmd_action_latency = True
        randomize_cmd_action_latency = True
        range_cmd_action_latency = [1, 5]

    class rewards:
        class scales:
            termination = -0.0
            tracking_lin_vel = 2.5
            tracking_ang_vel = 2.5
            tracking_lin_vel_zero = -6.0
            tracking_ang_vel_zero = -0.3
            xy_drift = -8.0
            xy_hold = -8.0
            hold_xy_vel = 2.5
            support_slip = -3.0
            lin_vel_z = 0.2
            ang_vel_xy = 0.2
            handstand_orientation = -1.0
            torques = -0.0002
            dof_vel = -0.
            dof_acc = -2.5e-4
            base_height = 1.5
            handstand_feet_on_air = 0.4
            collision = -2.
            feet_stumble = -0.0
            action_rate = -0.08
            default_pos = -0.1
            default_hip_pos = -0.1
            feet_clearance = 0.4
            ang_xz = -0.5
            contact = 0.3
            feet_air_time = 2.0
            symmetric_joints = -0.1
            handstand_feet_height_exp = 5.0
            default_pos_reward = 0.5
            dof_pos_limits = -2.0
            alive = 1.0
            recover_orientation = 2.0
            recover_height = 1.0
            recover_feet_contact = 1.5
            recover_quad_pos = 0.8
            recover_stable = 0.5
            recover_xy_vel = 1.2
            recover_action_rate = -0.05
        only_positive_rewards = False
        tracking_sigma = 0.25
        tracking_sigma_still = 0.02
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.52
        target_foot_height = 0.06
        max_contact_force = 200.
        cycle_time = 1.6

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.

    class noise:
        add_noise = True
        noise_level = 1.0
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    class viewer:
        ref_env = 0
        pos = [10, 0, 6]
        lookat = [11., 5, 3.]

    class sim:
        dt = 0.005
        substeps = 1
        gravity = [0., 0., -9.81]
        up_axis = 1

        class physx:
            num_threads = 10
            solver_type = 1
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01
            rest_offset = 0.0
            bounce_threshold_velocity = 0.5
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23
            default_buffer_size_multiplier = 5
            contact_collection = 2


class GO2CfgPPO_Handstand_Timed(LeggedRobotCfgPPO):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu'

    class algorithm:
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 2.e-4
        schedule = 'adaptive'
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.
        sym_loss = False
        obs_permutation = [-0.0001, -1, 2, -3, 4, -5,
                           -11, -12, 13, 14, 15, -16, -5, -6, 7, 8, 9, -10,
                           -23, -24, 25, 26, 27, -28, -17, -18, 19, 20, 21, -22,
                           -35, -36, 37, 38, 39, -40, -29, -30, 31, 32, 33, -34,
                           -41, 42, -43, -44, 45, -46, 47]
        act_permutation = [-3, 4, 5, -0.0001, 1, 2, -9, 10, 11, -6, 7, 8]
        frame_stack = 10
        sym_coef = 1.0

    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24
        max_iterations = 4000
        save_interval = 100
        experiment_name = 'go2_handstand_timed_v4'
        run_name = ''
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None
