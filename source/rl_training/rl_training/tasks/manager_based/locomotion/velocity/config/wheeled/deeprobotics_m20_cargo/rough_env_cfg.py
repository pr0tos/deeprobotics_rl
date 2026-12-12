# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""M20 Cargo (M20 + 20 kg Cargo + folded PiPER arm, 59.4 kg): walking on unlocked wheels.

The robot trots like a legged dog over snow-like terrain. Wheel gains stay stock (kp=0, kd=0.6),
so a wheel is never locked: the policy keeps the stance wheels still through its wheel velocity
targets, and rewards penalize stance wheels that spin or feet that move on the ground.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from rl_training.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

##
# Pre-defined configs
##
from rl_training.assets.deeprobotics import DEEPROBOTICS_M20_CARGO_WALK_CFG  # isort: skip


@configclass
class DeeproboticsM20CargoActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )

    # Wheel velocity targets: with kp=0, kd=0.6 this is the only way the policy can brake a wheel.
    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=5.0, use_default_offset=True, clip=None, preserve_order=True
    )


@configclass
class DeeproboticsM20CargoRewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    # Stance wheels must not spin: the robot walks, it does not roll.
    wheel_spin_in_contact = RewTerm(
        func=mdp.wheel_spin_in_contact,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="", preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", joint_names="", preserve_order=True),
        },
    )

    # Stance feet must stay in place on the ground: no rolling, no sliding.
    feet_slip_world = RewTerm(
        func=mdp.feet_slip_world,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
        },
    )

    # Trot support pattern (one diagonal pair down). Feet listed FL, FR, HL, HR.
    trot_contact_pattern = RewTerm(
        func=mdp.trot_contact_pattern,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="", preserve_order=True),
        },
    )

    # Non-negative swing-duration reward: short first steps are not punished.
    feet_air_time_clipped = RewTerm(
        func=mdp.feet_air_time_clipped,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
            "max_air_time": 0.5,
        },
    )

    # v3: all four feet down when standing (feet_contact_without_cmd counts touchdowns instead).
    all_feet_contact_without_cmd = RewTerm(
        func=mdp.all_feet_contact_without_cmd,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=""),
        },
    )

    # v3: lift swing feet clear of the ground (snow).
    swing_foot_clearance = RewTerm(
        func=mdp.swing_foot_clearance,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="", preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names="", preserve_order=True),
            "target_clearance": 0.08,
        },
    )


@configclass
class DeeproboticsM20CargoRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: DeeproboticsM20CargoActionsCfg = DeeproboticsM20CargoActionsCfg()
    rewards: DeeproboticsM20CargoRewardsCfg = DeeproboticsM20CargoRewardsCfg()

    base_link_name = "base_link"
    foot_link_name = ".*_wheel"

    # fmt: off
    leg_joint_names = [
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
    ]
    wheel_joint_names = [
        "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
    ]
    wheel_body_names = [
        "fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel",
    ]
    hipx_joint_names = [
        "fl_hipx_joint", "fr_hipx_joint", "hl_hipx_joint", "hr_hipx_joint",
    ]
    hipy_joint_names = [
        "fl_hipy_joint", "fr_hipy_joint", "hl_hipy_joint", "hr_hipy_joint",
    ]
    knee_joint_names = [
        "fl_knee_joint", "fr_knee_joint", "hl_knee_joint", "hr_knee_joint",
    ]
    joint_names = leg_joint_names + wheel_joint_names
    # fmt: on

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = DEEPROBOTICS_M20_CARGO_WALK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # Snow-like terrain: uneven ground, lumps and slopes, no stairs.
        sub_terrains = self.scene.terrain.terrain_generator.sub_terrains
        sub_terrains["pyramid_stairs"].proportion = 0.0
        sub_terrains["pyramid_stairs_inv"].proportion = 0.0
        sub_terrains["random_rough"].proportion = 0.4
        sub_terrains["random_rough"].noise_range = (0.01, 0.10)
        sub_terrains["random_rough"].noise_step = 0.01
        sub_terrains["boxes"].proportion = 0.2
        sub_terrains["boxes"].grid_height_range = (0.02, 0.12)
        sub_terrains["hf_pyramid_slope"].proportion = 0.2
        sub_terrains["hf_pyramid_slope_inv"].proportion = 0.2

        # ------------------------------Observations------------------------------
        # Wheel angles carry no information (zeroed); wheel speeds stay, the policy needs them to brake.
        self.observations.policy.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.policy.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.critic.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.critic.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
        self.actions.joint_pos.scale = {".*_hipx_joint": 0.125, "^(?!.*_hipx_joint).*": 0.25}
        self.actions.joint_vel.scale = 5.0
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.0, 0.0),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.0, 0.0),
            },
        }
        # Payload uncertainty: the Cargo mass and its center of mass are estimates.
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-3.0, 5.0)
        self.events.randomize_rigid_body_mass.params["asset_cfg"].body_names = [f"^(?!.*{self.base_link_name}).*"]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.03, 0.03),
            "z": (-0.03, 0.03),
        }
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = self.joint_names

        # Snow and ice: low friction, almost no bounce. The terrain friction is 1.0 with
        # multiply combining, so these values are the effective foot friction.
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.2, 1.0)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.15, 0.8)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.1)

        # ------------------------------Rewards------------------------------
        # Velocity tracking
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_ang_vel_z_exp.weight = 3.0
        # v3: the stock std sqrt(0.5) barely punished 0.2 m/s of lateral error (reward 0.92),
        # so sideways walking never learned. Tighter kernels:
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.5

        # Root penalties
        self.rewards.is_terminated.weight = 0
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.05
        self.rewards.flat_orientation_l2.weight = -30.0
        # Note: base_height_l2, contact_forces and foot_impact_velocity are scaled by the global
        # gait_level, which follows the terrain curriculum (zero on the flat task).
        self.rewards.base_height_l2.weight = -30.0
        self.rewards.base_height_l2.params["target_height"] = 0.52
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Leg joint penalties
        self.rewards.joint_torques_l2.weight = -2.5e-5
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_acc_l2.weight = -2e-7
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_power.weight = -2e-5
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.weight = -1.0
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.hipx_joint_pos_penalty.weight = -0.5
        self.rewards.hipx_joint_pos_penalty.params["asset_cfg"].joint_names = self.hipx_joint_names

        # Wheels: keep stance wheels still, let swing wheels do what they want (lightly damped).
        # v1 (-0.1 / -1.0) was too cheap: the policy learned to roll instead of stepping.
        self.rewards.wheel_spin_in_contact.weight = -0.3
        self.rewards.wheel_spin_in_contact.params["sensor_cfg"].body_names = self.wheel_body_names
        self.rewards.wheel_spin_in_contact.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.feet_slip_world.weight = -1.5
        self.rewards.feet_slip_world.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slip_world.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.joint_vel_wheel_l2.weight = -1e-4
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_wheel_l2.weight = -1e-7
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names

        # Action smoothness
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.action_smooth_l2.weight = -0.025

        # Contacts
        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = -1e-3
        self.rewards.contact_forces.params["threshold"] = 450.0  # about 1.5 x half the robot weight
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.foot_impact_velocity.weight = -1.0
        self.rewards.foot_impact_velocity.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.foot_impact_velocity.params["asset_cfg"].body_names = [self.foot_link_name]

        # Gait: trot with real steps, all four feet down when standing.
        # v1 used feet_air_time (air - 0.3 s, negative for short steps) and feet_gait, which pays
        # ~0.65 for four feet on the ground; both let rolling win. v2 replaces them:
        self.rewards.feet_air_time.weight = 0
        self.rewards.feet_gait.weight = 0
        self.rewards.trot_contact_pattern.weight = 2.0
        self.rewards.trot_contact_pattern.params["sensor_cfg"].body_names = self.wheel_body_names
        self.rewards.feet_air_time_clipped.weight = 3.0
        self.rewards.feet_air_time_clipped.params["sensor_cfg"].body_names = [self.foot_link_name]
        # v2 had feet_contact_without_cmd = 0.1: it pays for touchdowns, i.e. for stepping in
        # place, and the policy stood on three legs. v3 pays for all four feet down instead.
        self.rewards.feet_contact_without_cmd.weight = 0
        self.rewards.all_feet_contact_without_cmd.weight = 1.0
        self.rewards.all_feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.swing_foot_clearance.weight = 1.0
        self.rewards.swing_foot_clearance.params["sensor_cfg"].body_names = self.wheel_body_names
        self.rewards.swing_foot_clearance.params["asset_cfg"].body_names = self.wheel_body_names

        # Hybrid wheel-leg terms of the stock M20 task stay off: they teach rolling.
        self.rewards.feet_air_time_ang_z_M20.weight = 0
        self.rewards.rotation_gait_status.weight = 0
        self.rewards.rotation_gait_symmetry.weight = 0
        self.rewards.wheel_vel_penalty.weight = 0
        self.rewards.joint_mirror.weight = 0  # front and rear knees have opposite signs on M20

        self.rewards.bad_orientation_penalty.weight = -1e3

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "DeeproboticsM20CargoRoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        # The body (with Cargo and arm merged in) must never touch the ground.
        self.terminations.illegal_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.base_link_name]), "threshold": 1.0},
        )

        # ------------------------------Curriculums------------------------------
        # Speed curriculum: start at 30 % of the xy range (commands under 0.2 m/s are zeroed by the
        # command term), widen by 0.1 m/s when tracking exceeds 80 %. Turning and special-case
        # envs use full ranges from the start, so stepping in place is trained early.
        # v2 trained from scratch with (0.3, 1.0). v3 fine-tunes from the v2 checkpoint with the
        # tighter tracking kernels, which would stall the 80 % rule, so it uses the full range.
        self.curriculum.command_levels.params["range_multiplier"] = (1.0, 1.0)

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # Fixed-proportion special-case samples (prevent forgetting)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_zero_vel_envs = 0.15
        self.commands.base_velocity.rel_only_lin_y_envs = 0.1  # v2: 0.05
        self.commands.base_velocity.rel_only_lin_x_envs = 0.1
        self.commands.base_velocity.rel_only_ang_z_envs = 0.1
