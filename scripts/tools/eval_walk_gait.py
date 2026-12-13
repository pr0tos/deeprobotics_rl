# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Measure whether a wheel-legged policy walks or rolls.

Runs a checkpoint on flat ground under fixed velocity commands and prints, per command:
achieved velocity, falls, swing fraction, steps per second, mean air time,
stance-wheel spin and stance-foot slip. A walking gait has real air time and
near-zero stance spin and slip; a rolling gait moves with feet that never leave
the ground and stance wheels that spin.

    python scripts/tools/eval_walk_gait.py --task Rough-Deeprobotics-M20-Cargo-Walk-v0 \
        --checkpoint logs/rsl_rl/<experiment>/<run>/model_1000.pt --headless
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))
import cli_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seconds", type=float, default=8.0, help="Episode length per command.")
parser.add_argument("--settle", type=float, default=2.0, help="Seconds ignored at the start of each command.")
parser.add_argument("--friction", type=float, default=0.6, help="Foot friction for the test.")
parser.add_argument("--wheel_radius", type=float, default=0.09)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.terrains import MeshPlaneTerrainCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import rl_training.tasks  # noqa: E402,F401

# (name, vx, vy, wz)
COMMANDS = [
    ("stand", 0.0, 0.0, 0.0),
    ("fwd 0.5", 0.5, 0.0, 0.0),
    ("fwd 1.0", 1.0, 0.0, 0.0),
    ("back 0.5", -0.5, 0.0, 0.0),
    ("side 0.4", 0.0, 0.4, 0.0),
    ("turn 0.8", 0.0, 0.0, 0.8),
]


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device or "cuda:0", num_envs=args.num_envs)
    # Flat mesh ground keeps the height scanner of rough-terrain configs working.
    if env_cfg.scene.terrain.terrain_generator is not None:
        gen = env_cfg.scene.terrain.terrain_generator
        gen.sub_terrains = {"flat": MeshPlaneTerrainCfg(proportion=1.0)}
        gen.num_rows, gen.num_cols, gen.curriculum = 4, 4, False
        env_cfg.scene.terrain.max_init_terrain_level = None
    if getattr(env_cfg.curriculum, "terrain_levels", None) is not None:
        env_cfg.curriculum.terrain_levels = None
    env_cfg.observations.policy.enable_corruption = False
    for attr in ("randomize_apply_external_force_torque", "randomize_push_robot", "push_robot"):
        if hasattr(env_cfg.events, attr):
            setattr(env_cfg.events, attr, None)
    mat = env_cfg.events.randomize_rigid_body_material.params
    mat["static_friction_range"] = (args.friction, args.friction)
    mat["dynamic_friction_range"] = (args.friction, args.friction)
    env_cfg.events.randomize_reset_base.params["pose_range"].update({"roll": (0, 0), "pitch": (0, 0)})
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
    env_cfg.episode_length_s = args.seconds + 1.0

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, cli_args.convert_rsl_rl_cfg_dict(agent_cfg.to_dict()), log_dir=None, device=env.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.device)

    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    foot_pattern = getattr(env_cfg, "foot_link_name", ".*_wheel")
    foot_ids_robot = robot.find_bodies(foot_pattern, preserve_order=True)[0]
    # Confirm the test friction reached the simulator: (static, dynamic, restitution) per shape.
    mat_props = robot.root_physx_view.get_material_properties()
    print(f"[eval] robot shape friction static/dynamic: "
          f"{mat_props[..., 0].min().item():.3f}-{mat_props[..., 0].max().item():.3f} / "
          f"{mat_props[..., 1].min().item():.3f}-{mat_props[..., 1].max().item():.3f}", flush=True)
    foot_names = [robot.body_names[i] for i in foot_ids_robot]
    foot_ids_sensor = sensor.find_bodies(foot_names, preserve_order=True)[0]
    wheel_ids = robot.find_joints([n + "_joint" for n in foot_names], preserve_order=True)[0]
    cmd_term = base.command_manager.get_term("base_velocity")
    dt = base.step_dt
    n_steps = int(args.seconds / dt)
    n_settle = int(args.settle / dt)

    header = (
        f"{'command':10s} {'vx':>6s} {'vy':>6s} {'wz':>6s} {'fall%':>6s} {'swing%':>7s} "
        f"{'steps/s':>8s} {'air_s':>6s} {'spin':>6s} {'slip':>6s} {'roll%':>6s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, vx, vy, wz in COMMANDS:
        env.reset()
        cmd = torch.tensor([vx, vy, wz], device=env.device)
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        acc = {k: [] for k in ("vx", "vy", "wz", "swing", "spin", "slip", "air")}
        touchdowns = torch.zeros(env.num_envs, device=env.device)
        for step in range(n_steps):
            cmd_term.vel_command_b[:] = cmd
            obs = env.get_observations()
            # no_grad, not inference_mode: env.reset() later updates these buffers in place
            with torch.no_grad():
                obs, _, dones, extras = env.step(policy(obs))
            fell = dones.bool() & ~extras["time_outs"].bool()
            alive &= ~fell
            if step < n_settle:
                continue
            m = alive
            if m.sum() == 0:
                break
            contact = sensor.data.net_forces_w[:, foot_ids_sensor].norm(dim=-1) > 1.0
            first = sensor.compute_first_contact(dt)[:, foot_ids_sensor]
            touchdowns += first[:, :].sum(dim=1) * m
            air = sensor.data.last_air_time[:, foot_ids_sensor]
            if first[m].any():
                acc["air"].append(air[m][first[m]])
            v_b = robot.data.root_lin_vel_b
            acc["vx"].append(v_b[m, 0])
            acc["vy"].append(v_b[m, 1])
            acc["wz"].append(robot.data.root_ang_vel_b[m, 2])
            acc["swing"].append((~contact[m]).float().mean(dim=1))
            spin = robot.data.joint_vel[:, wheel_ids].abs()
            slip = robot.data.body_lin_vel_w[:, foot_ids_robot, :2].norm(dim=-1)
            stance = contact[m]
            acc["spin"].append((spin[m] * stance).sum(dim=1) / stance.sum(dim=1).clamp(min=1))
            acc["slip"].append((slip[m] * stance).sum(dim=1) / stance.sum(dim=1).clamp(min=1))

        def mean(k):
            return torch.cat(acc[k]).mean().item() if acc[k] else float("nan")

        measured_s = max(step + 1 - n_settle, 1) * dt
        steps_per_s = (touchdowns / len(foot_ids_robot) / measured_s)[alive].mean().item() if alive.any() else 0.0
        speed = (mean("vx") ** 2 + mean("vy") ** 2) ** 0.5
        roll = 100 * mean("spin") * args.wheel_radius / speed if speed > 0.05 else float("nan")
        fall = 100 * (1 - alive.float().mean().item())
        print(
            f"{name:10s} {mean('vx'):6.2f} {mean('vy'):6.2f} {mean('wz'):6.2f} {fall:6.1f} "
            f"{100 * mean('swing'):7.1f} {steps_per_s:8.2f} {mean('air'):6.2f} {mean('spin'):6.2f} "
            f"{mean('slip'):6.3f} {roll:6.1f}"
        )
    print(
        "\nswing% = share of foot-time off the ground; steps/s = touchdowns per foot per second;\n"
        "air_s = mean swing duration; spin = mean |wheel speed| of stance wheels, rad/s;\n"
        "slip = mean world speed of stance feet, m/s; roll% = stance spin x radius / base speed."
    )
    sys.stdout.flush()
    os._exit(0)  # SimulationApp.close() can hang after headless runs


if __name__ == "__main__":
    main()
