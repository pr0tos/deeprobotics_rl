# AGENTS.md

Guidance for coding agents working in this repository. `README.md` covers installation and the
stock tasks; this file adds what is not obvious from it, mainly the M20 Cargo walking task.

## Repository

DeepRoboticsLab `rl_training`: Isaac Lab 2.3.2 / Isaac Sim 5.1 / RSL-RL 5.0.1 locomotion tasks
for Deep Robotics robots (Lite3, M20, M20S, DR02, S10).

- Tasks: `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/`
  - `velocity_env_cfg.py`: base scene, observations, rewards, events, curricula
  - `mdp/`: reward, command, curriculum and observation functions
  - `config/quadruped/*`, `config/wheeled/*`: per-robot configs, gym registration in `__init__.py`
- Robot configs: `source/rl_training/rl_training/assets/deeprobotics.py`
- Scripts: `scripts/reinforcement_learning/rsl_rl/{train,play}.py`, `scripts/tools/`
- Runs: `logs/rsl_rl/<experiment_name>/<date>_<run_name>/model_<iter>.pt`

## Running

The commands use the Python of your Isaac Lab installation (3.11). For example, set
`ISAACLAB_PYTHON=<path to IsaacLab>/env_isaaclab/bin/python`, or use the `python` of the active
conda or venv environment where Isaac Lab is installed.

If `rl_training` is not pip-installed (`pip install -e source/rl_training`), run from the repo
root and prefix every command with `PYTHONPATH=$PWD/source/rl_training`.

- Use `python -u` when logging to a file, otherwise output is buffered.
- Isaac Sim's `app.close()` can hang after a script has finished. Standalone tool scripts end with
  `os._exit(0)`.
- Do not wrap `env.step` in `torch.inference_mode()`: the next `env.reset()` fails with
  "Inplace update to inference tensor". Use `torch.no_grad()`.
- Reference: on a 16 GB GPU (RTX 5060 Ti), 4096 envs of the M20 Cargo task take ~7.5 GB and ~7 s per iteration.
  An eval or play run fits next to a training run.
- When killing processes, match the script name in a way that does not match your own shell
  (`pkill -f "play[.]py"`), or kill by PID.

## M20 Cargo walking task

Tasks: `Rough-Deeprobotics-M20-Cargo-Walk-v0` (main) and `Flat-Deeprobotics-M20-Cargo-Walk-v0`.
Config: `config/wheeled/deeprobotics_m20_cargo/`.

### Robot description (not in git)

The M20 Cargo model is not part of this repository: `/m20_cargo_description/` is in `.gitignore`.
Get the `m20_cargo_description` folder separately and put it **in the repository root**:

```text
rl_training/
├── m20_cargo_description/
│   ├── meshes/                  # M20 legs and wheels, Cargo body, PiPER arm (STL)
│   ├── mjcf/m20_cargo.xml       # source of the folded arm `home` pose
│   └── urdf/
│       ├── m20_cargo.urdf       # full model with a movable arm
│       └── m20_cargo_walk.urdf  # generated, see below
├── scripts/
└── source/
```

The path is hard-coded in `source/rl_training/rl_training/assets/deeprobotics.py` as
`M20_CARGO_DESCRIPTION_DIR` (repo root + `m20_cargo_description`). The tasks load
`m20_cargo_description/urdf/m20_cargo_walk.urdf`.

If `m20_cargo_walk.urdf` is missing, generate it from the full URDF. The script freezes the arm
and makes mesh paths relative, and needs only numpy:

```bash
python3 scripts/tools/make_m20_cargo_walk_urdf.py \
    --input m20_cargo_description/urdf/m20_cargo.urdf \
    --output m20_cargo_description/urdf/m20_cargo_walk.urdf
```

Without the folder, the M20 Cargo tasks still register, but creating the environment fails
because the URDF file is not found. The other robots are not affected.

### Goal and fixed decisions

The M20 Cargo is an M20 with a 20 kg Cargo body and a folded AgileX PiPER arm, 59.4 kg in total.
The goal is a **walking trot, not wheel rolling**, for snow.

- Only the gait matters. The arm is frozen in its folded `home` pose in `m20_cargo_walk.urdf`
  (16 joints: 12 leg, 4 wheel). With `merge_fixed_joints=True` the arm and Cargo merge into `base_link`.
- Wheel gains stay **stock**: kp=0, kd=0.6. Nobody knows whether the wheel PD can be changed on
  the real robot, so the wheels are never locked by gains. The policy brakes them itself through
  its wheel velocity targets, and rewards penalize spinning stance wheels. Do not raise the wheel
  kp to lock the wheels unless the user asks.
- Leg gains are the stock M20 ones: kp=80, kd=2, effort 76.4 Nm.
- Actions: leg joint positions (scale 0.125 for hipx, 0.25 for the rest) and wheel joint
  velocities (scale 5.0).
- Observations keep the stock M20 layout: 57 policy dims, with wheel positions zeroed. The goal
  is to stay compatible with the stock M20 deploy and `export_onnx_fast.py --robot m20`. That
  compatibility has not been verified yet.
- Snow is approximated by randomizing foot friction: static 0.2–1.0, dynamic 0.15–0.8, near-zero
  restitution. Terrain is rough, boxes and slopes; there are no stairs. Soft, sinking ground is
  not modelled.

### Reward function (v3, current)

All terms are summed every policy step (50 Hz) with the weights below. The functions are in
`velocity/mdp/rewards.py`, the weights in `deeprobotics_m20_cargo/rough_env_cfg.py`. Notation:

- `cmd` is the command (vx, vy, wz).
- "Moving" means ‖cmd‖ > 0.1, "standing" means ‖cmd‖ < 0.1.
- "Feet" are the 4 wheels, listed in the order FL, FR, HL, HR.
- A foot is "in contact" when its contact force is above 1 N.

**`×gait_level` multiplier.** Terms marked `×gait_level` are multiplied by a global factor.
It grows from 0 to 1 as the mean terrain level goes from 0 to 3. During v3 the mean terrain level
was about 5.7, so the factor was 1.

On the Flat task the terrain curriculum is off and the factor stays 0, so these terms are
switched off there.

**Task: track the command**

| Term | Weight | Definition |
|---|---|---|
| `track_lin_vel_xy_exp` | +5.0 | exp(−‖cmd_xy − v_xy‖² / 0.35²), body frame |
| `track_ang_vel_z_exp` | +3.0 | exp(−(cmd_wz − w_z)² / 0.5²) |

**Gait: trot with real steps**

These are custom terms. Rolling earns nothing from them.

| Term | Weight | Definition |
|---|---|---|
| `trot_contact_pattern` | +2.0 | 1 when exactly one diagonal pair is down and the other is up ({FL,HR} or {FR,HL}), else 0. Moving only; turning in place counts. |
| `feet_air_time_clipped` | +3.0 | On each touchdown, Σ min(air_time, 0.5 s). Never negative, so short first steps are not punished. Moving only. |
| `swing_foot_clearance` | +1.0 | Mean over swing feet of clamp(z_foot − z_ground, 0, 0.08 m) / 0.08. z_ground is the mean height of the stance feet. Moving only. |
| `all_feet_contact_without_cmd` | +1.0 | 1 when all four feet are in contact. Standing only. |
| `stand_still` | −1.0 | Σ\|q − q_default\| over leg joints when ‖cmd_xy‖ < 0.06. |

**Anti-rolling: wheels must not drive the robot**

| Term | Weight | Definition |
|---|---|---|
| `wheel_spin_in_contact` | −0.3 | Σ \|ω_wheel\| over stance wheels (rad/s). |
| `feet_slip_world` | −1.5 | Σ world xy speed of stance feet (m/s). This catches rolling and sliding together. |
| `joint_vel_wheel_l2` | −1e-4 | Σ ω_wheel² over all wheels. |
| `joint_acc_wheel_l2` | −1e-7 | Σ wheel acceleration². |

**Body posture**

| Term | Weight | Definition |
|---|---|---|
| `lin_vel_z_l2` | −2.0 | v_z². |
| `ang_vel_xy_l2` | −0.05 | w_x² + w_y². |
| `flat_orientation_l2` | −30 | ‖g_xy‖², gravity projected into the body frame. |
| `base_height_l2` | −30 | (z_base − 0.52 − mean terrain height under the base)², ×gait_level. |
| `bad_orientation_penalty` | −1000 | 1 if the robot is upside down or \|g_x\| or \|g_y\| > 0.7. |

**Legs: effort and smoothness**

| Term | Weight | Definition |
|---|---|---|
| `joint_torques_l2` | −2.5e-5 | Σ τ², ×gait_level. |
| `joint_power` | −2e-5 | Σ \|τ·q̇\|, ×gait_level. |
| `joint_acc_l2` | −2e-7 | Σ q̈². |
| `joint_pos_limits` | −5.0 | Penalty for leaving the soft joint limits (90 % of the URDF range). |
| `hipx_joint_pos_penalty` | −0.5 | ‖q_hipx − q_default‖. ×5 when standing and the base moves slower than 0.5 m/s. |
| `action_rate_l2` | −0.01 | ‖a_t − a_{t−1}‖², ×gait_level. |
| `action_smooth_l2` | −0.025 | ‖a_t − 2a_{t−1} + a_{t−2}‖², ×gait_level. |

**Contacts**

| Term | Weight | Definition |
|---|---|---|
| `undesired_contacts` | −1.0 | Number of non-wheel bodies touching anything (> 1 N). |
| `contact_forces` | −1e-3 | Σ max(F_foot − 450 N, 0), ×gait_level. |
| `foot_impact_velocity` | −1.0 | On touchdown, Σ max(v_down − 0.1, 0)², ×gait_level. |

**Termination, commands and curricula**

- **Termination.** The episode ends when `base_link` touches the ground (`illegal_contact`) or
  after a 20 s timeout.
- **Command ranges.** vx ±1.0, vy ±0.5, wz ±1.0. Linear commands below 0.2 m/s are zeroed.
- **Special command cases**, as shares of envs:

  | Case | Share |
  |---|---|
  | zero command | 15 % |
  | only vx | 10 % |
  | only vy | 10 % |
  | only wz | 10 % |

- **Terrain curriculum.** It drives `gait_level`.
- **Speed curriculum.** In v3 it is pinned to the full range with `range_multiplier = (1.0, 1.0)`.
  For a run from scratch, use (0.3, 1.0), as v2 did. The curriculum widens the range when
  tracking reaches 80 % of its weight, and the tighter v3 tracking kernels may keep it from ever
  getting there.

### Why the rewards look like this (history)

| Version | Change | Result |
|---|---|---|
| v1 | Stock `feet_air_time` (air − 0.3 s, negative for short steps) and `feet_gait`; weak wheel penalties (−0.1 spin, −1.0 slip) | `feet_gait` scored ~0.65 with all four feet down, so rolling won. 99.8 % of the motion at 0.5 m/s was rolling, with no steps. Stopped at iteration 236. |
| v2 | `trot_contact_pattern`, `feet_air_time_clipped`, stronger anti-rolling terms, speed curriculum | Real trot. Rolling fell to ~10–16 %. Still weak: lateral speed reached 0.20 of 0.4 m/s, because the stock tracking std √0.5 still paid 92 % at that error. It also stood on three legs, because the stock `feet_contact_without_cmd` pays per touchdown and so rewards stepping in place. |
| v3 | Fine-tuned from v2 `model_2000.pt`: tighter tracking (std 0.35 / 0.5), `all_feet_contact_without_cmd` instead of `feet_contact_without_cmd`, `swing_foot_clearance`, twice as many lateral-only envs | See below. |

Results for v3 `model_3500.pt` on flat ground with friction 0.6. Measured with
`scripts/tools/eval_walk_gait.py`; no falls in any mode.

| Command | Achieved | Rolling |
|---|---|---|
| fwd 0.5 m/s | 0.47 | 12 % |
| fwd 1.0 m/s | 0.94 | 9 % |
| back 0.5 m/s | −0.47 | 14 % |
| side 0.4 m/s | 0.35 | 13 % |
| turn 0.8 rad/s | 0.74 rad/s | — |
| stand | four feet down ~93 % of the time | — |

Lessons that apply to further changes:

- Any term that rewards having all four feet down while the robot moves will be won by rolling.
  Gate stance rewards to the standing command only.
- A free-rolling wheel (kp=0) cannot push the robot forward. Without the anti-rolling terms the
  policy learns to roll instead of stepping.
- When changing a reward that the speed curriculum reads (`track_lin_vel_xy_exp`), check that
  80 % of its weight is still reachable.

### Commands

The commands below are run from the repo root. Prefix each with:

```bash
PYTHONPATH=$PWD/source/rl_training $ISAACLAB_PYTHON -u
```

```bash
# train from scratch
scripts/reinforcement_learning/rsl_rl/train.py --task=Rough-Deeprobotics-M20-Cargo-Walk-v0 --headless --num_envs=4096 --run_name <name>
# continue a run (the iteration count continues from the checkpoint)
... train.py ... --resume --load_run '.*<run_name>' --checkpoint model_<iter>.pt --max_iterations=<more>
# gait check: speed tracking, steps/s, air time, stance wheel spin and slip, share of rolling
scripts/tools/eval_walk_gait.py --task Rough-Deeprobotics-M20-Cargo-Walk-v0 --checkpoint <path> --headless
# watch with keyboard control (arrows: vx/vy, Z/X: yaw, L: zero)
scripts/reinforcement_learning/rsl_rl/play.py --task=Rough-Deeprobotics-M20-Cargo-Walk-v0 --keyboard --checkpoint <path>
```

Runs and checkpoints are not in git (`logs/` is ignored). Runs go to
`logs/rsl_rl/deeprobotics_m20_cargo_walk_rough/<date>_<run_name>/`. The v3 reference run was
`*_v3_stand_side`; it was paused at iteration 3749, and its last checkpoint is `model_3700.pt`.

### Open items

- Snow beyond low friction: soft or compliant ground, foot sinking.
- Check the policy against the stock M20 deploy and ONNX export.
- None of the M20 Cargo work is committed to git yet.
