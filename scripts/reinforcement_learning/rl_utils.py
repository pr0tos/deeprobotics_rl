# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import torch

import isaaclab.utils.math as math_utils


def camera_follow(env):
    if not hasattr(camera_follow, "smooth_camera_positions"):
        camera_follow.smooth_camera_positions = []
    robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[0]
    robot_quat = env.unwrapped.scene["robot"].data.root_quat_w[0]
    camera_offset = torch.tensor([-0.0, 1.4, 0.15], dtype=torch.float32, device=env.device)
    camera_pos = math_utils.transform_points(
        camera_offset.unsqueeze(0), pos=robot_pos.unsqueeze(0), quat=robot_quat.unsqueeze(0)
    ).squeeze(0)
    # camera_pos[2] = torch.clamp(camera_pos[2], min=0.1)
    window_size = 50
    camera_follow.smooth_camera_positions.append(camera_pos)
    if len(camera_follow.smooth_camera_positions) > window_size:
        camera_follow.smooth_camera_positions.pop(0)
    smooth_camera_pos = torch.mean(torch.stack(camera_follow.smooth_camera_positions), dim=0)
    env.unwrapped.viewport_camera_controller.set_view_env_index(env_index=0)
    env.unwrapped.viewport_camera_controller.update_view_location(
        eye=smooth_camera_pos.cpu().numpy(), lookat=robot_pos.cpu().numpy()
    )


def camera_orbit_follow(env, init_offset=(-2.5, 1.5, 1.0), smoothing=0.1, camera_path="/OmniverseKit_Persp"):
    """Keep the viewport camera aimed at robot 0 while the user orbits and zooms with the mouse.

    Each step the camera keeps its current offset from its target, as the user left it by orbiting
    (Alt + left drag) or zooming (wheel), and the target moves to the robot. The target follows a
    low-pass filtered robot position, so the view does not shake with every step of the gait.
    ``init_offset`` is the first camera position relative to the robot, in its heading frame.
    """
    import numpy as np

    robot = env.unwrapped.scene["robot"]
    robot_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    st = camera_orbit_follow.__dict__
    if "target" not in st:
        yaw_q = math_utils.yaw_quat(robot.data.root_quat_w[0:1])
        offset_w = math_utils.quat_apply(
            yaw_q, torch.tensor([init_offset], dtype=torch.float32, device=yaw_q.device)
        )[0].cpu().numpy().astype(np.float64)
        st["target"] = robot_pos.copy()
        st["offset"] = offset_w
    else:
        try:
            from omni.kit.viewport.utility.camera_state import ViewportCameraState

            state = ViewportCameraState(camera_path)
            st["offset"] = np.array(state.position_world) - np.array(state.target_world)
        except Exception:
            pass  # no viewport (headless): keep the last offset
        st["target"] = st["target"] + smoothing * (robot_pos - st["target"])
    env.unwrapped.sim.set_camera_view(
        eye=tuple(st["target"] + st["offset"]), target=tuple(st["target"]), camera_prim_path=camera_path
    )




import os
import pickle
from typing import Any

def reindex_feet(vec):
    return vec[:, [1, 0, 3, 2]]

def reindex(vec):
    return vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]

