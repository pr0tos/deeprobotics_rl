# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

"""Build the walking-only URDF of the M20 Cargo with the PiPER arm.

The arm and gripper are frozen in the folded ``home`` pose of ``mjcf/m20_cargo.xml``.
Their joints become fixed: the joint angle is folded into the joint origin. Isaac Lab then
merges the arm into ``base_link`` and the policy sees only the legs. The wheel joints stay
continuous; the task holds them with a stiff PD drive, as locked wheels.
Mesh paths become relative to the URDF, so the importer needs no ROS package lookup.

Usage (only the standard library and NumPy are needed):

    python3 scripts/tools/make_m20_cargo_walk_urdf.py \
        --input m20_cargo_description/urdf/m20_cargo.urdf \
        --output m20_cargo_description/urdf/m20_cargo_walk.urdf
"""

import argparse
import xml.etree.ElementTree as ET

import numpy as np

# Folded arm pose from the ``home`` keyframe of mjcf/m20_cargo.xml (rad / m).
HOME_POSE = {
    "piper_joint1": 0.0,
    "piper_joint2": 0.0,
    "piper_joint3": -0.000435195584,
    "piper_joint4": 0.0,
    "piper_joint5": 0.380434843,
    "piper_joint6": 0.0,
    "jaw_left_joint": 0.0,
    "jaw_right_joint": 0.0,
}

PACKAGE_PREFIX = "package://m20_cargo_description/"


def rpy_to_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_to_rpy(m: np.ndarray) -> tuple[float, float, float]:
    pitch = np.arcsin(-np.clip(m[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll = np.arctan2(m[2, 1], m[2, 2])
        yaw = np.arctan2(m[1, 0], m[0, 0])
    else:  # gimbal lock
        roll = 0.0
        yaw = np.arctan2(-m[0, 1], m[1, 1])
    return float(roll), float(pitch), float(yaw)


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def freeze_joint(joint: ET.Element, value: float) -> None:
    origin = joint.find("origin")
    if origin is None:
        origin = ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
    axis_el = joint.find("axis")
    axis = np.array([float(v) for v in axis_el.get("xyz").split()]) if axis_el is not None else np.array([1.0, 0, 0])

    if joint.get("type") in ("revolute", "continuous"):
        rot = rpy_to_matrix(*rpy) @ axis_angle_matrix(axis, value)
        rpy = matrix_to_rpy(rot)
    elif joint.get("type") == "prismatic":
        xyz = xyz + rpy_to_matrix(*rpy) @ (axis / np.linalg.norm(axis) * value)

    origin.set("xyz", " ".join(f"{v:.10g}" for v in xyz))
    origin.set("rpy", " ".join(f"{v:.10g}" for v in rpy))
    joint.set("type", "fixed")
    for tag in ("axis", "limit", "mimic", "dynamics", "safety_controller", "calibration"):
        for child in joint.findall(tag):
            joint.remove(child)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tree = ET.parse(args.input)
    robot = tree.getroot()
    robot.set("name", "m20_cargo_walk")

    joints = {j.get("name"): j for j in robot.findall("joint")}
    missing = sorted(set(HOME_POSE) - set(joints))
    if missing:
        raise SystemExit(f"Joints not found in {args.input}: {missing}")
    for name, value in HOME_POSE.items():
        freeze_joint(joints[name], value)

    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(PACKAGE_PREFIX):
            mesh.set("filename", "../" + filename[len(PACKAGE_PREFIX):])

    ET.indent(tree, space="  ")
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    movable = [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"]
    print(f"Wrote {args.output}: {len(movable)} movable joints: {', '.join(movable)}")


if __name__ == "__main__":
    main()
