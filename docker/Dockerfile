# Use the repository root as the build context.
FROM nvcr.io/nvidia/isaac-lab:2.3.2

WORKDIR /workspace/deeprobotics_rl

COPY source/rl_training/ source/rl_training/
RUN /workspace/isaaclab/isaaclab.sh -p -m pip install --no-cache-dir -e source/rl_training

COPY scripts/ scripts/

# At runtime, mount m20_cargo_description/ with the walking URDF and logs/ for checkpoints.
ENTRYPOINT ["/workspace/isaaclab/isaaclab.sh", "-p", "-u", \
            "scripts/reinforcement_learning/rsl_rl/train.py", \
            "--task=Rough-Deeprobotics-M20-Cargo-Walk-v0", "--headless"]
