#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

state=$(container_state)
case "$state" in
    ''|created|exited|dead) ;;
    *)
        printf 'Container %s is %s. Run ./stop.sh first.\n' "$container_name" "$state" >&2
        exit 1
        ;;
esac

description_dir="$repo_dir/m20_cargo_description"
walk_urdf=urdf/m20_cargo_walk.urdf
source_urdf=urdf/m20_cargo.urdf
if [[ ! -d "$description_dir/meshes" ||
      ( ! -f "$description_dir/$walk_urdf" && ! -f "$description_dir/$source_urdf" ) ]]; then
    printf 'Copy the M20 Cargo description (URDF and meshes) to %s first.\n' "$description_dir" >&2
    exit 1
fi

if ! docker image inspect "$image" >/dev/null; then
    printf 'Run ./build.sh to make the training image available.\n' >&2
    exit 1
fi

if [[ ! -f "$description_dir/$walk_urdf" ]]; then
    docker run --rm --pull never \
        --mount "type=bind,source=$description_dir,target=$container_dir/m20_cargo_description" \
        --entrypoint /workspace/isaaclab/isaaclab.sh "$image" \
        -p scripts/tools/make_m20_cargo_walk_urdf.py \
        --input "m20_cargo_description/$source_urdf" \
        --output "m20_cargo_description/$walk_urdf"
fi

mkdir -p "$repo_dir/logs"
if [[ -n "$state" ]]; then
    docker container rm "$container_name"
fi

# Send Docker's stop signal to Python as well as to Isaac Lab's shell launcher.
exec docker run -d --name "$container_name" --pull never \
    --gpus all --network host --init --stop-signal SIGINT --stop-timeout 60 \
    -e TINI_KILL_PROCESS_GROUP=1 -e ACCEPT_EULA=Y -e PUBLIC_IP \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video \
    --mount "type=bind,source=$description_dir,target=$container_dir/m20_cargo_description,readonly" \
    --mount "type=bind,source=$repo_dir/logs,target=$container_dir/logs" \
    "$image" --livestream 2 --num_envs 256 --max_iterations 1000 --run_name webrtc "$@"
