docker_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(dirname -- "$docker_dir")
container_dir=/workspace/deeprobotics_rl
image=deeprobotics-rl:m20-cargo
container_name=m20-cargo-webrtc

container_state() {
    docker container ls --all --filter "name=^/${container_name}$" --format '{{.State}}'
}
