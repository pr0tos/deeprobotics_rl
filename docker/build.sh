#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

exec docker build -f "$docker_dir/Dockerfile" -t "$image" "$@" "$repo_dir"
