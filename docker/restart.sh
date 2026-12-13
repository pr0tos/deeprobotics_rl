#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

"$docker_dir/stop.sh"
exec "$docker_dir/run.sh" "$@"
