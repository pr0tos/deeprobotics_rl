#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

state=$(container_state)
case "$state" in
    ''|created|exited|dead) printf 'Container %s is stopped.\n' "$container_name" ;;
    *) exec docker container stop "$container_name" ;;
esac
