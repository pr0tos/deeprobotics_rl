#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if (( $# == 0 )); then
    set -- bash
fi

options=(-i)
if [[ -t 0 && -t 1 ]]; then
    options+=(-t)
fi
exec docker exec "${options[@]}" "$container_name" "$@"
