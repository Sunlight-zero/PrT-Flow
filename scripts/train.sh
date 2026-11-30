#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

if (( $# < 2 )) || [[ ! $1 =~ ^[a-z0-9-]+$ || ! $2 =~ ^[a-z0-9-]+$ ]]; then
    printf 'Usage: %s TASK METHOD [train arguments]\n' "$0" >&2
    exit 2
fi
task=$1
method=$2
shift 2

config="configs/$task/$method.yaml"
if [[ ! -f $config ]]; then
    printf 'Unknown recipe %s/%s. See configs/.\n' "$task" "$method" >&2
    exit 2
fi
exec python -m dp_modified.scripts.train_rl --config "$config" "$@"
