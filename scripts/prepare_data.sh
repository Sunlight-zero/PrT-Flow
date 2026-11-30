#!/usr/bin/env bash
# Fetch and prepare the offline demonstrations used by the paper recipes.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

fetch_dataset() {
    local url=$1 target=$2 digest=$3
    mkdir -p -- "$(dirname -- "$target")"
    if [[ -f $target ]]; then
        if printf '%s  %s\n' "$digest" "$target" | sha256sum --check --status; then
            return
        fi
        printf 'SHA-256 mismatch for existing %s\n' "$target" >&2
        return 1
    fi

    mkdir -p -- data/.tmp
    local download
    download=$(mktemp data/.tmp/dataset.XXXXXX)
    if curl --fail --location --retry 3 --output "$download" "$url" &&
        printf '%s  %s\n' "$digest" "$download" | sha256sum --check --status; then
        mv -- "$download" "$target"
    else
        rm -- "$download"
        printf 'Download or SHA-256 check failed for %s\n' "$target" >&2
        return 1
    fi
}

case ${1:-} in
    cube-triple)
        raw=data/ogbench/cube-triple-play-v0.npz
        fetch_dataset https://rail.eecs.berkeley.edu/datasets/ogbench/cube-triple-play-v0.npz \
            "$raw" 4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b
        python -m dp_modified.scripts.prepare_ogbench_rl_transitions \
            --raw-dataset "$raw" --output-dir data/ogbench/task4
        python - <<'PY'
import json
from pathlib import Path
from dp_modified.data.offline_transitions import OfflineTransitionManifest, write_manifest

root = Path("data/ogbench")
manifest = json.loads((root / "task4" / "manifest.json").read_text())
manifest["dataset_selector"] = "cube-triple-play-v0"
write_manifest(root / "task4" / "manifest-legacy.json", OfflineTransitionManifest.from_mapping(manifest))
PY
        ;;
    lift|can)
        task=$1
        dir="data/robomimic/$task"
        if [[ $task == lift ]]; then
            digest=67c55d9c326bdbcbd66d7e5d716de07d81ff36eb2f26aafa30239b9f315de3c6
        else
            digest=b6ceaed84c0335613a5001c900493b226481c132c792ec2cbdb99cb12c62baf0
        fi
        fetch_dataset "https://downloads.cs.stanford.edu/downloads/rt_benchmark/$task/mh/low_dim_v141.hdf5" \
            "$dir/low_dim_v141.hdf5" "$digest"
        python -m dp_modified.scripts.prepare_robomimic_rl_transitions \
            --dataset "$dir/low_dim_v141.hdf5" --output-dir "$dir/transitions" --task-name "$task"
        ;;
    *)
        printf 'Usage: %s {cube-triple|lift|can}\n' "$0" >&2
        exit 2
        ;;
esac
