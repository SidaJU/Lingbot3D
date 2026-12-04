#!/usr/bin/env bash
# Replay archived ALOHA AgileX lift_pot clean episodes in an isolated CPU workspace.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: $0 REPLAY_WORKSPACE EPISODE [EPISODE ...]" >&2
    exit 2
fi

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$1" && pwd)
shift
robotwin="${CONTACT_ROBOTWIN_ROOT:-$workspace/src/RoboTwin}"
raw="${CONTACT_REPLAY_RAW:-$workspace/inputs/aloha-agilex_clean_50}"
python="${CONTACT_REPLAY_PYTHON:-$workspace/.venv/bin/python}"

export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$workspace/tmp" XDG_CACHE_HOME="$workspace/cache"
export XDG_CONFIG_HOME="$workspace/cache/config" TORCH_HOME="$workspace/cache/torch"
export HF_HOME="$workspace/cache/hf" WARP_CACHE_PATH="$workspace/cache/warp"
if [[ -z "${VK_ICD_FILENAMES:-}" && -f /usr/share/vulkan/icd.d/lvp_icd.x86_64.json ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
fi
mkdir -p "$workspace/outputs" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME"

for episode in "$@"; do
    [[ "$episode" =~ ^[0-9]+$ ]] || { echo "Invalid episode: $episode" >&2; exit 2; }
    run=$(mktemp -d "$workspace/outputs/lift_pot_clean_episode${episode}_XXXXXXXX")
    echo "Output: $run"
    nice -n 17 "$python" -u "$scripts/replay_lift_pot.py" --physics-only \
        --robotwin-root "$robotwin" --input "$raw" --episode "$episode" --output "$run/replay" \
        2>&1 | tee "$run/replay.log"
    nice -n 17 "$python" "$scripts/export_contact_geometry.py" "$run/replay" \
        --output "$run/contact_geometry_raw.npz"
done
