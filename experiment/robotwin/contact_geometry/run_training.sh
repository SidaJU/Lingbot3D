#!/usr/bin/env bash
# Launch controlled contact-geometry ablations from the unchanged 3D baseline config.
set -euo pipefail

mode="${1:-}"
if [[ -z "$mode" ]]; then
    echo "Usage: $0 {baseline|event|event-distance|event-distance-sdf|normal|normal-event|full} [training overrides]" >&2
    exit 2
fi
shift
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"

event=0.0
distance=0.0
sdf=0.0
normal=0.0
case "$mode" in
    baseline) ;;
    event) event=0.02 ;;
    event-distance) event=0.02; distance=0.02 ;;
    event-distance-sdf) event=0.02; distance=0.02; sdf=0.02 ;;
    normal) normal=0.02 ;;
    normal-event) normal=0.02; event=0.02 ;;
    full) normal=0.02; event=0.02; distance=0.02; sdf=0.02 ;;
    *) echo "Unknown contact geometry mode: $mode" >&2; exit 2 ;;
esac

sidecars=()
if [[ "$event" != 0.0 ]]; then
    sidecars=(--data.contact_geometry_root "${CONTACT_GEOMETRY_SIDECARS:-./data/contact_sidecars}")
fi
normal_root="${CONTACT_NORMAL_SIDECARS:-./data/normal_sidecars}"
if [[ "$normal" != 0.0 && -d "$normal_root" ]]; then
    sidecars+=(--data.contact_normal_root "$normal_root")
fi

bash train.sh tasks/vla/train_lingbotvla.py configs/vla/robotwin/robotwin_4d_topview.yaml \
    --train.output_dir "./runs/contact_geometry/$mode" \
    --train.contact_geometry_event_weight "$event" \
    --train.contact_geometry_distance_weight "$distance" \
    --train.contact_geometry_sdf_weight "$sdf" \
    --train.contact_geometry_normal_weight "$normal" \
    --train.contact_geometry_positive_weight 1.0 \
    "${sidecars[@]}" "$@"
