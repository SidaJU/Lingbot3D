# RoboTwin Contact Geometry Field

This experiment adds optional training objectives to the static Gaussian baseline from
`feat/3d-gaussian-lora` at `744dfbb`. The `32×32` prefix, Gaussian reconstruction,
LoRA targets, action expert and policy inference entry point are shared with the
baseline. Zero loss weights disable the new heads. The training script keeps all
datasets in the original manifest and masks missing contact sidecars.

## Replay the official clean lift_pot episodes

Use a private Linux replay workspace with these inputs.

- `src/RoboTwin` at `13c3c47ff4312dd62484bcd51be034af55c062d1`. Install the official ALOHA AgileX and `060_kitchenpot` assets. Apply the included replay patch only to the private copy. It records all physics control steps and lets archived CPU replay bypass cuRobo.
- `inputs/aloha-agilex_clean_50` extracted from the official `lift_pot` clean archive, with `seed.txt`, `data/`, `_traj_data/` and `video/`.
- `.venv` with Python 3.10, CPU PyTorch and the dependencies in `requirements.txt`. Install SAPIEN system dependencies according to the pinned RoboTwin revision. Use the existing isolated CPU environment when available.

```bash
CG="$PWD/experiment/robotwin/contact_geometry"
REPLAY_ROOT=/path/to/private/replay_workspace
git -C "$REPLAY_ROOT/src/RoboTwin" apply --check "$CG/robotwin_replay.patch"
git -C "$REPLAY_ROOT/src/RoboTwin" apply "$CG/robotwin_replay.patch"
bash "$CG/run_cpu_replay.sh" "$REPLAY_ROOT" 0 1 2 3 4
```

Apply the patch once on a fresh checkout. The runner prints each unique output directory. It compares the original and replayed joint record, checks task success, and keeps official RGB. It saves CPU logs of physics-step contacts, camera metadata, pot and finger poses, collision meshes, and a `contact_geometry_raw.npz` per episode. Use `draw_overlays.py <output>/replay` with `ffmpeg` for visual checks. The CPU launcher covers archived ALOHA AgileX **clean** scenes for this task. Randomized scenes require separate rendering and replay validation.

## Align the raw labels to training frames

Build the episode map against the actual converted training dataset. Use the mapped LeRobot episode index when invoking the second command. Repeat that command for each raw sidecar in scope.

```bash
DATASET=robotwin_lift_pot_clean_50
LEROBOT="$PWD/data/datasets/$DATASET"
PYTHON="$REPLAY_ROOT/.venv/bin/python"
"$PYTHON" experiment/robotwin/build_camera_episode_map.py \
  --raw-root "$REPLAY_ROOT/inputs/aloha-agilex_clean_50/data" \
  --lerobot-root "$LEROBOT" --output "$REPLAY_ROOT/outputs/lift_pot_episode_map.json"

RAW_SIDECAR=/path/to/replay_output/contact_geometry_raw.npz
EPISODE_INDEX=0
"$PYTHON" "$CG/align_contact_geometry.py" "$RAW_SIDECAR" \
  --episode-map "$REPLAY_ROOT/outputs/lift_pot_episode_map.json" \
  --lerobot-root "$LEROBOT" --episode-index "$EPISODE_INDEX" \
  --output-dir "$PWD/data/contact_sidecars/$DATASET"
```

The exporter checks the HDF5 SHA-256, reads the actual LeRobot Parquet state, and masks frames with inconsistent labels across duplicate states. Probabilities use the original 0.2 s first-contact target and separate left/right channels. Distances and signed distances use meters and the pre-contact mask. The raw sidecar also keeps per-finger poses, the tracked world-space contact point and local near-surface SDF samples. The first training variant uses the SDF value at the tracked contact point. A query-conditioned dense SDF or per-Gaussian contact map requires spatial and visibility validation.

## Cache the top-view MoGe normals

Use the actual LeRobot image column and the same image size as the training loader.
The exporter stores quantized XYZ directions per frame. Invalid pixels are encoded
as zero and valid directions are renormalized in the training loss.

```bash
python "$CG/export_normal_targets.py" \
  --lerobot-root "$LEROBOT" --teacher models/moge-2-vitb-normal/model.pt \
  --output-dir "data/normal_sidecars/$DATASET" --threads 6
```

The training launcher loads these caches when the normal loss is active, falling
back to the existing online MoGe targets for episodes without caches. Cached
targets use unaugmented RGB. The replay sidecars and the MoGe normal cache can
be generated independently.

## Train controlled ablations

Use the same backbone and teachers as the static baseline. The normal objective reuses the baseline `models/moge-2-vitb-normal/model.pt` through the existing MoGe depth pass. The normal head adds XYZ components per Gaussian in top-camera coordinates with masked cosine supervision. The event, distance and signed-distance heads consume the pooled post-VLM `gs_3d` span. The output of these training heads is never passed to the action expert. The training scripts continue to save checkpoints under `runs/`. The `models/contact_geometry_field/` directory is reserved for local experiment weights.

```bash
bash "$CG/run_training.sh" baseline
bash "$CG/run_training.sh" event
bash "$CG/run_training.sh" event-distance
bash "$CG/run_training.sh" event-distance-sdf
bash "$CG/run_training.sh" normal
bash "$CG/run_training.sh" normal-event
bash "$CG/run_training.sh" full
```

Match the data manifest, weights, stage schedule, distributed settings and evaluation seeds between runs. To run a lift_pot-only comparison, pass
`--data.train_path ./data/training_data/robotwin_lift_pot_clean_contact.txt` to both the baseline and the method. Use the same trailing training overrides in all modes when adapting the run to a different machine. The initial auxiliary loss weights are 0.02 each. `CONTACT_GEOMETRY_SIDECARS` selects an alternative aligned label root. TensorBoard records the loss and valid label counts under `training/contact_geometry/`.

Existing clean episodes 0–4 produced 560 aligned **raw HDF5** frames, with 16 left and 15 right positive contact labels. Each episode also contains 600 fingertip-local SDF queries. The remapping smoke test uses a LeRobot-format Parquet fixture made from raw episode 0. Formal LeRobot alignment needs the corresponding converted dataset. Benchmark results require training and held-out rollout evaluation.
