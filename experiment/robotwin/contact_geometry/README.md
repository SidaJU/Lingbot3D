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

## Visualize the trained contact heads

Use the exported Base4 checkpoint and an episode from the LeRobot dataset.

```bash
python tools/visualize_base4_contact.py replay \
  --checkpoint runs/robotwin_base4_contact_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt \
  --dataset /path/to/data/datasets/robotwin_open_laptop_clean_50 \
  --episode 0 --output runs/base4_contact_viz
```

The replay path uses the stored LeRobot RGB and state with the normal policy
preprocessing and prediction. Episode and frame IDs refer to LeRobot. By default
the training checkpoint config supplies the contact sidecar and episode map
roots. Use `--start` and `--stop` for a smaller frame range, with an exclusive
stop. Use `--episode-map` or `--contact-root` when the files are stored elsewhere.
An available original HDF5 is checked against the sidecar source hash.

Each output episode contains the three input views, `predictions.jsonl`,
`curves.png`, `distributions.png`, `image_comparison.png`, and `metrics.json`.
The model produces one value per hand for each head. The plot shows the contact
probability for the trained first-contact window and metric distances in
millimetres. Reference values and errors use the valid-label masks. Event
accuracy is summarized by Brier score and distance accuracy by MAE and RMSE.
The distributions label their hand and reference coverage.

For a live RoboTwin rollout, add `--contact-export-dir runs/base4_contact_live`
to the existing `deploy/lingbot_vla_v2_policy.py` server command. Each policy
reset starts a new export directory. Each model forward records its observed
images and predictions. Use `python tools/visualize_base4_contact.py plot
runs/base4_contact_live/episode_...` to make the same figures from the export.
Live rollouts contain the predicted values and observations. A reference curve
requires labels aligned to the same observed trajectory.

## Spatial Base4: five tasks, two configurations

The previous hand-level model remains available with
`contact_geometry_spatial: false` (the default). Spatial mode adds a six-channel
head on the shared 256×256 Gaussian decoder features. Each grid point predicts
left/right first-contact likelihood, nonnegative distance, and signed distance.
The normal weight stays zero. The three objective weights remain 0.02, and the
spatial objective enters the total loss independently of the RGB multiplier.

### Spatial labels and their coordinates

Official HDF5 images and camera calibration do not contain rendered metric depth
(the pointcloud field is empty for the inspected archive). The existing offline
DA2 maps are monocular predictions. The spatial data therefore stores exact
replay contact locations, fingertip poses and oriented convex collision
triangles, aligned by original source hash and LeRobot frame index.
The loader generates dense labels on demand, without treating predicted depth
as ground-truth scene depth or storing hundreds of GB of maps:

- Contact: evaluate a 3D Gaussian kernel of 15 mm standard deviation at the
  tracked first-contact location. Its amplitude is the verified 0.2 s event.
  Until a Gaussian center lies within 30 mm of that positive location, use the
  projected contact kernel to bootstrap localization on the same source grid.
  Positive events outside the camera are masked. Physics-only replay does not
  establish optical visibility. Track anchored_positive_hands separately to
  distinguish physically localized supervision from the projected fallback.
- Geometry: query the exact nearest of the two convex fingertip surfaces at
  each detached, unprojected Gaussian center, with full-precision metric camera
  and fingertip geometry. Distance is the absolute nearest signed distance.
  SDF is negative inside the queried nearest finger collider. Geometry uses
  the pre-contact valid mask and a 100 mm radius around the tracked point.
  Far-away queries are masked; this definition deliberately supervises the
  local contact region. The signed and unsigned outputs share the same closest
  surface, so an ablation can assess their redundancy.
- Contact loss balances positive neighborhoods and background. Regressions use
  10 cm units and 1 cm Smooth L1 transition. All-invalid frames produce zero
  auxiliary loss; the action training sample remains in the batch. A successful
  replay with no qualified contact on either hand (seen in some click_bell
  episodes under the original three-step contact criterion) is masked for
  the spatial event loss. This avoids interpreting an unobserved short touch as
  a negative event throughout the trajectory.
- Query centers are detached so target generation cannot move the model
  geometry to reduce its own supervision. Metric FP32 inputs are preserved
  through mixed-precision wrapping as int32 bit representations.

`data/contact_spatial_sidecars/<dataset>/episode_XXXXXX.spatial.npz` contains
compact field data. Training and the visualization command materialize
256×256×2 maps for each attribute. The amount of valid geometry varies with the
current Gaussian reconstruction; monitor `contact_geometry/regression_valid`
and `positive_pixels`, especially in stage 1.

### Generate and inspect

The generalized replay scripts under `spatial_replay/` reuse the installed
isolated replay workspace in `runs/base4_contact_full`, archived RoboTwin ZIPs
under the project shared dataset directory, and the existing trajectory camera
mappings. They filter to adjust_bottle, click_bell, lift_pot, open_laptop,
place_shoe, clean and randomized. They never overwrite scalar labels, datasets
or old checkpoints. See `runs/base4_spatial_data/progress.json` and the replay
logs for coverage and audit.json for the frame/mask/shape audit; failed episodes are retried with the alternate verified
asset version and remain masked if unrecoverable.

```bash
bash experiment/robotwin/contact_geometry/spatial_replay/launch.sh
python experiment/robotwin/contact_geometry/spatial_replay/progress.py
python tools/visualize_base4_spatial.py \
  --dataset data/datasets/robotwin_lift_pot_clean_50 \
  --episode 36 --frame 82 --contact-plane left \
  --output runs/base4_spatial_data/lift_pot_example
```

The contact-plane flag is a diagnostic metric slice through a known contact
depth, not an observed surface-depth label. For a trained spatial model,
pass a `--prediction frames/..._contact_field.npz` from the corresponding
LeRobot frame instead. This produces the exact query-conditioned reference
maps used in training. Live inference with `--contact-export-dir` records dense
predictions and decoder depth; the original plotting command now recognizes
spatial recordings and exports color maps and RGB overlays.

The spatial reference command also writes `reference_rgb.png`,
`reference_maps.npz`, `reference_maps.png`, `reference_overlay.png`, and
`reference_overlay.json`. The overlay uses the numeric maps directly on the
original RGB extent, with invalid geometry and zero contact values transparent.
The rings show the replay contact points projected with the source camera
calibration. For a valid positive event the white cross marks the probability
peak, and the JSON reports its offset from the projected point in RGB pixels
and decoder grid cells. This checks 2D alignment; depth and visibility require
separate geometric validation.

Regenerate an overlay from an exported NPZ and its matching RGB without model
inference or replay:

```bash
python tools/visualize_base4_spatial_overlay.py \
  --maps runs/base4_spatial_data/lift_pot_example/reference_maps.npz \
  --rgb runs/base4_spatial_data/lift_pot_example/reference_rgb.png \
  --output runs/base4_spatial_data/lift_pot_example/reference_overlay.png
```

For earlier NPZ exports without the saved projected-contact metadata, the map
overlay still works. Rerun the reference command to include rings and the
peak-alignment measurements.

### Spatial field debug during training

The spatial field uses the existing Gaussian RGB/depth debug schedule and the
same first sample from the rank-zero training batch. With the current 10-task
launcher, it saves the first three debug samples and every 1,000 optimizer
steps. `LINGBOT_GAUSSIAN_SAVE_INTERVAL` in the launcher controls the interval
for all Gaussian and spatial diagnostics together. The spatial launcher
accepts an environment override (for example `LINGBOT_GAUSSIAN_SAVE_INTERVAL=2000`)
while keeping the 1,000-step default.

The first-contact window is sparse. If the scheduled sample has no valid
positive contact pixels, the debug hook also watches ordinary rank-zero
training batches for up to 100 steps (bounded by the save interval) and
saves one additional positive example with a `_spatial_positive` prefix
when available. No replay, extra model forward, or sampler change is needed.

Look in the run's `gaussian_debug/` directory for files with the same
`stepNNNNNN_idxNNN_camera_top_spatial` prefix as the RGB and depth debug images:

- `_pred.png`: unmasked probability, distance and SDF predictions on the
  complete Gaussian grid, for both hands.
- `_target.png`: exact spatial targets used by that forward's loss, with
  invalid cells blank.
- `_pred_overlay.png` and `_target_overlay.png`: RGB overlays in the same
  supervised region and with projected replay contact points.
- `_rgb.png`, `_pred.npz`, `_target.npz`, `_metrics.json`: matched input,
  numeric maps in meters, masks, and per-hand valid-pixel counts and MAE.
  The overlay JSON files also contain peak offsets when positive contact
  supervision is valid and a localized peak exists. A uniform probability
  field is marked explicitly and does not receive a peak-offset measurement.

All plots use fixed matching color ranges (probability 0–1, distance 0–100 mm,
SDF −100–100 mm); the NPZ files retain unclipped values. Prediction overlays
use the target's valid masks for comparison, while the separate prediction
panel shows the full field. A frame with zero valid geometry pixels has no
geometry error metric, so its prediction can still be inspected without
treating unsupervised cells as zero-valued ground truth. Debug snapshots reuse
the targets from the loss without a second geometry query or extra training
gradients. Because the debug samples come from the current training batch,
their values can vary even when the loss decreases.

Use `prepare_10task_training.py` to derive the new run from the previous 15k
run, preserving its dataset, initialization, optimization schedule, rendering
weights, and action expert. The generated launcher waits for the data
supervisor completion marker before training. Coverage is printed, and any
unrecovered episodes are kept in the action dataset with spatial supervision
masked.
