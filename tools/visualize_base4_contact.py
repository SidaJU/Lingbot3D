"""Run Base4 on an aligned RoboTwin episode or plot a live contact export."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.contact_geometry_export import CAMERAS, HANDS, METRICS, ContactRecorder

LABEL_FIELDS = ("contact_event", "distance_to_contact_m", "contact_finger_sdf_m")
LABEL_MASKS = ("event_valid", "pre_contact_geometry_valid", "pre_contact_geometry_valid")


def read_episode(dataset, episode):
    import pyarrow.dataset as ds

    metadata = ds.dataset(dataset / "meta/episodes", format="parquet")
    rows = metadata.to_table(
        columns=["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"],
        filter=ds.field("episode_index") == episode,
    ).to_pylist()
    if len(rows) != 1:
        raise ValueError(f"Expected one metadata row for LeRobot episode {episode}")
    return rows[0]


def load_reference(path, episode, raw, mapping, length):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        if d["coordinate"].item() != "lerobot" or d["episode_index"].item() != episode:
            raise ValueError(f"Misaligned contact sidecar: {path}")
        if d["hands"].tolist() != list(HANDS):
            raise ValueError(f"Unexpected hand order: {path}")
        if raw is not None:
            with raw.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != d["episode_source_sha256"].item():
                    raise ValueError(f"Contact labels reference a different raw HDF5: {path}")
        raw_frames = d["raw_frame_index"]
        expected = np.array([i if i is not None else -1 for i in mapping])
        if raw_frames.shape != (length,) or not np.array_equal(raw_frames[raw_frames >= 0], expected[raw_frames >= 0]):
            raise ValueError(f"Raw frame mapping differs between the labels and episode map: {path}")
        result = {name: (d[field], d[mask].astype(bool))
                  for name, field, mask in zip(METRICS, LABEL_FIELDS, LABEL_MASKS, strict=True)}
        if any(valid[raw_frames < 0].any() for _, valid in result.values()):
            raise ValueError(f"Contact labels mark unmapped frames as valid: {path}")
    for values, valid in result.values():
        if values.shape != (length, 2) or valid.shape != values.shape or not np.isfinite(values[valid]).all():
            raise ValueError(f"Invalid contact labels: {path}")
    return result


def reference_frame(labels, frame):
    if labels is None:
        return None
    return {
        metric: {hand: float(values[frame, side]) if valid[frame, side] else None
                 for side, hand in enumerate(HANDS)}
        for metric, (values, valid) in labels.items()
    }


def load_observations(dataset, episode, frames):
    import pyarrow.dataset as ds

    info = json.loads((dataset / "meta/info.json").read_text())
    first_file = dataset / info["data_path"].format(
        chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"]
    )
    columns = ["frame_index", "observation.state", *CAMERAS.values()]
    selector = (ds.field("episode_index") == episode["episode_index"]) & ds.field("frame_index").isin(frames)
    source = first_file if first_file.is_file() else dataset / "data"
    table = ds.dataset(source, format="parquet").to_table(columns=columns, filter=selector)
    if table.num_rows < len(frames) and source == first_file:
        table = ds.dataset(dataset / "data", format="parquet").to_table(columns=columns, filter=selector)
    rows = {row["frame_index"]: row for row in table.to_pylist()}
    if set(rows) != set(frames) or table.num_rows != len(frames):
        raise ValueError("Missing or duplicated frames in the selected LeRobot episode")
    return rows


def decode_observation(dataset, row, instruction):
    obs = {"observation.state": np.asarray(row["observation.state"], dtype=np.float32), "task": instruction}
    for key in CAMERAS.values():
        encoded = row[key]
        if not isinstance(encoded, dict):
            raise ValueError(f"Expected an embedded LeRobot image for {key}")
        source = BytesIO(encoded["bytes"]) if encoded.get("bytes") else dataset / encoded["path"]
        with Image.open(source) as image:
            obs[key] = np.array(image.convert("RGB"))
    return obs


def replay(args):
    import yaml
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server

    checkpoint = args.checkpoint.resolve()
    with (checkpoint.parents[2] / "lingbotvla_cli.yaml").open() as f:
        config = yaml.safe_load(f)
    dataset = args.dataset.resolve()
    episode = read_episode(dataset, args.episode)
    instruction = args.instruction or (episode["tasks"][0] if episode["tasks"] else None)
    if not instruction:
        raise ValueError("Pass --instruction for an episode without a recorded task")
    root = args.contact_root or Path(config["data"].get("contact_geometry_root") or ROOT / "data/contact_sidecars")
    sidecar = root / dataset.name / f"episode_{args.episode:06d}.contact.npz"
    raw = None
    archived = None
    labels = None
    if sidecar.is_file():
        camera_root = Path(config["data"]["camera_metadata_root"])
        map_file = args.episode_map or camera_root / dataset.name / "episodes.json"
        entries = [
            row for row in json.loads(map_file.read_text()) if row["episode_index"] == args.episode
        ]
        if len(entries) != 1:
            raise ValueError(f"Expected one mapping for LeRobot episode {args.episode} in {map_file}")
        mapping = entries[0]["source_frame_indices"]
        if len(mapping) != episode["length"]:
            raise ValueError("Episode map length differs from LeRobot metadata")
        archived = Path(entries[0]["source_hdf5"])
        raw = args.raw_hdf5 or (archived if archived.is_file() else None)
        labels = load_reference(sidecar, args.episode, raw, mapping, len(mapping))
    stop = min(args.stop if args.stop is not None else episode["length"], episode["length"])
    frames = list(range(args.start, stop, args.stride))
    if not frames:
        raise ValueError("The selected range contains no LeRobot frames")
    observations = load_observations(dataset, episode, frames)
    server = LingbotVLAv2Server(
        str(checkpoint), use_length=1, chunk_ret=True, use_bf16=args.bf16,
        use_fp32=not args.bf16, use_compile=False,
    )
    server.reset("robotwin")
    recorder = ContactRecorder(args.output)
    folder = recorder.start_episode()
    (folder / "episode.json").write_text(json.dumps({
        "dataset": dataset.name,
        "episode_index": args.episode,
        "checkpoint": str(checkpoint),
        "archived_hdf5": str(archived) if archived is not None else None,
        "source_sha256_checked": raw is not None and labels is not None,
        "reference_sidecar": str(sidecar) if labels is not None else None,
    }, indent=2) + "\n")
    print(f"Exporting to {folder}", flush=True)
    for frame in frames:
        obs = decode_observation(dataset, observations[frame], instruction)
        server._infer_batch(
            [obs], contact_callback=lambda observations, predictions: recorder.record(
                observations, predictions, step=frame, reference=reference_frame(labels, frame)
            ),
        )
    plot(folder)


def series(rows, source, metric, hand):
    return np.asarray([
        (r.get(source) or {}).get(metric, {}).get(hand) for r in rows
    ], dtype=float)


def plot(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("No contact predictions have been recorded")
    if all("contact_field" in row for row in rows):
        from visualize_base4_spatial import plot_recorded_fields
        plot_recorded_fields(directory, rows)
        return
    batches = sorted({row["batch_index"] for row in rows})
    for batch in batches:
        group = [row for row in rows if row["batch_index"] == batch]
        suffix = f"_batch{batch}" if len(batches) > 1 else ""
        steps = [row["step"] for row in group]
        axis_label = "LeRobot frame" if (directory / "episode.json").is_file() else "Inference observation"
        metrics = {}
        fig, axes = plt.subplots(3, 2, figsize=(11.5, 8), sharex=True, layout="constrained")
        dist, hist = plt.subplots(3, 2, figsize=(11.5, 8), layout="constrained")
        fig.suptitle("Base4 contact geometry by hand")
        dist.suptitle("Base4 contact prediction distributions")
        for col, hand in enumerate(HANDS):
            for index, (metric, units) in enumerate(zip(METRICS, ("Probability", "Distance (mm)", "SDF (mm)"), strict=True)):
                pred = series(group, "predictions", metric, hand)
                target = series(group, "reference", metric, hand)
                if metric != "contact_probability":
                    pred, target = 1000 * pred, 1000 * target
                valid = np.isfinite(pred) & np.isfinite(target)
                error = pred[valid] - target[valid]
                result = {"reference_count": int(valid.sum()), "prediction_count": int(np.isfinite(pred).sum())}
                if len(error):
                    if metric == "contact_probability":
                        result.update(brier=float(np.mean(error**2)), positives=int(np.sum(target[valid] == 1)))
                    else:
                        result.update(mae_mm=float(np.mean(np.abs(error))), rmse_mm=float(np.sqrt(np.mean(error**2))))
                metrics[f"{hand}/{metric}"] = result
                ax = axes[index, col]
                colors = ("#17646c", "#cc5a29")
                ax.plot(steps, pred, color=colors[0], label="Prediction")
                if valid.any():
                    ax.plot(steps, target, ".", color=colors[1], label="Valid reference")
                if metric == "contact_probability":
                    ax.set_ylim(-0.04, 1.04)
                if metric == "sdf_m":
                    ax.axhline(0, color="0.5", lw=0.7)
                ax.set_ylabel(units)
                ax.grid(alpha=0.2)
                if index == 0:
                    ax.set_title(hand.capitalize())
                if index == 2:
                    ax.set_xlabel(axis_label)
                if np.isfinite(pred).any():
                    ax.legend(fontsize=8, loc="best")
                hx = hist[index, col]
                bins = np.linspace(0, 1, 16) if metric == "contact_probability" else 18
                if valid.any() and metric == "contact_probability":
                    for value, color in zip((0, 1), colors, strict=True):
                        sample = pred[valid & (target == value)]
                        if sample.size:
                            hx.hist(sample, bins=bins, alpha=.65, color=color, label=f"Reference {value}")
                elif valid.any():
                    both = np.concatenate((pred[valid], target[valid]))
                    bounds = np.histogram_bin_edges(both, bins=bins)
                    hx.hist(pred[valid], bins=bounds, alpha=.65, color=colors[0], label="Prediction")
                    hx.hist(target[valid], bins=bounds, alpha=.55, color=colors[1], label="Reference")
                elif np.isfinite(pred).any():
                    hx.hist(pred[np.isfinite(pred)], bins=bins, alpha=.65, color=colors[0], label="Prediction")
                hx.set_title(f"{hand.capitalize()} · {units}")
                hx.set_ylabel("Observations")
                if hx.get_legend_handles_labels()[0]:
                    hx.legend(fontsize=8)
        fig.savefig(directory / f"curves{suffix}.png", dpi=160)
        dist.savefig(directory / f"distributions{suffix}.png", dpi=160)
        plt.close(fig)
        plt.close(dist)
        (directory / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=2) + "\n")
        image_comparison(plt, directory, group, suffix, axis_label)
    print(f"Saved curves, distributions, image comparison and metrics in {directory}")


def image_comparison(plt, directory, rows, suffix, axis_label):
    def score(row, source):
        return max((v for v in (row.get(source) or {}).get("contact_probability", {}).values()
                    if v is not None), default=-1)

    ids = {0, len(rows) - 1,
           max(range(len(rows)), key=lambda i: score(rows[i], "predictions")),
           max(range(len(rows)), key=lambda i: score(rows[i], "reference"))}
    selected = [rows[i] for i in sorted(ids)]
    fig, axes = plt.subplots(4, len(selected), figsize=(3.4 * len(selected), 8.1),
                             layout="constrained", squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1, 1, .9]})
    fig.suptitle("Observed images and hand-level contact predictions")
    for col, row in enumerate(selected):
        for idx, camera in enumerate(CAMERAS):
            name = row["images"].get(camera)
            if name:
                with Image.open(directory / name) as image:
                    axes[idx, col].imshow(image)
            label = camera.replace("_", " ")
            axes[idx, col].set_title(f"{axis_label} {row['step']} · {label}" if idx == 0 else label, fontsize=9)
            axes[idx, col].axis("off")

        def fmt(source, metric, hand):
            val = (row.get(source) or {}).get(metric, {}).get(hand)
            if val is None:
                return "–"
            return f"{val:.2f}" if metric == "contact_probability" else f"{1000 * val:.1f}"

        lines = []
        for hand in HANDS:
            lines.append(f"{hand.capitalize()}  Pred / Ref")
            for metric, label in zip(METRICS, ("Contact", "Dist. mm", "SDF mm"), strict=True):
                lines.append(f"  {label:<9} {fmt('predictions', metric, hand):>6} / {fmt('reference', metric, hand)}")
        axes[3, col].text(0.03, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=9)
        axes[3, col].axis("off")
    fig.savefig(directory / f"image_comparison{suffix}.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay", help="Run the checkpoint on original, aligned RoboTwin frames")
    run.add_argument("--checkpoint", type=Path, required=True, help="The exported hf_ckpt directory")
    run.add_argument("--dataset", type=Path, required=True, help="The LeRobot dataset directory")
    run.add_argument("--episode", type=int, required=True, help="The LeRobot episode index")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--episode-map", type=Path)
    run.add_argument("--raw-hdf5", type=Path, help="Optional original HDF5 for the label source hash check")
    run.add_argument("--contact-root", type=Path)
    run.add_argument("--instruction")
    run.add_argument("--start", type=int, default=0)
    run.add_argument("--stop", type=int, help="Exclusive LeRobot frame limit")
    run.add_argument("--stride", type=int, default=1)
    run.add_argument("--bf16", action="store_true")
    visualize = commands.add_parser("plot", help="Plot a live-export or replay episode directory")
    visualize.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        if args.episode < 0 or args.start < 0 or args.stride <= 0:
            parser.error("--episode and --start must be nonnegative and --stride must be positive")
        replay(args)
    else:
        plot(args.directory)


if __name__ == "__main__":
    main()
