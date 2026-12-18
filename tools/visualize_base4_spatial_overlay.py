"""Overlay numeric Base4 contact maps and replay contact points on RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


MAP_SPECS = (
    ("contact_probability_map", "Contact probability", "turbo", 0, 1, "event_valid_map"),
    ("distance_map_m", "Distance (mm)", "viridis", 0, 100, "geometry_valid_map"),
    ("sdf_map_m", "SDF (mm)", "coolwarm", -100, 100, "geometry_valid_map"),
)


def plot_overlays(path, image, arrays, title="Base4 spatial contact field"):
    """Plot maps in the exact source-image coordinate extent, with masked cells transparent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    image = np.asarray(image)
    image_h, image_w = image.shape[:2]
    image_extent = (0, image_w, image_h, 0)
    image_scale = np.array([image_w, image_h])
    points = np.asarray(arrays.get("contact_uv_normalized", np.full((2, 2), np.nan)))
    point_valid = np.array(arrays.get("contact_uv_valid", np.isfinite(points).all(axis=1)), dtype=bool, copy=True)
    event = np.asarray(arrays.get("contact_event", [False, False]), dtype=bool)
    event_valid = np.asarray(arrays.get("contact_event_valid", [False, False]), dtype=bool)
    points = points * image_scale
    point_valid &= np.isfinite(points).all(axis=1)

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.6))
    fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.155, wspace=.065, hspace=.13)
    axes[0, 0].set_title("Original RGB + contact point", fontsize=12, pad=9)
    report = {}
    for hand, hand_name in enumerate(("left", "right")):
        color = ("#00e5ff", "#ffba29")[hand]
        for ax in axes[hand]:
            ax.imshow(image, extent=image_extent)
            if point_valid[hand]:
                ax.scatter(*points[hand], s=100, facecolors="none", edgecolors=color,
                           linewidths=2, zorder=5)
            ax.set_xlim(0, image_w)
            ax.set_ylim(image_h, 0)
            ax.axis("off")
        label = hand_name.upper()
        if event_valid[hand]:
            label += f" | event={int(event[hand])}"
        elif "contact_event_valid" in arrays:
            label += " | event masked"
        axes[hand, 0].text(.02, .96, label, transform=axes[hand, 0].transAxes,
                           va="top", color="white", fontsize=10,
                           bbox=dict(facecolor="#182030", edgecolor=color, alpha=.9))
        record = {"projected_contact_uv_px": points[hand].tolist() if point_valid[hand] else None,
                  "contact_event": bool(event[hand]) if event_valid[hand] else None}

        for column, (key, name, cmap, vmin, vmax, mask_key) in enumerate(MAP_SPECS, 1):
            values = np.asarray(arrays[key])
            if values.ndim != 3 or values.shape[0] != 2:
                raise ValueError(f"Expected {key} with shape [2,H,W], got {values.shape}")
            valid = np.isfinite(values[hand])
            if mask_key in arrays:
                mask = np.asarray(arrays[mask_key], dtype=bool)
                if mask.shape != values.shape:
                    raise ValueError(f"{mask_key} shape {mask.shape} differs from {key} {values.shape}")
                valid &= mask[hand]
            value = np.where(valid, values[hand], 0).astype(np.float32)
            alpha = valid.astype(np.float32) * .65
            if column == 1:
                alpha = np.where(valid, np.clip(value, 0, 1) * .85, 0)
                record["peak_probability"] = float(value[valid].max()) if valid.any() else None
                # Use the centroid of equally maximal cells, all defined at grid centers.
                if valid.any() and value[valid].max() > 0:
                    peak_value = float(value[valid].max())
                    cells = np.argwhere(valid & (value == peak_value))
                    row, col = cells.mean(axis=0) + .5
                    grid_h, grid_w = value.shape
                    peak = np.array([col / grid_w, row / grid_h]) * image_scale
                    record.update({"peak_probability": peak_value, "peak_uv_px": peak.tolist(),
                                   "peak_cell_count": len(cells)})
                    if point_valid[hand] and event_valid[hand] and event[hand]:
                        offset = peak - points[hand]
                        error = float(np.linalg.norm(offset))
                        record["peak_offset_px"] = error
                        record["peak_offset_grid_cells"] = float(np.linalg.norm(
                            offset * np.array([grid_w, grid_h]) / image_scale))
                        axes[hand, column].scatter(*peak, s=85, c="white", marker="+",
                                                   linewidths=2, zorder=6)
                        axes[hand, column].text(.02, .03, f"Peak offset: {error:.2f} RGB px",
                                                transform=axes[hand, column].transAxes,
                                                color="white", fontsize=9,
                                                bbox=dict(facecolor="#182030", edgecolor="none", alpha=.9))
                elif event_valid[hand] and not event[hand]:
                    axes[hand, column].text(.02, .03, "No positive event in this frame",
                                            transform=axes[hand, column].transAxes, color="white", fontsize=9,
                                            bbox=dict(facecolor="#182030", edgecolor="none", alpha=.9))
            else:
                value *= 1000
            ax = axes[hand, column]
            ax.imshow(value, extent=image_extent, cmap=cmap, vmin=vmin, vmax=vmax,
                      alpha=alpha, interpolation="nearest")
            if hand == 0:
                ax.set_title(name, fontsize=12, pad=9)
        report[hand_name] = record

    for column, (_, _, cmap, vmin, vmax, _) in enumerate(MAP_SPECS, 1):
        box = axes[1, column].get_position()
        cax = fig.add_axes([box.x0, .105, box.width, .023])
        fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap),
                     cax=cax, orientation="horizontal")
    fig.suptitle(title, fontsize=15, y=.96)
    fig.text(.5, .027, "Ring: projected replay contact point. White cross: positive reference peak. "
                       "Masked geometry and zero probability are transparent.", ha="center", fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Base4 spatial contact field")
    args = parser.parse_args()
    with np.load(args.maps, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    with Image.open(args.rgb) as image:
        report = plot_overlays(args.output, image.convert("RGB"), arrays, args.title)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
