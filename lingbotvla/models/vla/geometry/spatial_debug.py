"""Training-time snapshots of the predicted field and the exact loss targets."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from lingbotvla.models.vla.geometry.spatial_contact import field_predictions, project_contact_uv
from lingbotvla.utils.spatial_visualization import plot_maps, plot_overlays


@torch.no_grad()
def save_spatial_field_debug(prefix, rgb, raw_field, reference_maps, targets, intrinsics,
                             extrinsics, target_hw, query_depth):
    """Save sample zero, as with the existing Gaussian RGB/depth diagnostics."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    def first_numpy(value):
        # Keep masks boolean; convert BF16 floating values before NumPy export.
        value = value[0].detach()
        return (value.float() if value.is_floating_point() else value).cpu().numpy()

    reference = {key: first_numpy(value) for key, value in reference_maps.items()}
    prediction = {key: first_numpy(value) for key, value in field_predictions(raw_field.detach()).items()}
    uv, uv_valid = project_contact_uv(targets["points"], targets["point_valid"],
                                      intrinsics, extrinsics, target_hw)
    metadata = {
        "contact_uv_normalized": first_numpy(uv),
        "contact_uv_valid": first_numpy(uv_valid),
        "contact_event": first_numpy(targets["event"]),
        # Includes out-of-view and image-validity masking from the actual loss.
        "contact_event_valid": reference["event_valid_map"].reshape(2, -1).any(axis=1),
        "query_depth_map_m": first_numpy(query_depth),
        "anchored_positive_hands": reference["anchored_positive_hands"],
    }
    reference.update(metadata)
    prediction.update(metadata)
    # Full predicted maps show all Gaussian cells; overlays use the same
    # valid regions as the targets for a spatially meaningful comparison.
    prediction_masked = {**prediction,
                         "event_valid_map": reference["event_valid_map"],
                         "geometry_valid_map": reference["geometry_valid_map"]}

    image = (rgb[0].detach().float().clamp(0, 1).permute(1, 2, 0)
             .mul(255).round().byte().cpu().numpy())
    Image.fromarray(image).save(f"{prefix}_rgb.png")
    np.savez_compressed(f"{prefix}_pred.npz", **prediction_masked)
    np.savez_compressed(f"{prefix}_target.npz", **reference)
    plot_maps(f"{prefix}_pred.png", image, prediction, "Prediction | all Gaussian cells")
    plot_maps(f"{prefix}_target.png", image, reference, "Training target | valid cells only")
    pred_alignment = plot_overlays(f"{prefix}_pred_overlay.png", image, prediction_masked,
                                   "Prediction | supervised regions")
    ref_alignment = plot_overlays(f"{prefix}_target_overlay.png", image, reference,
                                  "Training target | supervised regions")

    report = {}
    for hand, name in enumerate(("left", "right")):
        record = {"event_valid_pixels": int(reference["event_valid_map"][hand].sum()),
                  "geometry_valid_pixels": int(reference["geometry_valid_map"][hand].sum()),
                  "anchored_positive": bool(reference["anchored_positive_hands"][hand]),
                  "prediction_alignment": pred_alignment[name], "target_alignment": ref_alignment[name]}
        for key, mask_key, unit, scale in (
            ("contact_probability_map", "event_valid_map", "probability", 1),
            ("distance_map_m", "geometry_valid_map", "distance_mm", 1000),
            ("sdf_map_m", "geometry_valid_map", "sdf_mm", 1000),
        ):
            p, t = prediction[key][hand], reference[key][hand]
            mask = reference[mask_key][hand].astype(bool)
            valid = mask & np.isfinite(p) & np.isfinite(t)
            record[f"{unit}_nonfinite_in_valid_region"] = int((mask & ~valid).sum())
            record[f"{unit}_mae"] = (float(np.abs(p[valid].astype(np.float64) - t[valid]).mean() * scale)
                                     if valid.any() else None)
        report[name] = record
    Path(f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
