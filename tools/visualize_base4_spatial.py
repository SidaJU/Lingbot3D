"""Export and inspect Base4 spatial targets on the decoder's query grid."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lingbotvla.utils.spatial_visualization import plot_maps, plot_overlays


def references(spatial_file, camera_file, frame, depth, plane_hand=None):
    import torch
    from lingbotvla.models.vla.geometry.spatial_contact import spatial_targets, project_contact_uv

    with np.load(spatial_file, allow_pickle=False) as s, np.load(camera_file, allow_pickle=False) as c:
        if s["coordinate"].item() != "lerobot" or s["hands"].tolist() != ["left", "right"]:
            raise ValueError("Unexpected spatial sidecar")
        metadata = json.loads(c["__meta_json__"].item())
        if s["raw_frame_index"][frame] != metadata["source_frame_indices"][frame]:
            raise ValueError("Spatial and camera frames do not match")
        k = torch.from_numpy(c["camera_top__intrinsic_cv"][frame].copy())
        e = torch.from_numpy(c["camera_top__extrinsic_cv"][frame].copy())
        targets = {key: torch.from_numpy(s[source][frame].copy())[None] for key, source in (
            ("points", "contact_point_world_m"), ("point_valid", "point_valid"),
            ("poses", "finger_to_world"), ("event", "contact_event"),
            ("event_valid", "event_valid"), ("geometry_valid", "pre_contact_geometry_valid"))}
        targets["triangles"] = torch.from_numpy(s["finger_triangles_m"])[None]
        targets["triangle_valid"] = torch.from_numpy(s["triangle_valid"])[None]
        targets["event_valid"] &= bool(s["point_valid"].any())
    image_h, image_w = metadata["image_sizes"]["camera_top"]
    contact_uv, contact_uv_valid = project_contact_uv(
        targets["points"], targets["point_valid"], k[None], e[None], (image_h, image_w),
    )
    if plane_hand is not None:
        hand = ("left", "right").index(plane_hand)
        if not targets["point_valid"][0, hand]:
            raise ValueError("The chosen hand has no tracked contact point")
        z = (e[:3, :3] @ targets["points"][0, hand] + e[:3, 3])[2]
        if z <= 0:
            raise ValueError("Contact point is behind the camera")
        depth = np.full((256, 256), z.item(), dtype=np.float32)
    depth = torch.from_numpy(np.array(depth, dtype=np.float32)).squeeze()
    if depth.ndim != 2:
        raise ValueError("Expected a 2D decoder depth map")
    h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    u, v = (xs + .5) * image_w / w, (ys + .5) * image_h / h
    xyz = torch.stack(((u-k[0,2])*depth/k[0,0], (v-k[1,2])*depth/k[1,1], depth), -1)
    c2w = torch.linalg.inv(e)
    means = (xyz @ c2w[:3,:3].T + c2w[:3,3]).reshape(1,-1,3)
    p, pm, d, sd, gm, anchor = spatial_targets(means, targets, k[None], e[None], (image_h,image_w), (h,w))
    def grid(x):
        return x[0].reshape(h,w,2).permute(2,0,1).numpy()
    return {"contact_probability_map": grid(p), "event_valid_map": grid(pm),
            "distance_map_m": grid(d), "sdf_map_m": grid(sd), "geometry_valid_map": grid(gm),
            "query_depth_map_m": depth.numpy()[None], "anchored_positive_hands": anchor[0].numpy(),
            "contact_uv_normalized": contact_uv[0].numpy(), "contact_uv_valid": contact_uv_valid[0].numpy(),
            "contact_event": targets["event"][0].numpy(),
            "contact_event_valid": targets["event_valid"][0].numpy()}


def plot_recorded_fields(directory, rows):
    for i in np.unique(np.linspace(0,len(rows)-1,min(12,len(rows)),dtype=int)):
        row = rows[i]
        with np.load(directory / row["contact_field"]) as file:
            arrays = {key:file[key] for key in file.files}
        image = Image.open(directory / row["images"]["top"])
        title = f"Predicted contact field | frame {row['step']}"
        plot_maps(directory / f"field_{row['index']:06d}.png", image, arrays, title)
        plot_overlays(directory / f"field_overlay_{row['index']:06d}.png", image, arrays, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--spatial-root", type=Path, default=ROOT/"data/contact_spatial_sidecars")
    parser.add_argument("--camera-root", type=Path, default=ROOT/"data/camera_sidecars")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--frame", type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prediction", type=Path, help="Exported contact_field.npz with decoder depth")
    group.add_argument("--contact-plane", choices=("left","right"), help="Diagnostic constant-depth slice only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from visualize_base4_contact import read_episode, load_observations, decode_observation
    meta = read_episode(args.dataset, args.episode)
    row = load_observations(args.dataset, meta, [args.frame])[args.frame]
    image = decode_observation(args.dataset, row, "")["observation.images.cam_high"]
    depth = None
    if args.prediction:
        with np.load(args.prediction) as file:
            depth = file["query_depth_map_m"].copy()
    arrays = references(args.spatial_root/args.dataset.name/f"episode_{args.episode:06d}.spatial.npz",
                        args.camera_root/args.dataset.name/f"episode_{args.episode:06d}.camera.npz",
                        args.frame, depth, args.contact_plane)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"reference_maps.npz", **arrays)
    Image.fromarray(image).save(args.output/"reference_rgb.png")
    title = "Replay supervision queried at decoder centers" if args.prediction else "Diagnostic slice at tracked contact depth (not a surface depth map)"
    plot_maps(args.output/"reference_maps.png", image, arrays, title)
    alignment = plot_overlays(args.output/"reference_overlay.png", image, arrays, title)
    print(json.dumps(alignment, indent=2))
    print({k:int(v.sum()) for k,v in arrays.items() if k.endswith("valid_map")})


if __name__ == "__main__":
    main()
