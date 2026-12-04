"""Export per-frame fingertip distances and sampled fingertip SDFs for lift_pot."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from export_contact_sidecar import (
    HANDS,
    add_contact_options,
    load_replay,
    qualifying_contact,
    read_jsonlines,
    save_sidecar,
    validate_contact_options,
)


def transform(pose, xyz):
    return np.einsum("...ij,...j->...i", pose[..., :3, :3], xyz) + pose[..., :3, 3]


def signed_distance(scene, points):
    query = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    sdf = scene.compute_signed_distance(query, nthreads=1, nsamples=3).numpy()
    if not np.isfinite(sdf).all():
        raise ValueError("Nonfinite SDF query")
    return sdf


def finger_surface(collider):
    vertices = transform(np.asarray(collider["shape_to_finger"]),
                         np.asarray(collider["vertices_shape"]) * collider["scale"])
    triangles = np.asarray(collider["triangles"], dtype=np.int32)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles)
    )
    if not mesh.is_watertight():
        raise ValueError("Finger collision mesh must be watertight for signed distances")
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    # The mesh is a single PhysX convex collider. Its vertex mean lies inside it.
    faces = vertices[triangles]
    centers = faces.mean(axis=1)
    to_inside = vertices.mean(axis=0) - centers
    norms = np.linalg.norm(to_inside, axis=1, keepdims=True)
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[np.einsum("ij,ij->i", normals, to_inside) > 0] *= -1

    inside = centers + to_inside * np.minimum(0.25, 0.001 / norms)
    outside = centers + 0.001 * normals
    samples = np.concatenate((inside, centers, outside))
    sdf = signed_distance(scene, samples)
    inner_sdf, surface_sdf, outer_sdf = np.split(sdf, 3)
    if not ((inner_sdf < 0).all() and (np.abs(surface_sdf) < 1e-6).all()
            and (outer_sdf > 0).all()):
        raise ValueError("Finger SDF sign or near-surface checks failed")
    return scene, samples.astype(np.float32), sdf


def onset_contacts(run, first, impulse_min, separation_max):
    contacts = {}
    for row in read_jsonlines(run / "contacts.jsonl"):
        hand = row["hand"]
        if row["physics_step"] != first[HANDS.index(hand)]:
            continue
        if not qualifying_contact(row, impulse_min, separation_max):
            continue
        if hand not in contacts or row["impulse_norm"] > contacts[hand]["impulse_norm"]:
            contacts[hand] = row
    return contacts


def build_geometry(run, frames, first, impulse_min, separation_max):
    collider_path = run / "finger_colliders.json"
    if not collider_path.is_file():
        raise ValueError("Missing finger geometry. Rerun replay_lift_pot.py on this episode.")
    colliders = json.loads(collider_path.read_text(encoding="utf-8"))
    fingers = [[name for name in sorted(colliders) if colliders[name]["hand"] == hand] for hand in HANDS]
    if any(len(names) != 2 for names in fingers) or len(colliders) != 4:
        raise ValueError("Expected two named finger colliders per gripper")
    surfaces = {name: finger_surface(collider) for name, collider in colliders.items()}
    finger_poses = np.asarray(
        [[[frame["finger_to_world"][name] for name in names] for names in fingers] for frame in frames]
    )
    world_points = np.full((len(frames), len(HANDS), 3), np.nan, dtype=np.float32)
    local_points = np.full((len(HANDS), 3), np.nan, dtype=np.float32)
    distances = np.full(world_points.shape[:2], np.nan, dtype=np.float32)
    finger_sdf = np.full(finger_poses.shape[:3], np.nan, dtype=np.float32)
    onset_sdf = np.full_like(distances, np.nan)
    valid = np.zeros(distances.shape, dtype=bool)
    contact_finger_index = np.full(len(HANDS), -1, dtype=np.int64)
    target_links = ["" for _ in HANDS]

    contacts = onset_contacts(run, first, impulse_min, separation_max)
    for j, hand in enumerate(HANDS):
        if first[j] < 0:
            continue
        row = contacts[hand]
        target = row["target_link"]
        target_links[j] = target
        contact_finger_index[j] = fingers[j].index(row["finger"])
        point = transform(np.linalg.inv(row["link_to_world"]), row["position_world"])
        pot_poses = np.asarray([frame["links_to_world"][target] for frame in frames])
        world = transform(pot_poses, point)
        if not np.isfinite(world).all():
            raise ValueError(f"Nonfinite contact point in the {hand} gripper timeline")
        for k, name in enumerate(fingers[j]):
            local = transform(np.linalg.inv(finger_poses[:, j, k]), world)
            finger_sdf[:, j, k] = signed_distance(surfaces[name][0], local)
        world_points[:, j] = world
        local_points[j] = point
        onset_sdf[:, j] = finger_sdf[:, j, contact_finger_index[j]]
        distances[:, j] = np.abs(finger_sdf[:, j]).min(axis=1)
        valid[:, j] = True

    flat_fingers = [name for names in fingers for name in names]
    return dict(
        finger_links=np.asarray(fingers), finger_to_world=finger_poses.astype(np.float32),
        target_pot_link=np.asarray(target_links), onset_finger_index=contact_finger_index,
        contact_point_pot_link_m=local_points, contact_point_world_m=world_points,
        distance_to_contact_m=distances, contact_finger_sdf_m=onset_sdf,
        finger_sdf_at_contact_m=finger_sdf, geometry_valid=valid,
        sdf_query_points_finger_m=np.concatenate([surfaces[name][1] for name in flat_fingers]),
        sdf_query_values_m=np.concatenate([surfaces[name][2] for name in flat_fingers]),
        sdf_query_finger_link=np.concatenate(
            [np.repeat(name, len(surfaces[name][2])) for name in flat_fingers]
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    add_contact_options(parser)
    args = parser.parse_args()
    validate_contact_options(parser, args)
    meta, raw, steps, events, valid, first = load_replay(
        args.run, args.horizon_seconds, args.impulse_min, args.separation_max, args.consecutive_steps
    )
    frames = list(read_jsonlines(args.run / "frames.jsonl"))
    geometry = build_geometry(args.run, frames, first, args.impulse_min, args.separation_max)
    save_sidecar(args.output, dict(
        raw_frame_index=raw, physics_step=steps, episode_index=meta["episode"],
        coordinate="raw_hdf5", episode_source_sha256=meta["raw_hdf5_sha256"],
        hands=np.asarray(HANDS), first_contact_step=first,
        contact_event=events, event_valid=valid,
        pre_contact_geometry_valid=geometry["geometry_valid"] & (steps[:, None] < first),
        physics_dt_seconds=meta["physics_dt_seconds"], horizon_seconds=args.horizon_seconds,
        impulse_min=args.impulse_min, separation_max=args.separation_max,
        consecutive_steps=args.consecutive_steps, **geometry,
    ))
    print(json.dumps(dict(
        path=str(args.output), frames=len(raw), first_contact_step=first.tolist(),
        geometry_valid=geometry["geometry_valid"].sum(axis=0).tolist(),
        sdf_queries=len(geometry["sdf_query_values_m"]),
    ), indent=2))


if __name__ == "__main__":
    main()
